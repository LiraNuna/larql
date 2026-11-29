//! In-memory slice restoration, delta scaling, and instant reset on mounted external weight overlays.
//!
//! Enables zero-disk-write counterfactual ablations (`restore_from_base`, `scale_delta`,
//! `reset_patches`) directly over an active `OVERLAY SAFETENSORS` / `OVERLAY LORA` mount.
//! Any tensor whose mutated bytes become byte-identical to canonical Base is removed from the
//! active overlay view, automatically advancing `first_dirty_layer` for frozen-prefix skipping.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::external_overlay::ExternalWeightOverlay;
use super::live_weights::{LiveTensor, LiveWeightView};
use crate::error::VindexError;
use crate::format::vindex3::opplan::exec::operands::{OperandOverrides, OperandStore};
use crate::format::vindex3::opplan::OperandRef;

/// Which subset of a 2-D matrix (or full tensor) an in-memory overlay mutation targets.
#[derive(Debug, Clone)]
pub enum SliceAxis {
    /// Every element of the tensor.
    All,
    /// Specific column indices (`[rows, cols]`, 0-based `c < cols`).
    Columns(Vec<usize>),
    /// Specific row indices (`[rows, cols]`, 0-based `r < rows`).
    Rows(Vec<usize>),
}

/// One concrete tensor slice edit over an overlaid tensor `(object, tensor)`.
#[derive(Debug, Clone)]
pub struct TensorSliceEdit {
    pub object: String,
    pub tensor: String,
    pub slice: SliceAxis,
}

/// Structured summary returned by in-memory `restore_from_base` / `scale_delta` mutations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverlayMutationResult {
    pub scale: f64,
    pub tensors_modified: usize,
    pub tensors_restored_to_base: usize,
    pub elements_modified: usize,
    pub overlaid_tensors_remaining: usize,
    pub modified_tensors: Vec<String>,
}

impl ExternalWeightOverlay {
    /// The immutable snapshot of overlaid tensors captured at mount time (shared `Arc<[u8]>`).
    pub fn original_tensors(&self) -> &[LiveTensor] {
        &self.original_tensors
    }

    /// Build a fresh [`OperandOverrides`] view referencing this overlay's active `Arc<[u8]>` slices.
    pub fn clone_overrides(&self) -> Result<OperandOverrides, VindexError> {
        rebuild_overrides(self.view.tensors(), &self.operand_refs)
    }

    /// Reset this mounted overlay back to its exact mount-time tensors in `<1ms` (zero copies).
    /// Returns `true` if any tensor differed from the original mount snapshot.
    pub fn reset_to_original(&mut self) -> Result<bool, VindexError> {
        let changed = self.view.tensors().len() != self.original_tensors.len()
            || self
                .view
                .tensors()
                .iter()
                .zip(&self.original_tensors)
                .any(|(a, b)| a.object != b.object || a.tensor != b.tensor || a.sha256 != b.sha256);
        if !changed {
            return Ok(false);
        }
        let overrides = rebuild_overrides(&self.original_tensors, &self.operand_refs)?;
        self.view = LiveWeightView::from_parts(self.original_tensors.clone(), overrides);
        Ok(true)
    }

    /// Mutate targeted slices of overlaid tensors in RAM to `W_base + scale * (W_orig - W_base)`.
    ///
    /// - `scale == 0.0` copies exact canonical Base BF16 bytes (`restore_from_base`).
    /// - `scale == 1.0` copies exact original mounted overlay BF16 bytes.
    /// - Any tensor whose resulting bytes match canonical Base byte-for-byte is removed from the
    ///   live view, automatically advancing `first_dirty_layer` for frozen-prefix skipping.
    pub fn apply_delta_scale(
        &mut self,
        store: &OperandStore,
        edits: &[TensorSliceEdit],
        scale: f64,
    ) -> Result<OverlayMutationResult, VindexError> {
        if !scale.is_finite() {
            return Err(VindexError::Parse(format!(
                "scale_delta requires a finite scale, got {scale}"
            )));
        }

        let orig_by_key: BTreeMap<(String, String), &LiveTensor> = self
            .original_tensors
            .iter()
            .map(|t| ((t.object.clone(), t.tensor.clone()), t))
            .collect();
        let mut active_by_key: BTreeMap<(String, String), LiveTensor> = self
            .view
            .tensors()
            .iter()
            .map(|t| ((t.object.clone(), t.tensor.clone()), t.clone()))
            .collect();

        // Group multiple edits targeting the same tensor so base bytes are loaded once per tensor.
        let mut grouped: BTreeMap<(String, String), Vec<&SliceAxis>> = BTreeMap::new();
        for edit in edits {
            grouped
                .entry((edit.object.clone(), edit.tensor.clone()))
                .or_default()
                .push(&edit.slice);
        }

        let mut tensors_modified = 0usize;
        let mut tensors_restored_to_base = 0usize;
        let mut elements_modified = 0usize;
        let mut modified_tensors = Vec::new();

        for (key, slices) in grouped {
            // Only tensors that actually differ in the mounted overlay have a non-zero delta.
            let Some(orig) = orig_by_key.get(&key).copied() else {
                continue;
            };
            let Some(op_refs) = self.operand_refs.get(&key) else {
                continue;
            };
            let Some(primary_ref) = op_refs.first() else {
                continue;
            };

            let base_bf16 = load_base_bf16_bytes(store, primary_ref)?;
            if base_bf16.len() != orig.bytes.len() {
                return Err(VindexError::Parse(format!(
                    "overlay tensor `{}` byte length {} does not match base BF16 length {}",
                    orig.tensor,
                    orig.bytes.len(),
                    base_bf16.len()
                )));
            }

            let mut cur_bytes: Vec<u8> = match active_by_key.get(&key) {
                Some(active) => active.bytes.to_vec(),
                None => base_bf16.clone(),
            };
            let orig_bytes = &orig.bytes;
            let n_elems = cur_bytes.len() / 2;

            let mut touched_here = 0usize;
            for slice in slices {
                match slice {
                    SliceAxis::All => {
                        for idx in 0..n_elems {
                            update_bf16_elem(&mut cur_bytes, &base_bf16, orig_bytes, idx, scale);
                        }
                        touched_here += n_elems;
                    }
                    SliceAxis::Columns(cols) => {
                        let (rows, num_cols) = matrix_2d_dims(&orig.tensor, &orig.shape)?;
                        for &c in cols {
                            if c >= num_cols {
                                return Err(VindexError::Parse(format!(
                                    "column {c} out of range for `{}` shape {:?}",
                                    orig.tensor, orig.shape
                                )));
                            }
                            for r in 0..rows {
                                let idx = r * num_cols + c;
                                update_bf16_elem(
                                    &mut cur_bytes,
                                    &base_bf16,
                                    orig_bytes,
                                    idx,
                                    scale,
                                );
                            }
                            touched_here += rows;
                        }
                    }
                    SliceAxis::Rows(row_indices) => {
                        let (rows, num_cols) = matrix_2d_dims(&orig.tensor, &orig.shape)?;
                        for &r in row_indices {
                            if r >= rows {
                                return Err(VindexError::Parse(format!(
                                    "row {r} out of range for `{}` shape {:?}",
                                    orig.tensor, orig.shape
                                )));
                            }
                            let row_start = r * num_cols;
                            for c in 0..num_cols {
                                update_bf16_elem(
                                    &mut cur_bytes,
                                    &base_bf16,
                                    orig_bytes,
                                    row_start + c,
                                    scale,
                                );
                            }
                            touched_here += num_cols;
                        }
                    }
                }
            }

            if touched_here == 0 {
                continue;
            }
            elements_modified += touched_here;
            tensors_modified += 1;
            modified_tensors.push(orig.tensor.clone());

            if cur_bytes == base_bf16 {
                active_by_key.remove(&key);
                tensors_restored_to_base += 1;
            } else {
                let sha256 = hex_digest(&cur_bytes);
                let arc_bytes: Arc<[u8]> = Arc::from(cur_bytes);
                active_by_key.insert(
                    key,
                    LiveTensor {
                        object: orig.object.clone(),
                        tensor: orig.tensor.clone(),
                        shape: orig.shape.clone(),
                        sha256,
                        bytes: arc_bytes,
                    },
                );
            }
        }

        // Preserve deterministic mount order across remaining active tensors.
        let mut next_tensors = Vec::with_capacity(active_by_key.len());
        for orig in &self.original_tensors {
            let key = (orig.object.clone(), orig.tensor.clone());
            if let Some(t) = active_by_key.remove(&key) {
                next_tensors.push(t);
            }
        }
        let remaining = next_tensors.len();
        let overrides = rebuild_overrides(&next_tensors, &self.operand_refs)?;
        self.view = LiveWeightView::from_parts(next_tensors, overrides);

        Ok(OverlayMutationResult {
            scale,
            tensors_modified,
            tensors_restored_to_base,
            elements_modified,
            overlaid_tensors_remaining: remaining,
            modified_tensors,
        })
    }
}

fn rebuild_overrides(
    tensors: &[LiveTensor],
    operand_refs: &BTreeMap<(String, String), Vec<OperandRef>>,
) -> Result<OperandOverrides, VindexError> {
    let mut overrides = OperandOverrides::new();
    for t in tensors {
        let key = (t.object.clone(), t.tensor.clone());
        if let Some(refs) = operand_refs.get(&key) {
            for operand in refs {
                overrides.replace_bf16_overlay(operand, Arc::clone(&t.bytes))?;
            }
        }
    }
    Ok(overrides)
}

fn load_base_bf16_bytes(
    store: &OperandStore,
    operand: &OperandRef,
) -> Result<Vec<u8>, VindexError> {
    if let Ok(raw) = store.load_raw(operand) {
        if raw.dtype == "BF16" {
            return Ok(raw.bytes);
        }
    }
    let f32_vals = store.load(operand)?;
    Ok(larql_models::quant::half::encode_bf16(&f32_vals))
}

fn matrix_2d_dims(name: &str, shape: &[usize]) -> Result<(usize, usize), VindexError> {
    if shape.len() != 2 {
        return Err(VindexError::Parse(format!(
            "slice edit requires a 2-D tensor, but `{name}` has shape {shape:?}"
        )));
    }
    Ok((shape[0], shape[1]))
}

#[inline]
fn update_bf16_elem(dst: &mut [u8], base: &[u8], orig: &[u8], idx: usize, scale: f64) {
    let off = idx * 2;
    if scale == 0.0 {
        dst[off] = base[off];
        dst[off + 1] = base[off + 1];
    } else if scale == 1.0 {
        dst[off] = orig[off];
        dst[off + 1] = orig[off + 1];
    } else {
        let b = f32::from_bits(u32::from(u16::from_le_bytes([base[off], base[off + 1]])) << 16);
        let o = f32::from_bits(u32::from(u16::from_le_bytes([orig[off], orig[off + 1]])) << 16);
        let val = ((b as f64) + scale * ((o as f64) - (b as f64))) as f32;
        let bits = f32_to_bf16_rne(val).to_le_bytes();
        dst[off] = bits[0];
        dst[off + 1] = bits[1];
    }
}

#[inline]
fn f32_to_bf16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

fn hex_digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
