//! Fast in-memory delta safetensors & PEFT LoRA overlay loading over a bound read-only VINDEX3 container.
//!
//! Instead of re-encoding a full multi-GB checkpoint into a fresh `.vindex3` on every training
//! checkpoint or adapter, [`load_safetensors_overlay`] scans a candidate `.safetensors` file or
//! HF directory, skips every tensor that is byte-identical to the bound container, and installs
//! `OperandOverrides::replace_bf16` ONLY for modified tensors. [`load_lora_overlay`] merges a
//! PEFT `adapter_config.json` + `adapter_model.safetensors` adapter directly in RAM onto the
//! bound container's BF16 weights with parallel row-wise `B @ A` accumulation.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::external_overlay_io::{
    build_catalog, collect_safetensors_files, hex_digest, raw_to_bf16_bytes, raw_to_f32_vec,
    read_safetensors_header, StTensorMeta,
};
use super::live_weights::{LiveTensor, LiveWeightView};
use super::overlay_stats::{
    compute_overlay_integrity_stats, AttentionLayerDeltaNorms, OverlayIntegrityStats,
};
use super::KnowledgeOverlay;
use crate::error::VindexError;
use crate::format::vindex3::encode::segment::read_exact_at;
use crate::format::vindex3::opplan::exec::operands::OperandOverrides;
use crate::format::vindex3::opplan::{ComponentOpPlan, OperandRef};

/// Structured summary returned by `OVERLAY SAFETENSORS` / `OVERLAY LORA` (and JSON output).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalOverlaySummary {
    pub kind: String,
    pub source: String,
    pub overlaid_tensors: usize,
    pub total_scanned: usize,
    pub unchanged_skipped: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora_scale: Option<f64>,
    pub tensors: Vec<String>,
    pub delta_frobenius_norm: f64,
    pub per_layer_norms: BTreeMap<usize, f64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub per_layer_attn_frob: BTreeMap<usize, f64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub per_layer_ffn_frob: BTreeMap<usize, f64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub per_tensor_norms: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub per_layer_attn_norms: BTreeMap<usize, AttentionLayerDeltaNorms>,
    pub max_ballast_drift: f64,
    pub ballast_rows_checked: usize,
    #[serde(default)]
    pub max_rel_ballast_drift: f64,
    #[serde(default)]
    pub rel_ballast_rows_checked: usize,
    #[serde(default)]
    pub total_rel_ballast_rows: usize,
    pub elapsed_ms: f64,
}

/// Active external weight overlay mounted over a read-only VINDEX3 container.
#[derive(Debug, Clone)]
pub struct ExternalWeightOverlay {
    pub kind: &'static str,
    pub source: String,
    pub total_scanned: usize,
    pub unchanged_skipped: usize,
    pub lora_scale: Option<f64>,
    pub elapsed_ms: f64,
    pub integrity: OverlayIntegrityStats,
    pub(super) view: LiveWeightView,
    pub(super) original_tensors: Vec<LiveTensor>,
    pub(super) operand_refs: BTreeMap<(String, String), Vec<OperandRef>>,
}

impl ExternalWeightOverlay {
    pub fn summary(&self) -> ExternalOverlaySummary {
        ExternalOverlaySummary {
            kind: self.kind.to_string(),
            source: self.source.clone(),
            overlaid_tensors: self.view.tensors().len(),
            total_scanned: self.total_scanned,
            unchanged_skipped: self.unchanged_skipped,
            lora_scale: self.lora_scale,
            tensors: self
                .view
                .tensors()
                .iter()
                .map(|t| t.tensor.clone())
                .collect(),
            delta_frobenius_norm: self.integrity.delta_frobenius_norm,
            per_layer_norms: self.integrity.per_layer_norms.clone(),
            per_layer_attn_frob: self.integrity.per_layer_attn_frob.clone(),
            per_layer_ffn_frob: self.integrity.per_layer_ffn_frob.clone(),
            per_tensor_norms: self.integrity.per_tensor_norms.clone(),
            per_layer_attn_norms: self.integrity.per_layer_attn_norms.clone(),
            max_ballast_drift: self.integrity.max_ballast_drift,
            ballast_rows_checked: self.integrity.ballast_rows_checked,
            max_rel_ballast_drift: self.integrity.max_rel_ballast_drift,
            rel_ballast_rows_checked: self.integrity.rel_ballast_rows_checked,
            total_rel_ballast_rows: self.integrity.total_rel_ballast_rows,
            elapsed_ms: self.elapsed_ms,
        }
    }

    pub fn tensors(&self) -> &[LiveTensor] {
        self.view.tensors()
    }

    /// Recompute [`OverlayIntegrityStats`] against canonical Base segment bytes (required after
    /// in-memory `apply_delta_scale` or `reset_to_original` mutations).
    pub fn recompute_integrity(
        &mut self,
        container: &Path,
        plan: &ComponentOpPlan,
    ) -> Result<(), VindexError> {
        let catalog = build_catalog(container, plan)?;
        let mut seg_mmaps: BTreeMap<PathBuf, memmap2::Mmap> = BTreeMap::new();
        for loc in catalog.locations.values() {
            if !seg_mmaps.contains_key(&loc.segment_path) {
                let f = File::open(&loc.segment_path)?;
                let mm = unsafe { memmap2::Mmap::map(&f)? };
                seg_mmaps.insert(loc.segment_path.clone(), mm);
            }
        }
        self.integrity =
            compute_overlay_integrity_stats(plan, &catalog, &seg_mmaps, self.view.tensors());
        Ok(())
    }
}

impl KnowledgeOverlay {
    /// Mount an external safetensors or LoRA overlay, replacing any previous external overlay.
    pub fn set_external_overlay(&mut self, overlay: ExternalWeightOverlay) {
        self.external = Some(overlay);
        self.invalidate_live_weights();
    }

    /// Drop any mounted external overlay. Returns whether one was active.
    pub fn clear_external_overlay(&mut self) -> bool {
        let had = self.external.take().is_some();
        if had {
            self.invalidate_live_weights();
        }
        had
    }

    /// The currently mounted external overlay, if any.
    pub fn external_overlay(&self) -> Option<&ExternalWeightOverlay> {
        self.external.as_ref()
    }

    /// Mutably borrow the currently mounted external overlay and invalidate any cached merged view.
    pub fn external_overlay_mut(&mut self) -> Option<&mut ExternalWeightOverlay> {
        if self.external.is_some() {
            self.invalidate_live_weights();
        }
        self.external.as_mut()
    }
}

/// Mount a delta or full Hugging Face `.safetensors` file/directory over a bound canonical
/// VINDEX3 container. Uses zero-copy `mmap` slices and Rayon parallel comparison across all
/// tensors so unchanged tensors are skipped with zero heap allocation or hashing.
pub fn load_safetensors_overlay(
    container: &Path,
    plan: &ComponentOpPlan,
    source_path: &Path,
) -> Result<ExternalWeightOverlay, VindexError> {
    let start = std::time::Instant::now();
    let catalog = build_catalog(container, plan)?;
    let files = collect_safetensors_files(source_path)?;

    let mut seg_mmaps: BTreeMap<PathBuf, memmap2::Mmap> = BTreeMap::new();
    for loc in catalog.locations.values() {
        if !seg_mmaps.contains_key(&loc.segment_path) {
            let f = File::open(&loc.segment_path)?;
            let mm = unsafe { memmap2::Mmap::map(&f)? };
            seg_mmaps.insert(loc.segment_path.clone(), mm);
        }
    }

    let mut tensors: Vec<LiveTensor> = Vec::new();
    let mut operand_refs: BTreeMap<(String, String), Vec<OperandRef>> = BTreeMap::new();
    let mut overrides = OperandOverrides::new();
    let mut seen_keys: std::collections::BTreeSet<(String, String)> =
        std::collections::BTreeSet::new();
    let mut total_scanned = 0usize;
    let mut unchanged_skipped = 0usize;

    enum ScanOutcome {
        Unchanged,
        Changed {
            key: (String, String),
            op_refs: Vec<OperandRef>,
            live: LiveTensor,
        },
    }

    for shard_path in &files {
        let (data_start, entries) = read_safetensors_header(shard_path)?;
        let shard_file = File::open(shard_path)?;
        let shard_mmap = unsafe { memmap2::Mmap::map(&shard_file)? };
        let shard_len = shard_mmap.len() as u64;

        let mut work = Vec::new();
        for (name, meta) in entries {
            total_scanned += 1;
            let Some((obj_id, seg_tensor, expected_shape, op_refs)) = catalog.by_name.get(&name)
            else {
                continue;
            };
            if meta.shape != *expected_shape {
                return Err(VindexError::Parse(format!(
                    "overlay tensor `{name}` has shape {:?}, expected {:?}",
                    meta.shape, expected_shape
                )));
            }
            let key = (obj_id.clone(), seg_tensor.clone());
            if !seen_keys.insert(key.clone()) {
                continue;
            }
            let abs_start = data_start + meta.start;
            let abs_end = data_start + meta.end;
            if abs_end < abs_start || abs_end > shard_len {
                return Err(VindexError::Parse(format!(
                    "overlay tensor `{name}` byte range {abs_start}..{abs_end} exceeds shard length {shard_len}"
                )));
            }
            work.push((
                name,
                meta,
                key,
                expected_shape.clone(),
                op_refs.clone(),
                abs_start as usize,
                abs_end as usize,
            ));
        }

        let outcomes: Vec<Result<ScanOutcome, VindexError>> = work
            .into_par_iter()
            .map(
                |(name, meta, key, expected_shape, op_refs, abs_start, abs_end)| {
                    let raw_slice = &shard_mmap[abs_start..abs_end];
                    let base_slice: Option<&[u8]> = catalog.locations.get(&key).and_then(|loc| {
                        if loc.dtype != "BF16" {
                            return None;
                        }
                        let seg_mm = seg_mmaps.get(&loc.segment_path)?;
                        let s = loc.payload_offset as usize;
                        let e = s.checked_add(loc.len as usize)?;
                        seg_mm.get(s..e)
                    });

                    // Zero-copy parallel fast path for canonical BF16 shards: direct `memcmp` on
                    // mmap slices with zero heap allocation or hashing for unchanged tensors.
                    let bf16_bytes: Vec<u8> = if meta.dtype == "BF16" {
                        if let Some(base) = base_slice {
                            if base.len() == raw_slice.len() && base == raw_slice {
                                return Ok(ScanOutcome::Unchanged);
                            }
                        }
                        raw_slice.to_vec()
                    } else {
                        let converted = raw_to_bf16_bytes(&meta.dtype, raw_slice, &name)?;
                        if let Some(base) = base_slice {
                            if base.len() == converted.len() && base == converted.as_slice() {
                                return Ok(ScanOutcome::Unchanged);
                            }
                        }
                        converted
                    };

                    let sha256 = hex_digest(&bf16_bytes);
                    let arc_bytes: Arc<[u8]> = Arc::from(bf16_bytes);
                    let (obj_id, seg_tensor) = key.clone();
                    Ok(ScanOutcome::Changed {
                        key,
                        op_refs,
                        live: LiveTensor {
                            object: obj_id,
                            tensor: seg_tensor,
                            shape: expected_shape,
                            sha256,
                            bytes: arc_bytes,
                        },
                    })
                },
            )
            .collect();

        for outcome in outcomes {
            match outcome? {
                ScanOutcome::Unchanged => unchanged_skipped += 1,
                ScanOutcome::Changed { key, op_refs, live } => {
                    for operand in &op_refs {
                        overrides.replace_bf16_overlay(operand, Arc::clone(&live.bytes))?;
                    }
                    operand_refs.insert(key, op_refs);
                    tensors.push(live);
                }
            }
        }
    }

    let integrity = compute_overlay_integrity_stats(plan, &catalog, &seg_mmaps, &tensors);
    let original_tensors = tensors.clone();
    Ok(ExternalWeightOverlay {
        kind: "safetensors",
        source: source_path.display().to_string(),
        total_scanned,
        unchanged_skipped,
        lora_scale: None,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        integrity,
        view: LiveWeightView::from_parts(tensors, overrides),
        original_tensors,
        operand_refs,
    })
}

#[derive(Deserialize)]
struct PeftAdapterConfig {
    r: f64,
    lora_alpha: f64,
    #[serde(default)]
    alpha_pattern: BTreeMap<String, f64>,
    #[serde(default)]
    fan_in_fan_out: bool,
}

/// Mount a PEFT LoRA adapter directory (`adapter_config.json` + `adapter_model.safetensors`)
/// in memory over a bound canonical VINDEX3 container, computing `W + scale * (alpha/r) * (B @ A)`
/// directly onto the base BF16 matrices without rewriting a `.vindex3` container.
pub fn load_lora_overlay(
    container: &Path,
    plan: &ComponentOpPlan,
    adapter_path: &Path,
    scale_override: Option<f64>,
) -> Result<ExternalWeightOverlay, VindexError> {
    let start = std::time::Instant::now();
    let (adapter_dir, st_path) = if adapter_path.is_dir() {
        (
            adapter_path.to_path_buf(),
            adapter_path.join("adapter_model.safetensors"),
        )
    } else {
        let dir = adapter_path
            .parent()
            .unwrap_or(Path::new("."))
            .to_path_buf();
        (dir, adapter_path.to_path_buf())
    };
    let cfg_path = adapter_dir.join("adapter_config.json");
    if !cfg_path.is_file() {
        return Err(VindexError::Parse(format!(
            "LoRA overlay requires `{}`",
            cfg_path.display()
        )));
    }
    if !st_path.is_file() {
        return Err(VindexError::Parse(format!(
            "LoRA overlay requires `{}`",
            st_path.display()
        )));
    }
    let cfg: PeftAdapterConfig = serde_json::from_str(&std::fs::read_to_string(&cfg_path)?)
        .map_err(|e| VindexError::Parse(format!("parse `{}`: {e}", cfg_path.display())))?;
    if !cfg.r.is_finite() || cfg.r <= 0.0 {
        return Err(VindexError::Parse(format!(
            "adapter_config.json has invalid rank r={}",
            cfg.r
        )));
    }

    let catalog = build_catalog(container, plan)?;
    let (data_start, entries) = read_safetensors_header(&st_path)?;
    let st_file = File::open(&st_path)?;

    let mut pairs: BTreeMap<String, (Option<StTensorMeta>, Option<StTensorMeta>)> = BTreeMap::new();
    let total_scanned = entries.len();
    for (name, meta) in entries {
        if let Some(prefix) = name.strip_suffix(".lora_A.weight") {
            pairs.entry(prefix.to_string()).or_default().0 = Some(meta);
        } else if let Some(prefix) = name.strip_suffix(".lora_B.weight") {
            pairs.entry(prefix.to_string()).or_default().1 = Some(meta);
        }
    }
    if pairs.is_empty() {
        return Err(VindexError::Parse(format!(
            "`{}` contains no *.lora_A.weight / *.lora_B.weight pairs",
            st_path.display()
        )));
    }

    let multiplier = scale_override.unwrap_or(1.0);
    let mut open_segs: BTreeMap<PathBuf, File> = BTreeMap::new();
    let mut tensors: Vec<LiveTensor> = Vec::new();
    let mut operand_refs: BTreeMap<(String, String), Vec<OperandRef>> = BTreeMap::new();
    let mut overrides = OperandOverrides::new();
    let mut unchanged_skipped = 0usize;

    for (prefix, (a_opt, b_opt)) in pairs {
        let (Some(a_meta), Some(b_meta)) = (a_opt, b_opt) else {
            return Err(VindexError::Parse(format!(
                "LoRA module `{prefix}` is missing either lora_A or lora_B"
            )));
        };
        let stripped = prefix
            .strip_prefix("base_model.model.")
            .or_else(|| prefix.strip_prefix("base_model."))
            .unwrap_or(&prefix);
        let target_name = format!("{stripped}.weight");
        let Some((obj_id, seg_tensor, expected_shape, op_refs)) = catalog.by_name.get(&target_name)
        else {
            return Err(VindexError::Parse(format!(
                "LoRA target `{target_name}` does not match any tensor in the bound container"
            )));
        };
        if expected_shape.len() != 2 {
            return Err(VindexError::Parse(format!(
                "LoRA target `{target_name}` has shape {:?}, expected 2-D matrix",
                expected_shape
            )));
        }
        let (out_dim, in_dim) = (expected_shape[0], expected_shape[1]);
        if a_meta.shape.len() != 2 || b_meta.shape.len() != 2 {
            return Err(VindexError::Parse(format!(
                "LoRA `{prefix}` A/B tensors must be 2-D"
            )));
        }
        let rank = a_meta.shape[0];
        if a_meta.shape[1] != in_dim || b_meta.shape[0] != out_dim || b_meta.shape[1] != rank {
            return Err(VindexError::Parse(format!(
                "LoRA `{prefix}` shapes A={:?} B={:?} do not match target [{out_dim}, {in_dim}]",
                a_meta.shape, b_meta.shape
            )));
        }

        let mut a_raw = vec![0u8; (a_meta.end - a_meta.start) as usize];
        let mut b_raw = vec![0u8; (b_meta.end - b_meta.start) as usize];
        read_exact_at(&st_file, &mut a_raw, data_start + a_meta.start)?;
        read_exact_at(&st_file, &mut b_raw, data_start + b_meta.start)?;
        let a_vals = raw_to_f32_vec(&a_meta.dtype, &a_raw, &format!("{prefix}.lora_A"))?;
        let b_vals = raw_to_f32_vec(&b_meta.dtype, &b_raw, &format!("{prefix}.lora_B"))?;

        let key = (obj_id.clone(), seg_tensor.clone());
        let loc = catalog.locations.get(&key).ok_or_else(|| {
            VindexError::Parse(format!(
                "base tensor `{obj_id}/{seg_tensor}` has no canonical segment bytes"
            ))
        })?;
        let seg_file = match open_segs.get(&loc.segment_path) {
            Some(f) => f,
            None => {
                let f = File::open(&loc.segment_path)?;
                open_segs.entry(loc.segment_path.clone()).or_insert(f)
            }
        };
        let mut base_raw = vec![0u8; loc.len as usize];
        read_exact_at(seg_file, &mut base_raw, loc.payload_offset)?;
        let base_f32 = raw_to_f32_vec(&loc.dtype, &base_raw, &target_name)?;

        let alpha = cfg
            .alpha_pattern
            .iter()
            .find(|(k, _)| stripped.ends_with(k.as_str()))
            .map(|(_, &v)| v)
            .unwrap_or(cfg.lora_alpha);
        let eff_scale = multiplier * (alpha / cfg.r);

        // Compute merged BF16 rows in parallel: W[o, i] = RNE_bf16(W_base[o, i] + scale * (B @ A)[o, i]).
        let merged_f32: Vec<f32> = (0..out_dim)
            .into_par_iter()
            .flat_map_iter(|o| {
                let base_row = &base_f32[o * in_dim..(o + 1) * in_dim];
                let b_row = &b_vals[o * rank..(o + 1) * rank];
                let mut row = Vec::with_capacity(in_dim);
                for (i, &w0) in base_row.iter().enumerate() {
                    let mut acc = 0.0f64;
                    if !cfg.fan_in_fan_out {
                        for (k, &bk) in b_row.iter().enumerate() {
                            acc += (bk as f64) * (a_vals[k * in_dim + i] as f64);
                        }
                    } else {
                        for (k, &bk) in b_row.iter().enumerate() {
                            acc += (bk as f64) * (a_vals[i * rank + k] as f64);
                        }
                    }
                    row.push(((w0 as f64) + eff_scale * acc) as f32);
                }
                row
            })
            .collect();
        let bf16_bytes = larql_models::quant::half::encode_bf16(&merged_f32);

        if loc.dtype == "BF16" && base_raw == bf16_bytes {
            unchanged_skipped += 1;
            continue;
        }
        let sha256 = hex_digest(&bf16_bytes);
        let arc_bytes: Arc<[u8]> = Arc::from(bf16_bytes);
        for operand in op_refs {
            overrides.replace_bf16_overlay(operand, Arc::clone(&arc_bytes))?;
        }
        operand_refs.insert(key, op_refs.clone());
        tensors.push(LiveTensor {
            object: obj_id.clone(),
            tensor: seg_tensor.clone(),
            shape: expected_shape.clone(),
            sha256,
            bytes: arc_bytes,
        });
    }

    let mut seg_mmaps: BTreeMap<PathBuf, memmap2::Mmap> = BTreeMap::new();
    for loc in catalog.locations.values() {
        if !seg_mmaps.contains_key(&loc.segment_path) {
            if let Ok(f) = File::open(&loc.segment_path) {
                if let Ok(mm) = unsafe { memmap2::Mmap::map(&f) } {
                    seg_mmaps.insert(loc.segment_path.clone(), mm);
                }
            }
        }
    }
    let integrity = compute_overlay_integrity_stats(plan, &catalog, &seg_mmaps, &tensors);
    let original_tensors = tensors.clone();
    Ok(ExternalWeightOverlay {
        kind: "lora",
        source: adapter_path.display().to_string(),
        total_scanned,
        unchanged_skipped,
        lora_scale: Some(multiplier),
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        integrity,
        view: LiveWeightView::from_parts(tensors, overrides),
        original_tensors,
        operand_refs,
    })
}
