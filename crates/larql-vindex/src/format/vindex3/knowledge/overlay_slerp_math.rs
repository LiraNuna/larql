//! Numerical interpolation kernels, IEEE-754 RNE BF16 encoding, and head/KV-group
//! freeze-slice helpers for [`super::overlay_slerp`].

use std::collections::BTreeMap;

use super::overlay_interference::{bf16_to_f64, TensorKey};
use super::overlay_ops::SliceAxis;
use super::overlay_slerp::{SlerpMode, SlerpSpec};
use crate::error::VindexError;
use crate::format::vindex3::opplan::ComponentOpPlan;

#[derive(Clone, Copy)]
pub(super) struct ResolvedRule {
    pub(super) mode: SlerpMode,
    pub(super) t: f64,
    pub(super) ignore_other: bool,
    pub(super) allow_obtuse: bool,
}

pub(super) struct ResolvedFreezeTargets {
    pub(super) heads: Vec<(usize, usize)>,
    pub(super) kvs: Vec<(usize, usize)>,
}

pub(super) fn collect_freeze_heads_and_kvs(
    plan: &ComponentOpPlan,
    spec: &SlerpSpec,
) -> Result<ResolvedFreezeTargets, VindexError> {
    let mut heads = spec.freeze_heads.clone();
    let mut kvs = spec.freeze_kv_groups.clone();
    for raw in &spec.freeze_slices {
        let s = raw.trim();
        let Some((lpart, rest)) = s.split_once('.') else {
            return Err(VindexError::Parse(format!(
                "slerp_overlays freeze_slices `{raw}` must have form `L<layer>.H<head>` or `L<layer>.KV<group>`"
            )));
        };
        let layer: usize = lpart
            .strip_prefix('L')
            .or_else(|| lpart.strip_prefix('l'))
            .ok_or_else(|| VindexError::Parse(format!("invalid layer prefix in `{raw}`")))?
            .parse()
            .map_err(|_| VindexError::Parse(format!("invalid layer index in `{raw}`")))?;
        let ru = rest.to_ascii_uppercase();
        if let Some(kv_str) = ru.strip_prefix("KV") {
            let kv: usize = kv_str
                .parse()
                .map_err(|_| VindexError::Parse(format!("invalid KV index in `{raw}`")))?;
            kvs.push((layer, kv));
        } else if let Some(h_str) = ru.strip_prefix('H') {
            let h: usize = h_str
                .parse()
                .map_err(|_| VindexError::Parse(format!("invalid head index in `{raw}`")))?;
            heads.push((layer, h));
        } else {
            return Err(VindexError::Parse(format!(
                "slerp_overlays freeze_slices `{raw}` must end in `.H<n>` or `.KV<n>`"
            )));
        }
    }
    let n_layers = plan.layers.len();
    for &(l, h) in &heads {
        if l >= n_layers {
            return Err(VindexError::Parse(format!(
                "slerp_overlays freeze L{l:02}.H{h:02}: layer out of range 0..{n_layers}"
            )));
        }
        let attn = plan.layers[l].attention.softmax().ok_or_else(|| {
            VindexError::Parse(format!(
                "slerp_overlays freeze L{l:02}.H{h:02}: layer {l} is not softmax attention"
            ))
        })?;
        if h >= attn.num_q_heads {
            return Err(VindexError::Parse(format!(
                "slerp_overlays freeze L{l:02}.H{h:02}: head out of range 0..{}",
                attn.num_q_heads
            )));
        }
    }
    for &(l, kv) in &kvs {
        if l >= n_layers {
            return Err(VindexError::Parse(format!(
                "slerp_overlays freeze L{l:02}.KV{kv}: layer out of range 0..{n_layers}"
            )));
        }
        let attn = plan.layers[l].attention.softmax().ok_or_else(|| {
            VindexError::Parse(format!(
                "slerp_overlays freeze L{l:02}.KV{kv}: layer {l} is not softmax attention"
            ))
        })?;
        if kv >= attn.num_kv_heads {
            return Err(VindexError::Parse(format!(
                "slerp_overlays freeze L{l:02}.KV{kv}: KV group out of range 0..{}",
                attn.num_kv_heads
            )));
        }
    }
    Ok(ResolvedFreezeTargets { heads, kvs })
}

pub(super) fn push_head_freeze_slices(
    plan: &ComponentOpPlan,
    layer: usize,
    head: usize,
    out: &mut BTreeMap<TensorKey, Vec<SliceAxis>>,
) -> Result<(), VindexError> {
    let attn = plan.layers[layer]
        .attention
        .softmax()
        .ok_or_else(|| VindexError::Parse(format!("layer {layer} is not softmax attention")))?;
    let hd = attn.head_dim;
    let range: Vec<usize> = (head * hd..(head + 1) * hd).collect();
    let fused_q_gate = attn
        .output_gate
        .as_ref()
        .is_some_and(|g| g.spec.source == larql_models::config::GateSource::FusedQueryProjection);
    let q_range: Vec<usize> = if fused_q_gate {
        (head * 2 * hd..(head + 1) * 2 * hd).collect()
    } else {
        range.clone()
    };
    out.entry((attn.q.object.clone(), attn.q.tensor.clone()))
        .or_default()
        .push(SliceAxis::Rows(q_range.clone()));
    if let Some(ref qb) = attn.q_bias {
        out.entry((qb.object.clone(), qb.tensor.clone()))
            .or_default()
            .push(SliceAxis::Rows(q_range));
    }
    out.entry((attn.o.object.clone(), attn.o.tensor.clone()))
        .or_default()
        .push(SliceAxis::Columns(range.clone()));
    if let Some(ref gate) = attn.output_gate {
        if !fused_q_gate {
            let gp = &gate.projection;
            let rows = if gp.shape.first().copied() == Some(attn.num_q_heads) {
                vec![head]
            } else {
                range
            };
            out.entry((gp.object.clone(), gp.tensor.clone()))
                .or_default()
                .push(SliceAxis::Rows(rows));
        }
    }
    Ok(())
}

pub(super) fn push_kv_freeze_slices(
    plan: &ComponentOpPlan,
    layer: usize,
    kv: usize,
    out: &mut BTreeMap<TensorKey, Vec<SliceAxis>>,
) -> Result<(), VindexError> {
    let attn = plan.layers[layer]
        .attention
        .softmax()
        .ok_or_else(|| VindexError::Parse(format!("layer {layer} is not softmax attention")))?;
    let hd = attn.head_dim;
    let range: Vec<usize> = (kv * hd..(kv + 1) * hd).collect();
    out.entry((attn.k.object.clone(), attn.k.tensor.clone()))
        .or_default()
        .push(SliceAxis::Rows(range.clone()));
    if let Some(ref kb) = attn.k_bias {
        out.entry((kb.object.clone(), kb.tensor.clone()))
            .or_default()
            .push(SliceAxis::Rows(range.clone()));
    }
    if !attn.v_from_k {
        out.entry((attn.v.object.clone(), attn.v.tensor.clone()))
            .or_default()
            .push(SliceAxis::Rows(range.clone()));
        if let Some(ref vb) = attn.v_bias {
            out.entry((vb.object.clone(), vb.tensor.clone()))
                .or_default()
                .push(SliceAxis::Rows(range));
        }
    }
    Ok(())
}

pub(super) fn compute_merged_bf16(
    tensor_name: &str,
    base_f32: &[f32],
    base_bf16: &[u8],
    bytes_a: Option<&[u8]>,
    bytes_b: Option<&[u8]>,
    rule: ResolvedRule,
) -> Result<Vec<u8>, VindexError> {
    let n = base_f32.len();
    match rule.mode {
        SlerpMode::Base => return Ok(base_bf16.to_vec()),
        SlerpMode::Primary => return Ok(bytes_a.unwrap_or(base_bf16).to_vec()),
        SlerpMode::Donor => return Ok(bytes_b.unwrap_or(base_bf16).to_vec()),
        SlerpMode::ScalePrimary => {
            if !rule.ignore_other && bytes_b.is_some_and(|b| b != base_bf16) {
                return Err(VindexError::Parse(format!(
                    "slerp_overlays scale_primary on `{tensor_name}` refused non-zero donor delta (set ignore_other=true to override)"
                )));
            }
            if rule.t == 0.0 || bytes_a.is_none() {
                return Ok(base_bf16.to_vec());
            }
            if rule.t == 1.0 {
                return Ok(bytes_a.unwrap().to_vec());
            }
            return Ok(scale_delta_bf16(base_f32, bytes_a.unwrap(), rule.t));
        }
        SlerpMode::ScaleDonor => {
            if !rule.ignore_other && bytes_a.is_some_and(|a| a != base_bf16) {
                return Err(VindexError::Parse(format!(
                    "slerp_overlays scale_donor on `{tensor_name}` refused non-zero primary delta (set ignore_other=true to override)"
                )));
            }
            if rule.t == 0.0 || bytes_b.is_none() {
                return Ok(base_bf16.to_vec());
            }
            if rule.t == 1.0 {
                return Ok(bytes_b.unwrap().to_vec());
            }
            return Ok(scale_delta_bf16(base_f32, bytes_b.unwrap(), rule.t));
        }
        SlerpMode::SlerpUnit | SlerpMode::SlerpRaw | SlerpMode::Lerp => {}
    }

    if rule.t == 0.0 {
        return Ok(bytes_a.unwrap_or(base_bf16).to_vec());
    }
    if rule.t == 1.0 {
        return Ok(bytes_b.unwrap_or(base_bf16).to_vec());
    }

    let mut da = vec![0.0f64; n];
    let mut db = vec![0.0f64; n];
    if let Some(a) = bytes_a {
        for (i, ch) in a.chunks_exact(2).enumerate() {
            da[i] = bf16_to_f64(ch[0], ch[1]) - base_f32[i] as f64;
        }
    }
    if let Some(b) = bytes_b {
        for (i, ch) in b.chunks_exact(2).enumerate() {
            db[i] = bf16_to_f64(ch[0], ch[1]) - base_f32[i] as f64;
        }
    }

    let t = rule.t;
    let (wa, wb) = if matches!(rule.mode, SlerpMode::Lerp) {
        (1.0 - t, t)
    } else {
        let na = l2_norm_f64(&da);
        let nb = l2_norm_f64(&db);
        if na < 1e-8 || nb < 1e-8 {
            (1.0 - t, t)
        } else {
            let dot: f64 = da.iter().zip(&db).map(|(&x, &y)| (x / na) * (y / nb)).sum();
            let cos_om = dot.clamp(-1.0, 1.0);
            let om = cos_om.acos();
            if om < 1e-4 {
                (1.0 - t, t)
            } else if matches!(rule.mode, SlerpMode::SlerpRaw) {
                if !rule.allow_obtuse && cos_om < -0.05 {
                    return Err(VindexError::Parse(format!(
                        "slerp_overlays slerp_raw on `{tensor_name}` refused obtuse vectors (cos={cos_om:.4}, omega={:.2} deg)",
                        om.to_degrees()
                    )));
                }
                if om > std::f64::consts::PI - 1e-4 {
                    (1.0 - t, t)
                } else {
                    let so = om.sin();
                    (((1.0 - t) * om).sin() / so, (t * om).sin() / so)
                }
            } else if om > std::f64::consts::PI - 1e-4 {
                (1.0 - t, t)
            } else {
                // `slerp_unit`: unit-sphere SLERP direction scaled by `(1-t)*na + t*nb`.
                let so = om.sin();
                let c_a = ((1.0 - t) * om).sin() / so;
                let c_b = (t * om).sin() / so;
                let dir_norm = (c_a * c_a + c_b * c_b + 2.0 * c_a * c_b * cos_om)
                    .max(0.0)
                    .sqrt();
                let mag = (1.0 - t) * na + t * nb;
                if dir_norm > 0.0 {
                    ((mag / dir_norm) * (c_a / na), (mag / dir_norm) * (c_b / nb))
                } else {
                    (1.0 - t, t)
                }
            }
        }
    };

    let mut out = vec![0u8; n * 2];
    for i in 0..n {
        let val = (base_f32[i] as f64 + wa * da[i] + wb * db[i]) as f32;
        let bits = f32_to_bf16_rne(val).to_le_bytes();
        out[i * 2] = bits[0];
        out[i * 2 + 1] = bits[1];
    }
    Ok(out)
}

fn scale_delta_bf16(base_f32: &[f32], src_bf16: &[u8], scale: f64) -> Vec<u8> {
    let mut out = vec![0u8; base_f32.len() * 2];
    for (i, ch) in src_bf16.chunks_exact(2).enumerate() {
        let b = base_f32[i] as f64;
        let c = bf16_to_f64(ch[0], ch[1]);
        let val = (b + scale * (c - b)) as f32;
        let bits = f32_to_bf16_rne(val).to_le_bytes();
        out[i * 2] = bits[0];
        out[i * 2 + 1] = bits[1];
    }
    out
}

pub(super) fn pin_slices_to_base(
    tensor_name: &str,
    shape: &[usize],
    out_bytes: &mut [u8],
    base_bf16: &[u8],
    slices: &[SliceAxis],
) -> Result<(), VindexError> {
    for slice in slices {
        match slice {
            SliceAxis::All => out_bytes.copy_from_slice(base_bf16),
            SliceAxis::Rows(rows_idx) => {
                if shape.len() == 1 {
                    let dim = shape[0];
                    for &r in rows_idx {
                        if r >= dim {
                            return Err(VindexError::Parse(format!(
                                "slerp_overlays index {r} out of range for 1-D `{tensor_name}` {shape:?}"
                            )));
                        }
                        let off = r * 2;
                        out_bytes[off] = base_bf16[off];
                        out_bytes[off + 1] = base_bf16[off + 1];
                    }
                    continue;
                }
                if shape.len() != 2 {
                    return Err(VindexError::Parse(format!(
                        "slerp_overlays row freeze requires 1-D or 2-D tensor, got `{tensor_name}` {shape:?}"
                    )));
                }
                let (rows, cols) = (shape[0], shape[1]);
                let row_bytes = cols * 2;
                for &r in rows_idx {
                    if r >= rows {
                        return Err(VindexError::Parse(format!(
                            "slerp_overlays row {r} out of range for `{tensor_name}` {shape:?}"
                        )));
                    }
                    let off = r * row_bytes;
                    out_bytes[off..off + row_bytes]
                        .copy_from_slice(&base_bf16[off..off + row_bytes]);
                }
            }
            SliceAxis::Columns(cols_idx) => {
                if shape.len() != 2 {
                    return Err(VindexError::Parse(format!(
                        "slerp_overlays col freeze requires 2-D tensor, got `{tensor_name}` {shape:?}"
                    )));
                }
                let (rows, cols) = (shape[0], shape[1]);
                for &c in cols_idx {
                    if c >= cols {
                        return Err(VindexError::Parse(format!(
                            "slerp_overlays col {c} out of range for `{tensor_name}` {shape:?}"
                        )));
                    }
                    for r in 0..rows {
                        let off = (r * cols + c) * 2;
                        out_bytes[off] = base_bf16[off];
                        out_bytes[off + 1] = base_bf16[off + 1];
                    }
                }
            }
        }
    }
    Ok(())
}

fn l2_norm_f64(v: &[f64]) -> f64 {
    let max_abs = v.iter().fold(0.0f64, |acc, &x| acc.max(x.abs()));
    if max_abs == 0.0 {
        return 0.0;
    }
    let sum_sq: f64 = v
        .iter()
        .map(|&x| {
            let s = x / max_abs;
            s * s
        })
        .sum();
    max_abs * sum_sq.sqrt()
}

pub(super) fn encode_bf16_rne(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    out
}

#[inline]
pub(super) fn f32_to_bf16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}
