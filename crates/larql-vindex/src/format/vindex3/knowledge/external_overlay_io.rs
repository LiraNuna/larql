//! Safetensors header parsing, canonical plan catalog construction, and dtype helpers
//! shared by [`super::external_overlay`] (`load_safetensors_overlay`, `load_lora_overlay`)
//! and [`super::overlay_stats`].

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::error::VindexError;
use crate::format::filenames::INDEX_JSON;
use crate::format::vindex3::encode::segment::{read_exact_at, read_segment_header};
use crate::format::vindex3::encode::SYSTEM_GRAPH_JSON;
use crate::format::vindex3::graph::SystemGraph;
use crate::format::vindex3::index::{ContainerAuthority, Vindex3Index};
use crate::format::vindex3::opplan::{ComponentOpPlan, LayerAttention, LayerFfn, OperandRef};

pub(super) struct BaseTensorLocation {
    pub(super) segment_path: PathBuf,
    pub(super) payload_offset: u64,
    pub(super) len: u64,
    pub(super) dtype: String,
}

pub(super) struct PlanTensorCatalog {
    /// Maps HF tensor name (and bare segment tensor name) -> `(object_id, segment_tensor, shape, Vec<OperandRef>)`.
    pub(super) by_name: BTreeMap<String, (String, String, Vec<usize>, Vec<OperandRef>)>,
    /// Canonical segment byte location for every `(object_id, segment_tensor)`.
    pub(super) locations: BTreeMap<(String, String), BaseTensorLocation>,
}

pub(super) fn build_catalog(
    container: &Path,
    plan: &ComponentOpPlan,
) -> Result<PlanTensorCatalog, VindexError> {
    let raw_index = std::fs::read_to_string(container.join(INDEX_JSON))?;
    let index: Vindex3Index = serde_json::from_str(&raw_index)
        .map_err(|e| VindexError::Parse(format!("parse {INDEX_JSON}: {e}")))?;
    if index.authority != ContainerAuthority::Canonical {
        return Err(VindexError::Parse(format!(
            "external weight overlay requires a canonical VINDEX3 container, found {:?}",
            index.authority
        )));
    }
    let graph_name = index.system_graph.as_deref().unwrap_or(SYSTEM_GRAPH_JSON);
    let graph_raw = std::fs::read_to_string(container.join(graph_name))?;
    let graph: SystemGraph = serde_json::from_str(&graph_raw)
        .map_err(|e| VindexError::Parse(format!("parse {graph_name}: {e}")))?;

    let mut strip_by_object: BTreeMap<String, String> = BTreeMap::new();
    for obj in &graph.objects {
        let prefixes: Vec<&str> = obj
            .source_bindings
            .iter()
            .map(|b| b.tensor_prefix.as_str())
            .collect();
        strip_by_object.insert(obj.id.clone(), common_segment_prefix(&prefixes));
    }

    let mut locations: BTreeMap<(String, String), BaseTensorLocation> = BTreeMap::new();
    for entry in index
        .representations
        .values()
        .filter(|e| e.compiled_from.is_none())
    {
        let seg_path = container.join(&entry.segment);
        if !seg_path.is_file() {
            continue;
        }
        let (header, payload_start) = read_segment_header(&seg_path)?;
        for t in header.tensors {
            locations.insert(
                (entry.object.clone(), t.name),
                BaseTensorLocation {
                    segment_path: seg_path.clone(),
                    payload_offset: payload_start + t.offset,
                    len: t.len,
                    dtype: t.dtype,
                },
            );
        }
    }

    // Collect every OperandRef the executable plan reads (matrices, norms, conv kernels, biases).
    let mut grouped: BTreeMap<(String, String), (Vec<usize>, Vec<OperandRef>)> = BTreeMap::new();
    let mut record = |op: &OperandRef| {
        let entry = grouped
            .entry((op.object.clone(), op.tensor.clone()))
            .or_insert_with(|| (op.shape.clone(), Vec::new()));
        if !entry.1.contains(op) {
            entry.1.push(op.clone());
        }
    };
    for planned in plan.planned_operands() {
        record(&planned.operand);
    }
    if let Some(norm) = &plan.final_norm {
        record(&norm.weight);
    }
    for layer in &plan.layers {
        for norm in [
            &layer.pre_attention_norm,
            &layer.post_attention_norm,
            &layer.pre_ffn_norm,
            &layer.post_ffn_norm,
        ]
        .into_iter()
        .flatten()
        {
            record(&norm.weight);
        }
        if let Some(s) = &layer.layer_scale {
            record(s);
        }
        match &layer.attention {
            LayerAttention::Softmax(attn) => {
                if let Some(qk) = &attn.qk_norm {
                    record(&qk.q);
                    record(&qk.k);
                }
                for b in [&attn.q_bias, &attn.k_bias, &attn.v_bias, &attn.o_bias]
                    .into_iter()
                    .flatten()
                {
                    record(b);
                }
            }
            LayerAttention::ShortConv(sc) => {
                record(&sc.conv_weight);
                for b in [&sc.in_proj_bias, &sc.conv_bias, &sc.out_proj_bias]
                    .into_iter()
                    .flatten()
                {
                    record(b);
                }
            }
            _ => {}
        }
        if let Some(LayerFfn::Dense(ffn)) = &layer.ffn {
            record(&ffn.down);
            record(&ffn.up);
            if let Some(g) = &ffn.gate {
                record(g);
            }
        }
    }

    let mut by_name: BTreeMap<String, (String, String, Vec<usize>, Vec<OperandRef>)> =
        BTreeMap::new();
    for ((obj_id, seg_tensor), (shape, refs)) in grouped {
        let strip = strip_by_object
            .get(&obj_id)
            .map(String::as_str)
            .unwrap_or("");
        let hf_name = reconstruct_hf_name(strip, &seg_tensor);
        by_name.insert(
            hf_name,
            (
                obj_id.clone(),
                seg_tensor.clone(),
                shape.clone(),
                refs.clone(),
            ),
        );
        by_name
            .entry(seg_tensor.clone())
            .or_insert((obj_id, seg_tensor, shape, refs));
    }

    Ok(PlanTensorCatalog { by_name, locations })
}

pub(super) struct StTensorMeta {
    pub(super) dtype: String,
    pub(super) shape: Vec<usize>,
    pub(super) start: u64,
    pub(super) end: u64,
}

pub(super) fn read_safetensors_header(
    path: &Path,
) -> Result<(u64, BTreeMap<String, StTensorMeta>), VindexError> {
    let file = File::open(path)?;
    let mut len_buf = [0u8; 8];
    read_exact_at(&file, &mut len_buf, 0)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len > 256 * 1024 * 1024 {
        return Err(VindexError::Parse(format!(
            "safetensors `{}` header length {header_len} is implausibly large",
            path.display()
        )));
    }
    let mut header_bytes = vec![0u8; header_len as usize];
    read_exact_at(&file, &mut header_bytes, 8)?;
    let map: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&header_bytes)
        .map_err(|e| {
            VindexError::Parse(format!(
                "parse safetensors header `{}`: {e}",
                path.display()
            ))
        })?;
    let mut out = BTreeMap::new();
    for (name, val) in map {
        if name == "__metadata__" {
            continue;
        }
        let dtype = val
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| VindexError::Parse(format!("safetensors `{name}` missing dtype")))?
            .to_string();
        let shape: Vec<usize> = val
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| VindexError::Parse(format!("safetensors `{name}` missing shape")))?
            .iter()
            .map(|v| {
                v.as_u64().map(|n| n as usize).ok_or_else(|| {
                    VindexError::Parse(format!("safetensors `{name}` invalid shape"))
                })
            })
            .collect::<Result<_, _>>()?;
        let offsets = val
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                VindexError::Parse(format!("safetensors `{name}` missing data_offsets"))
            })?;
        let start = offsets.first().and_then(|v| v.as_u64()).ok_or_else(|| {
            VindexError::Parse(format!("safetensors `{name}` invalid start offset"))
        })?;
        let end = offsets.get(1).and_then(|v| v.as_u64()).ok_or_else(|| {
            VindexError::Parse(format!("safetensors `{name}` invalid end offset"))
        })?;
        if end < start {
            return Err(VindexError::Parse(format!(
                "safetensors `{name}` has inverted offsets [{start}, {end}]"
            )));
        }
        out.insert(
            name,
            StTensorMeta {
                dtype,
                shape,
                start,
                end,
            },
        );
    }
    Ok((8 + header_len, out))
}

pub(super) fn collect_safetensors_files(path: &Path) -> Result<Vec<PathBuf>, VindexError> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if !path.is_dir() {
        return Err(VindexError::Parse(format!(
            "safetensors overlay path `{}` does not exist",
            path.display()
        )));
    }
    let index_path = path.join("model.safetensors.index.json");
    if index_path.is_file() {
        let raw = std::fs::read_to_string(&index_path)?;
        let val: serde_json::Value = serde_json::from_str(&raw)
            .map_err(|e| VindexError::Parse(format!("parse `{}`: {e}", index_path.display())))?;
        let weight_map = val
            .get("weight_map")
            .and_then(|v| v.as_object())
            .ok_or_else(|| {
                VindexError::Parse("model.safetensors.index.json missing weight_map".into())
            })?;
        let mut names: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        for v in weight_map.values() {
            if let Some(s) = v.as_str() {
                names.insert(s.to_string());
            }
        }
        return Ok(names.into_iter().map(|n| path.join(n)).collect());
    }
    let single = path.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(path)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("safetensors"))
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(VindexError::Parse(format!(
            "directory `{}` contains no .safetensors files",
            path.display()
        )));
    }
    Ok(files)
}

pub(super) fn raw_to_bf16_bytes(
    dtype: &str,
    raw: &[u8],
    name: &str,
) -> Result<Vec<u8>, VindexError> {
    match dtype {
        "BF16" => Ok(raw.to_vec()),
        "F32" => {
            if !raw.len().is_multiple_of(4) {
                return Err(VindexError::Parse(format!(
                    "`{name}` F32 byte length invalid"
                )));
            }
            let vals: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok(larql_models::quant::half::encode_bf16(&vals))
        }
        "F16" => {
            let vals = larql_models::quant::half::decode_f16(raw);
            Ok(larql_models::quant::half::encode_bf16(&vals))
        }
        other => Err(VindexError::Parse(format!(
            "tensor `{name}` has unsupported overlay dtype `{other}` (expected BF16, F16, or F32)"
        ))),
    }
}

pub(super) fn raw_to_f32_vec(dtype: &str, raw: &[u8], name: &str) -> Result<Vec<f32>, VindexError> {
    match dtype {
        "F32" => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        "BF16" => Ok(raw
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect()),
        "F16" => Ok(larql_models::quant::half::decode_f16(raw)),
        other => Err(VindexError::Parse(format!(
            "LoRA tensor `{name}` has unsupported dtype `{other}`"
        ))),
    }
}

pub(super) fn common_segment_prefix(prefixes: &[&str]) -> String {
    let Some(first) = prefixes.first() else {
        return String::new();
    };
    let mut common: Vec<&str> = first.split('.').collect();
    for prefix in &prefixes[1..] {
        let segments: Vec<&str> = prefix.split('.').collect();
        let shared = common
            .iter()
            .zip(&segments)
            .take_while(|(a, b)| a == b)
            .count();
        common.truncate(shared);
    }
    common.join(".")
}

pub(super) fn reconstruct_hf_name(strip: &str, relative: &str) -> String {
    if strip.is_empty() {
        relative.to_string()
    } else if relative.is_empty() {
        strip.to_string()
    } else {
        format!("{strip}.{relative}")
    }
}

pub(super) fn hex_digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
