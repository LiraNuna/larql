//! Sparse delta-only safetensors export & apply (`export_overlay_delta` / `apply_overlay_delta`).
//!
//! Exports ONLY the tensors modified relative to Base (or relative to an active Reference overlay
//! like `v2.12c`), producing a compact `~16–32 MB` standard Hugging Face `.safetensors` patch file
//! that syncs over LAN in `< 1s` and applies bit-identically onto a base HF checkpoint.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

use serde::Serialize;
use sha2::{Digest, Sha256};

use super::encode::segment::read_segment_header;
use super::encode::SYSTEM_GRAPH_JSON;
use super::export_safetensors::LiveTensorOverrides;
use super::graph::SystemGraph;
use super::index::{ContainerAuthority, Vindex3Index};
use crate::error::VindexError;
use crate::format::filenames::INDEX_JSON;

pub const SPARSE_DELTA_SCHEMA: &str = "larql-sparse-delta/v1";

/// Structured report returned by [`export_overlay_delta`].
#[derive(Debug, Clone, Serialize)]
pub struct SparseDeltaExportReport {
    pub schema: String,
    pub output: String,
    pub diffed_against_ref: bool,
    pub tensor_count: usize,
    pub total_bytes: u64,
    pub file_bytes: u64,
    pub sha256: String,
    pub tensors: Vec<String>,
    pub elapsed_ms: f64,
}

/// Structured report returned by [`apply_overlay_delta`].
#[derive(Debug, Clone, Serialize)]
pub struct ApplyDeltaReport {
    pub output: String,
    pub base_checkpoint: String,
    pub delta_file: String,
    pub tensors_replaced: usize,
    pub total_tensors: usize,
    pub total_bytes: u64,
    pub shards_written: usize,
    pub copied_files: Vec<String>,
    pub elapsed_ms: f64,
}

/// Export ONLY the modified tensors in `live_overrides` (optionally skipping tensors whose bytes
/// are bit-identical to `ref_overrides`) into a compact `.safetensors` file at `output_file`.
pub fn export_overlay_delta(
    container: &Path,
    output_file: &Path,
    live_overrides: &LiveTensorOverrides,
    ref_overrides: Option<&LiveTensorOverrides>,
) -> Result<SparseDeltaExportReport, VindexError> {
    let start = std::time::Instant::now();
    let raw_index = std::fs::read_to_string(container.join(INDEX_JSON))?;
    let source_index_sha256 = hex_digest(raw_index.as_bytes());
    let index: Vindex3Index = serde_json::from_str(&raw_index)
        .map_err(|e| VindexError::Parse(format!("parse {INDEX_JSON}: {e}")))?;
    if index.authority != ContainerAuthority::Canonical {
        return Err(VindexError::Parse(format!(
            "export_overlay_delta requires a canonical VINDEX3 container, found {:?}",
            index.authority
        )));
    }
    let graph_name = index.system_graph.as_deref().unwrap_or(SYSTEM_GRAPH_JSON);
    let graph: SystemGraph =
        serde_json::from_str(&std::fs::read_to_string(container.join(graph_name))?)
            .map_err(|e| VindexError::Parse(format!("parse {graph_name}: {e}")))?;

    let mut canonical_by_object: BTreeMap<
        &str,
        &crate::format::vindex3::index::RepresentationEntry,
    > = BTreeMap::new();
    for entry in index
        .representations
        .values()
        .filter(|e| e.compiled_from.is_none())
    {
        canonical_by_object.insert(entry.object.as_str(), entry);
    }

    // Collect only tensors that differ from `ref_overrides` (if provided) or exist in `live_overrides`.
    let mut selected: Vec<(String, String, Vec<usize>, &[u8])> = Vec::new();
    for object in &graph.objects {
        let Some(entry) = canonical_by_object.get(object.id.as_str()) else {
            continue;
        };
        let seg_path = container.join(&entry.segment);
        let (header, _) = read_segment_header(&seg_path)?;
        let strip = common_segment_prefix(
            &object
                .source_bindings
                .iter()
                .map(|b| b.tensor_prefix.as_str())
                .collect::<Vec<_>>(),
        );
        for t in &header.tensors {
            let key = (object.id.clone(), t.name.clone());
            let Some((live_bytes, live_sha)) = live_overrides.get(&key) else {
                continue;
            };
            if let Some(ref_ov) = ref_overrides {
                if let Some((ref_bytes, ref_sha)) = ref_ov.get(&key) {
                    if ref_sha == live_sha && ref_bytes.as_ref() == live_bytes.as_ref() {
                        continue;
                    }
                }
            }
            if live_bytes.len() as u64 != t.len {
                return Err(VindexError::Parse(format!(
                    "export_overlay_delta: `{}/{}` byte length {} != expected {}",
                    object.id,
                    t.name,
                    live_bytes.len(),
                    t.len
                )));
            }
            let hf_name = reconstruct_hf_name(&strip, &t.name);
            selected.push((
                hf_name,
                t.dtype.clone(),
                t.shape.clone(),
                live_bytes.as_ref(),
            ));
        }
    }
    selected.sort_by(|a, b| a.0.cmp(&b.0));

    if let Some(parent) = output_file.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let mut header_map = serde_json::Map::new();
    let mut meta = serde_json::Map::new();
    meta.insert("format".into(), serde_json::Value::String("pt".into()));
    meta.insert(
        "larql_delta_schema".into(),
        serde_json::Value::String(SPARSE_DELTA_SCHEMA.into()),
    );
    meta.insert(
        "larql_delta_mode".into(),
        serde_json::Value::String("replace_tensors".into()),
    );
    meta.insert(
        "tensor_count".into(),
        serde_json::Value::String(selected.len().to_string()),
    );
    meta.insert(
        "diffed_against_ref".into(),
        serde_json::Value::String(ref_overrides.is_some().to_string()),
    );
    meta.insert(
        "source_index_sha256".into(),
        serde_json::Value::String(source_index_sha256),
    );
    header_map.insert("__metadata__".into(), serde_json::Value::Object(meta));

    let mut offset = 0u64;
    let mut tensor_names = Vec::with_capacity(selected.len());
    for (hf_name, dtype, shape, bytes) in &selected {
        let len = bytes.len() as u64;
        header_map.insert(
            hf_name.clone(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, offset + len],
            }),
        );
        tensor_names.push(hf_name.clone());
        offset += len;
    }

    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))
        .map_err(|e| VindexError::Parse(format!("serialise delta header: {e}")))?;
    let header_len = header_bytes.len() as u64;

    let file = File::create(output_file)?;
    let mut w = BufWriter::with_capacity(4 << 20, file);
    let mut hasher = Sha256::new();
    let len_le = header_len.to_le_bytes();
    w.write_all(&len_le)?;
    hasher.update(len_le);
    w.write_all(&header_bytes)?;
    hasher.update(&header_bytes);
    for (_, _, _, bytes) in &selected {
        w.write_all(bytes)?;
        hasher.update(bytes);
    }
    w.flush()?;

    Ok(SparseDeltaExportReport {
        schema: SPARSE_DELTA_SCHEMA.to_string(),
        output: output_file.display().to_string(),
        diffed_against_ref: ref_overrides.is_some(),
        tensor_count: selected.len(),
        total_bytes: offset,
        file_bytes: 8 + header_len + offset,
        sha256: hex_bytes(&hasher.finalize()),
        tensors: tensor_names,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Apply a sparse `delta.safetensors` file exported by [`export_overlay_delta`] onto an existing
/// Hugging Face checkpoint directory `base_checkpoint`, writing a complete bit-exact checkpoint
/// to `output_dir` (preserving config, tokenizer, custom `*.py` files, and shard layout).
pub fn apply_overlay_delta(
    base_checkpoint: &Path,
    delta_file: &Path,
    output_dir: &Path,
    overwrite: bool,
) -> Result<ApplyDeltaReport, VindexError> {
    let start = std::time::Instant::now();
    if !base_checkpoint.is_dir() {
        return Err(VindexError::Parse(format!(
            "apply_overlay_delta: base checkpoint `{}` is not a directory",
            base_checkpoint.display()
        )));
    }
    if !delta_file.is_file() {
        return Err(VindexError::Parse(format!(
            "apply_overlay_delta: delta file `{}` does not exist",
            delta_file.display()
        )));
    }
    if output_dir.exists() {
        if overwrite {
            std::fs::remove_dir_all(output_dir)?;
        } else {
            return Err(VindexError::Parse(format!(
                "apply_overlay_delta: destination `{}` already exists (pass overwrite=true)",
                output_dir.display()
            )));
        }
    }
    std::fs::create_dir_all(output_dir)?;

    let delta_tensors = read_raw_safetensors(delta_file)?;
    let mut unused_delta: BTreeSet<String> = delta_tensors.keys().cloned().collect();

    // Copy all non-safetensors files (config.json, tokenizer*, *.py, chat_template.jinja, etc.).
    let mut shard_files: Vec<String> = Vec::new();
    let mut copied_files: Vec<String> = Vec::new();
    for entry in std::fs::read_dir(base_checkpoint)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.ends_with(".safetensors") {
            shard_files.push(name.to_string());
        } else {
            std::fs::copy(&path, output_dir.join(name))?;
            copied_files.push(name.to_string());
        }
    }
    shard_files.sort();
    copied_files.sort();
    if shard_files.is_empty() {
        return Err(VindexError::Parse(format!(
            "apply_overlay_delta: `{}` contains no .safetensors shards",
            base_checkpoint.display()
        )));
    }

    let mut tensors_replaced = 0usize;
    let mut total_tensors = 0usize;
    let mut total_bytes = 0u64;

    for shard_name in &shard_files {
        let src_path = base_checkpoint.join(shard_name);
        let dst_path = output_dir.join(shard_name);
        let (meta_obj, entries, payload_start) = read_safetensors_index(&src_path)?;
        let mut src_file = File::open(&src_path)?;

        // If this shard contains zero replaced tensors, copy it directly without re-parsing payload!
        let hits: usize = entries
            .iter()
            .filter(|e| delta_tensors.contains_key(&e.name))
            .count();
        if hits == 0 {
            total_tensors += entries.len();
            total_bytes += entries.iter().map(|e| e.end - e.start).sum::<u64>();
            std::fs::copy(&src_path, &dst_path)?;
            continue;
        }

        let mut new_header = serde_json::Map::new();
        if let Some(m) = meta_obj {
            new_header.insert("__metadata__".into(), m);
        }
        let mut offset = 0u64;
        for e in &entries {
            if let Some(rep) = delta_tensors.get(&e.name) {
                if rep.dtype != e.dtype || rep.shape != e.shape {
                    return Err(VindexError::Parse(format!(
                        "apply_overlay_delta: tensor `{}` mismatch: delta=({}, {:?}) vs base=({}, {:?})",
                        e.name, rep.dtype, rep.shape, e.dtype, e.shape
                    )));
                }
                let len = rep.bytes.len() as u64;
                new_header.insert(
                    e.name.clone(),
                    serde_json::json!({
                        "dtype": e.dtype,
                        "shape": e.shape,
                        "data_offsets": [offset, offset + len],
                    }),
                );
                offset += len;
                tensors_replaced += 1;
                unused_delta.remove(&e.name);
            } else {
                let len = e.end - e.start;
                new_header.insert(
                    e.name.clone(),
                    serde_json::json!({
                        "dtype": e.dtype,
                        "shape": e.shape,
                        "data_offsets": [offset, offset + len],
                    }),
                );
                offset += len;
            }
            total_tensors += 1;
        }
        total_bytes += offset;

        let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(new_header))
            .map_err(|e| VindexError::Parse(format!("serialise patched shard header: {e}")))?;
        let mut out = BufWriter::with_capacity(8 << 20, File::create(&dst_path)?);
        out.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
        out.write_all(&hdr_bytes)?;
        let mut buf = Vec::new();
        for e in &entries {
            if let Some(rep) = delta_tensors.get(&e.name) {
                out.write_all(&rep.bytes)?;
            } else {
                let len = (e.end - e.start) as usize;
                use std::io::Seek;
                src_file.seek(std::io::SeekFrom::Start(payload_start + e.start))?;
                buf.resize(len, 0);
                src_file.read_exact(&mut buf)?;
                out.write_all(&buf)?;
            }
        }
        out.flush()?;
    }

    if !unused_delta.is_empty() {
        return Err(VindexError::Parse(format!(
            "apply_overlay_delta: {} delta tensor(s) not found in base checkpoint: {:?}",
            unused_delta.len(),
            unused_delta
        )));
    }

    Ok(ApplyDeltaReport {
        output: output_dir.display().to_string(),
        base_checkpoint: base_checkpoint.display().to_string(),
        delta_file: delta_file.display().to_string(),
        tensors_replaced,
        total_tensors,
        total_bytes,
        shards_written: shard_files.len(),
        copied_files,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    })
}

struct RawTensor {
    dtype: String,
    shape: Vec<u64>,
    bytes: Vec<u8>,
}

struct ShardTensorEntry {
    name: String,
    dtype: String,
    shape: Vec<u64>,
    start: u64,
    end: u64,
}

fn read_safetensors_index(
    path: &Path,
) -> Result<(Option<serde_json::Value>, Vec<ShardTensorEntry>, u64), VindexError> {
    let mut f = File::open(path)?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let hdr_len = u64::from_le_bytes(len_buf);
    let mut hdr_bytes = vec![0u8; hdr_len as usize];
    f.read_exact(&mut hdr_bytes)?;
    let hdr: serde_json::Value = serde_json::from_slice(&hdr_bytes).map_err(|e| {
        VindexError::Parse(format!("parse safetensors header {}: {e}", path.display()))
    })?;
    let obj = hdr.as_object().ok_or_else(|| {
        VindexError::Parse(format!(
            "safetensors header {} must be JSON object",
            path.display()
        ))
    })?;
    let mut meta_out = None;
    let mut entries = Vec::new();
    for (name, val) in obj {
        if name == "__metadata__" {
            meta_out = Some(val.clone());
            continue;
        }
        let dtype = val
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| VindexError::Parse(format!("tensor `{name}` missing dtype")))?
            .to_string();
        let shape: Vec<u64> = val
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| VindexError::Parse(format!("tensor `{name}` missing shape")))?
            .iter()
            .map(|v| {
                v.as_u64()
                    .ok_or_else(|| VindexError::Parse(format!("bad shape on `{name}`")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let offs = val
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .filter(|a| a.len() == 2)
            .ok_or_else(|| VindexError::Parse(format!("tensor `{name}` missing data_offsets")))?;
        let start = offs[0]
            .as_u64()
            .ok_or_else(|| VindexError::Parse(format!("bad start offset on `{name}`")))?;
        let end = offs[1]
            .as_u64()
            .ok_or_else(|| VindexError::Parse(format!("bad end offset on `{name}`")))?;
        entries.push(ShardTensorEntry {
            name: name.clone(),
            dtype,
            shape,
            start,
            end,
        });
    }
    entries.sort_by_key(|e| e.start);
    Ok((meta_out, entries, 8 + hdr_len))
}

fn read_raw_safetensors(path: &Path) -> Result<BTreeMap<String, RawTensor>, VindexError> {
    let raw = std::fs::read(path)?;
    if raw.len() < 8 {
        return Err(VindexError::Parse(format!(
            "safetensors `{}` truncated (< 8 bytes)",
            path.display()
        )));
    }
    let (_, entries, payload_start) = read_safetensors_index(path)?;
    let pstart = payload_start as usize;
    let mut out = BTreeMap::new();
    for e in entries {
        let s = pstart + e.start as usize;
        let end = pstart + e.end as usize;
        if end > raw.len() || s > end {
            return Err(VindexError::Parse(format!(
                "delta tensor `{}` offsets [{}, {}] out of bounds",
                e.name, e.start, e.end
            )));
        }
        out.insert(
            e.name,
            RawTensor {
                dtype: e.dtype,
                shape: e.shape,
                bytes: raw[s..end].to_vec(),
            },
        );
    }
    Ok(out)
}

fn common_segment_prefix(prefixes: &[&str]) -> String {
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

fn reconstruct_hf_name(strip: &str, relative: &str) -> String {
    if strip.is_empty() {
        relative.to_string()
    } else if relative.is_empty() {
        strip.to_string()
    } else {
        format!("{strip}.{relative}")
    }
}

fn hex_digest(bytes: &[u8]) -> String {
    hex_bytes(&Sha256::digest(bytes))
}

fn hex_bytes(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
