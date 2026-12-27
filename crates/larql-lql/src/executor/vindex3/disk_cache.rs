//! Persistent on-disk Base cache (`--base-cache <DIR>`) for VINDEX3 sessions.
//!
//! Caches immutable unpatched Base artifacts across separate `larql` CLI invocations:
//! - Base final-normed hidden states (`hidden_<fp>_<ph>.bin`) for `LOGIT DIFF` / `DIFF LOGIT DIFF`
//! - Base `DlaReport`s (`dla_<fp>_<kh>.json`) for `DIFF DLA`
//! - Base frozen-prefix layer checkpoints (`layer_<fp>_<ph>_L<l>.bin`) for `first_dirty_layer` skip
//!
//! Every entry is keyed by a SHA-256 fingerprint of the bound container's `index.json` plus the
//! active `RepresentationSource` (`stored` / `auto` / `transient`), ensuring zero stale cross-model
//! or cross-representation hits. Writes are atomic (`tmp` + `rename`) and corrupt/partial files
//! degrade cleanly to a cache miss.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use larql_kv::PrefixContinuation;
use larql_vindex::format::vindex3::opplan::exec::continuation::LayerContinuationGeometry;
use larql_vindex::format::vindex3::opplan::exec::operands::RepresentationSource;
use sha2::{Digest, Sha256};

use super::dla::DlaReport;
use super::overrides::{BaseDlaCacheKey, BaseLayerCheckpoint, PreparedCacheKey};
use super::SoftPromptState;

const HIDDEN_MAGIC: &[u8; 8] = b"LQHB0001";
const ATTN_ROW_MAGIC: &[u8; 8] = b"LQAT0001";
const LAYER_MAGIC: &[u8; 8] = b"LQLC0001";
const SEQKL_NORM_MAGIC: &[u8; 8] = b"SQNM0001";
const DIRTY_KV_MAGIC: &[u8; 8] = b"LQDK0001";
const DIRTY_ROWS_MAGIC: &[u8; 8] = b"LQDR0001";

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Deterministic cache-namespace fingerprint for a session's active weight overlay + soft prompt.
/// - Returns `Some("")` for untouched Base (zero patched tensors, no soft prompt), preserving exact
///   legacy filenames (`hidden_<fp>_<ph>.bin`, `dla_<fp>_<kh>.json`, `layer_<fp>_<ph>_L<l>.bin`).
/// - Returns `Some("<24hex>")` for any deterministic external overlay / weight edit / soft prompt.
/// - Returns `None` when `weight_key` is `None` (uncacheable compose vector edits).
pub(crate) fn state_fingerprint(
    weight_key: Option<&PreparedCacheKey>,
    soft_prompt: Option<&SoftPromptState>,
) -> Option<String> {
    let wkey = weight_key?;
    if wkey.patched_tensors().is_empty() && soft_prompt.is_none() {
        return Some(String::new());
    }
    let mut sorted: Vec<(&str, &str)> = wkey
        .patched_tensors()
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_str()))
        .collect();
    sorted.sort_unstable_by_key(|(name, _)| *name);
    let mut h = Sha256::new();
    h.update((sorted.len() as u64).to_le_bytes());
    for (name, sha) in sorted {
        h.update((name.len() as u64).to_le_bytes());
        h.update(name.as_bytes());
        h.update((sha.len() as u64).to_le_bytes());
        h.update(sha.as_bytes());
    }
    if let Some(sp) = soft_prompt {
        h.update(b"sp:");
        h.update(sp.sha256.as_bytes());
    }
    Some(hex_prefix(&h.finalize(), 12))
}

/// Prefix-exact cache fingerprint for `layer_L` input checkpoints (`0..layer`).
///
/// Uses `ComponentOpPlan` directly (100% model-agnostic, fail-closed): excludes ONLY tensors
/// mapped to layer `>= layer` (including `final_norm` / `output`), while retaining all
/// `< layer`, embedding, and unmapped tensors.
pub(crate) fn prefix_state_fingerprint(
    plan: &larql_vindex::format::vindex3::opplan::ComponentOpPlan,
    weight_key: Option<&PreparedCacheKey>,
    soft_prompt: Option<&SoftPromptState>,
    layer: usize,
) -> Option<String> {
    let wkey = weight_key?;
    let tmap = super::ref_overlay::tensor_layer_map(plan);
    let mut kept: Vec<(&str, &str)> = Vec::new();
    for (name, sha) in wkey.patched_tensors() {
        if tmap.get(name.as_str()).is_some_and(|&tl| tl >= layer) {
            continue;
        }
        kept.push((name.as_str(), sha.as_str()));
    }
    if kept.is_empty() && soft_prompt.is_none() {
        return Some(String::new());
    }
    kept.sort_unstable_by_key(|(name, _)| *name);
    let mut h = Sha256::new();
    h.update((kept.len() as u64).to_le_bytes());
    for (name, sha) in kept {
        h.update((name.len() as u64).to_le_bytes());
        h.update(name.as_bytes());
        h.update((sha.len() as u64).to_le_bytes());
        h.update(sha.as_bytes());
    }
    if let Some(sp) = soft_prompt {
        h.update(b"sp:");
        h.update(sp.sha256.as_bytes());
    }
    Some(hex_prefix(&h.finalize(), 12))
}

#[derive(serde::Deserialize)]
struct DiskDlaEntry {
    report: DlaReport,
    #[serde(default)]
    head_vecs: Vec<(usize, usize, Vec<f32>, Vec<f32>)>,
}

#[derive(serde::Serialize)]
struct DiskDlaEntryRef<'a> {
    report: &'a DlaReport,
    head_vecs: Vec<(usize, usize, Vec<f32>, Vec<f32>)>,
}

pub(crate) struct DiskBaseCache {
    base_dir: Option<PathBuf>,
    ref_dir: Option<PathBuf>,
    fingerprint: String,
}

impl DiskBaseCache {
    pub(crate) fn new(
        base_dir: Option<PathBuf>,
        ref_dir: Option<PathBuf>,
        container_path: &Path,
        rep_source: RepresentationSource,
        sim_bf16: bool,
    ) -> Self {
        let mut h = Sha256::new();
        let index_path = container_path.join("index.json");
        if let Ok(bytes) = fs::read(&index_path) {
            h.update(&bytes);
        } else {
            h.update(container_path.to_string_lossy().as_bytes());
        }
        h.update(b"\0");
        let rep_tag = match rep_source {
            RepresentationSource::Stored => "stored",
            RepresentationSource::Auto => "auto",
            RepresentationSource::Transient => "transient",
        };
        h.update(rep_tag.as_bytes());
        if sim_bf16 {
            h.update(b"\0sim_bf16");
        }
        let digest = h.finalize();
        let fingerprint = hex_prefix(&digest, 12);
        Self {
            base_dir,
            ref_dir,
            fingerprint,
        }
    }

    pub(crate) fn dir_for_state(&self, state_fp: &str) -> Option<&Path> {
        if state_fp.is_empty() {
            self.base_dir.as_deref().or(self.ref_dir.as_deref())
        } else {
            self.ref_dir.as_deref().or(self.base_dir.as_deref())
        }
    }

    pub(crate) fn get_hidden(&self, state_fp: &str, prompt_ids: &[u32]) -> Option<Vec<f32>> {
        let path = self.hidden_path(state_fp, prompt_ids)?;
        let bytes = fs::read(&path).ok()?;
        decode_f32_vec(&bytes, HIDDEN_MAGIC)
    }

    pub(crate) fn put_hidden(&self, state_fp: &str, prompt_ids: &[u32], hidden: &[f32]) {
        let Some(dir) = self.dir_for_state(state_fp) else {
            return;
        };
        let Some(path) = self.hidden_path(state_fp, prompt_ids) else {
            return;
        };
        let buf = encode_f32_vec(hidden, HIDDEN_MAGIC);
        let _ = write_atomic(dir, &path, &buf);
    }

    pub(crate) fn get_attn_row(
        &self,
        state_fp: &str,
        prompt_ids: &[u32],
        layer: usize,
        query_pos: usize,
    ) -> Option<Vec<f32>> {
        let path = self.attn_row_path(state_fp, prompt_ids, layer, query_pos)?;
        let bytes = fs::read(&path).ok()?;
        decode_f32_vec(&bytes, ATTN_ROW_MAGIC)
    }

    pub(crate) fn put_attn_row(
        &self,
        state_fp: &str,
        prompt_ids: &[u32],
        layer: usize,
        query_pos: usize,
        weights: &[f32],
    ) {
        let Some(dir) = self.dir_for_state(state_fp) else {
            return;
        };
        let Some(path) = self.attn_row_path(state_fp, prompt_ids, layer, query_pos) else {
            return;
        };
        let buf = encode_f32_vec(weights, ATTN_ROW_MAGIC);
        let _ = write_atomic(dir, &path, &buf);
    }

    pub(crate) fn get_dla(&self, state_fp: &str, key: &BaseDlaCacheKey) -> Option<DlaReport> {
        let path = self.dla_path(state_fp, key)?;
        let raw = fs::read_to_string(&path).ok()?;
        if let Ok(mut entry) = serde_json::from_str::<DiskDlaEntry>(&raw) {
            if !entry.head_vecs.is_empty() {
                let map: std::collections::HashMap<(usize, usize), (Vec<f32>, Vec<f32>)> = entry
                    .head_vecs
                    .into_iter()
                    .map(|(l, h, ho, hp)| ((l, h), (ho, hp)))
                    .collect();
                for row in &mut entry.report.top_heads {
                    if let Some((ho, hp)) = map.get(&(row.layer, row.head)) {
                        row.head_out = ho.clone();
                        row.head_proj = hp.clone();
                    }
                }
            }
            return Some(entry.report);
        }
        serde_json::from_str(&raw).ok()
    }

    pub(crate) fn put_dla(&self, state_fp: &str, key: &BaseDlaCacheKey, report: &DlaReport) {
        let Some(dir) = self.dir_for_state(state_fp) else {
            return;
        };
        let Some(path) = self.dla_path(state_fp, key) else {
            return;
        };
        let head_vecs: Vec<(usize, usize, Vec<f32>, Vec<f32>)> = report
            .top_heads
            .iter()
            .filter(|r| !r.head_out.is_empty() && !r.head_proj.is_empty())
            .map(|r| (r.layer, r.head, r.head_out.clone(), r.head_proj.clone()))
            .collect();
        let entry = DiskDlaEntryRef { report, head_vecs };
        if let Ok(bytes) = serde_json::to_vec(&entry) {
            let _ = write_atomic(dir, &path, &bytes);
        }
    }

    pub(crate) fn get_layer_exact(
        &self,
        state_fp: &str,
        prompt_ids: &[u32],
        layer: usize,
    ) -> Option<BaseLayerCheckpoint> {
        let path = self.layer_path(state_fp, prompt_ids, layer)?;
        let bytes = fs::read(&path).ok()?;
        let ckpt = decode_layer_checkpoint(&bytes)?;
        (ckpt.rows.len() == prompt_ids.len()).then_some(ckpt)
    }

    pub(crate) fn get_layer_at_most(
        &self,
        state_fp: &str,
        prompt_ids: &[u32],
        max_layer: usize,
    ) -> Option<(usize, BaseLayerCheckpoint)> {
        if max_layer == 0 {
            return None;
        }
        let dir = self.dir_for_state(state_fp)?;
        let prefix = format!(
            "layer_{}{}_{}_L",
            self.fingerprint,
            state_suffix(state_fp),
            prompt_hash(prompt_ids)
        );
        let mut candidates: Vec<(usize, PathBuf)> = Vec::new();
        let entries = fs::read_dir(dir).ok()?;
        for entry in entries.flatten() {
            let fname = entry.file_name();
            let Some(name) = fname.to_str() else { continue };
            let Some(rest) = name.strip_prefix(&prefix) else {
                continue;
            };
            let Some(num_str) = rest.strip_suffix(".bin") else {
                continue;
            };
            let Ok(layer) = num_str.parse::<usize>() else {
                continue;
            };
            if layer > 0 && layer <= max_layer {
                candidates.push((layer, entry.path()));
            }
        }
        candidates.sort_by_key(|a| std::cmp::Reverse(a.0));
        for (layer, path) in candidates {
            let Ok(bytes) = fs::read(&path) else { continue };
            let Some(ckpt) = decode_layer_checkpoint(&bytes) else {
                continue;
            };
            if ckpt.rows.len() == prompt_ids.len() {
                return Some((layer, ckpt));
            }
        }
        None
    }

    pub(crate) fn put_layer(
        &self,
        state_fp: &str,
        prompt_ids: &[u32],
        layer: usize,
        ckpt: &BaseLayerCheckpoint,
    ) {
        if layer == 0 {
            return;
        }
        let Some(dir) = self.dir_for_state(state_fp) else {
            return;
        };
        let Some(path) = self.layer_path(state_fp, prompt_ids, layer) else {
            return;
        };
        let buf = encode_layer_checkpoint(ckpt);
        let _ = write_atomic(dir, &path, &buf);
    }

    pub(crate) fn get_seq_kl_normed(
        &self,
        state_fp: &str,
        prompt_ids: &[u32],
        s_pos: usize,
        e_pos: usize,
    ) -> Option<Vec<Vec<f32>>> {
        let path = self.seq_kl_normed_path(state_fp, prompt_ids, s_pos, e_pos)?;
        let bytes = fs::read(&path).ok()?;
        decode_rows_matrix(&bytes, SEQKL_NORM_MAGIC)
    }

    pub(crate) fn put_seq_kl_normed(
        &self,
        state_fp: &str,
        prompt_ids: &[u32],
        s_pos: usize,
        e_pos: usize,
        rows: &[Vec<f32>],
    ) {
        let Some(dir) = self.dir_for_state(state_fp) else {
            return;
        };
        let Some(path) = self.seq_kl_normed_path(state_fp, prompt_ids, s_pos, e_pos) else {
            return;
        };
        let buf = encode_rows_matrix(rows, SEQKL_NORM_MAGIC);
        let _ = write_atomic(dir, &path, &buf);
    }

    pub(crate) fn get_dirty_prefix_kv(
        &self,
        prefix_fp: &str,
        layer: usize,
        sim_bf16: bool,
        prompt_ids: &[u32],
        expected_geometry: &[LayerContinuationGeometry],
    ) -> Option<(PrefixContinuation, Vec<Vec<f32>>)> {
        if layer == 0 {
            return None;
        }
        let path = self.dirty_kv_path(prefix_fp, prompt_ids, layer, sim_bf16)?;
        let bytes = fs::read(&path).ok()?;
        decode_dirty_prefix_kv(&bytes, expected_geometry, layer, prompt_ids.len())
    }

    pub(crate) fn put_dirty_prefix_kv(
        &self,
        prefix_fp: &str,
        layer: usize,
        sim_bf16: bool,
        prompt_ids: &[u32],
        kv: &PrefixContinuation,
        rows: &[Vec<f32>],
    ) {
        if layer == 0 {
            return;
        }
        let Some(dir) = self.dir_for_state(prefix_fp) else {
            return;
        };
        let Some(path) = self.dirty_kv_path(prefix_fp, prompt_ids, layer, sim_bf16) else {
            return;
        };
        let Some(buf) = encode_dirty_prefix_kv(kv, layer, rows) else {
            return;
        };
        let _ = write_atomic(dir, &path, &buf);
    }

    pub(crate) fn get_json<T: serde::de::DeserializeOwned>(
        &self,
        state_fp: &str,
        file_name: &str,
    ) -> Option<T> {
        let dir = self.dir_for_state(state_fp)?;
        let path = dir.join(format!("{}_{file_name}", self.fingerprint));
        let raw = fs::read_to_string(path).ok()?;
        serde_json::from_str(&raw).ok()
    }

    pub(crate) fn put_json<T: serde::Serialize>(&self, state_fp: &str, file_name: &str, val: &T) {
        let Some(dir) = self.dir_for_state(state_fp) else {
            return;
        };
        let path = dir.join(format!("{}_{file_name}", self.fingerprint));
        if let Ok(bytes) = serde_json::to_vec(val) {
            let _ = write_atomic(dir, &path, &bytes);
        }
    }

    pub(crate) fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    fn hidden_path(&self, state_fp: &str, prompt_ids: &[u32]) -> Option<PathBuf> {
        Some(self.dir_for_state(state_fp)?.join(format!(
            "hidden_{}{}_{}.bin",
            self.fingerprint,
            state_suffix(state_fp),
            prompt_hash(prompt_ids)
        )))
    }

    fn attn_row_path(
        &self,
        state_fp: &str,
        prompt_ids: &[u32],
        layer: usize,
        query_pos: usize,
    ) -> Option<PathBuf> {
        Some(self.dir_for_state(state_fp)?.join(format!(
            "attn_{}{}_{}_L{}_q{}.bin",
            self.fingerprint,
            state_suffix(state_fp),
            prompt_hash(prompt_ids),
            layer,
            query_pos
        )))
    }

    fn dla_path(&self, state_fp: &str, key: &BaseDlaCacheKey) -> Option<PathBuf> {
        Some(self.dir_for_state(state_fp)?.join(format!(
            "dla_{}{}_{}.json",
            self.fingerprint,
            state_suffix(state_fp),
            dla_key_hash(key)
        )))
    }

    fn layer_path(&self, state_fp: &str, prompt_ids: &[u32], layer: usize) -> Option<PathBuf> {
        Some(self.dir_for_state(state_fp)?.join(format!(
            "layer_{}{}_{}_L{}.bin",
            self.fingerprint,
            state_suffix(state_fp),
            prompt_hash(prompt_ids),
            layer
        )))
    }

    fn seq_kl_normed_path(
        &self,
        state_fp: &str,
        prompt_ids: &[u32],
        s_pos: usize,
        e_pos: usize,
    ) -> Option<PathBuf> {
        Some(self.dir_for_state(state_fp)?.join(format!(
            "seqkl_norm_{}{}_{}_{}_{}.bin",
            self.fingerprint,
            state_suffix(state_fp),
            prompt_hash(prompt_ids),
            s_pos,
            e_pos
        )))
    }

    fn dirty_kv_path(
        &self,
        prefix_fp: &str,
        prompt_ids: &[u32],
        layer: usize,
        sim_bf16: bool,
    ) -> Option<PathBuf> {
        let bf16_tag = if sim_bf16 { "_bf16" } else { "" };
        Some(self.dir_for_state(prefix_fp)?.join(format!(
            "dirtykv_{}{}_{}_L{}{}.bin",
            self.fingerprint,
            state_suffix(prefix_fp),
            prompt_hash(prompt_ids),
            layer,
            bf16_tag
        )))
    }
}

fn state_suffix(state_fp: &str) -> String {
    if state_fp.is_empty() {
        String::new()
    } else {
        format!("_ov{state_fp}")
    }
}

fn prompt_hash(prompt_ids: &[u32]) -> String {
    let mut h = Sha256::new();
    h.update((prompt_ids.len() as u64).to_le_bytes());
    for &id in prompt_ids {
        h.update(id.to_le_bytes());
    }
    hex_prefix(&h.finalize(), 12)
}

fn dla_key_hash(key: &BaseDlaCacheKey) -> String {
    let mut h = Sha256::new();
    h.update((key.prompt_ids.len() as u64).to_le_bytes());
    for &id in &key.prompt_ids {
        h.update(id.to_le_bytes());
    }
    h.update(key.token_id_a.to_le_bytes());
    h.update(key.token_id_b.to_le_bytes());
    h.update((key.layers.len() as u64).to_le_bytes());
    for &l in &key.layers {
        h.update((l as u64).to_le_bytes());
    }
    let flags = (u8::from(key.want_columns))
        | (u8::from(key.want_heads) << 1)
        | (u8::from(key.want_channels) << 2);
    h.update([flags]);
    hex_prefix(&h.finalize(), 12)
}

fn hex_prefix(bytes: &[u8], n: usize) -> String {
    let mut s = String::with_capacity(n * 2);
    for &b in bytes.iter().take(n) {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn write_atomic(dir: &Path, target: &Path, data: &[u8]) -> std::io::Result<()> {
    fs::create_dir_all(dir)?;
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp = dir.join(format!(".tmp_{pid}_{seq}"));
    let mut f = fs::File::create(&tmp)?;
    f.write_all(data)?;
    drop(f);
    if fs::rename(&tmp, target).is_err() {
        let _ = fs::remove_file(&tmp);
    }
    Ok(())
}

fn encode_f32_vec(vals: &[f32], magic: &[u8; 8]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(12 + vals.len() * 4);
    buf.extend_from_slice(magic);
    buf.extend_from_slice(&(vals.len() as u32).to_le_bytes());
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf
}

fn decode_f32_vec(bytes: &[u8], magic: &[u8; 8]) -> Option<Vec<f32>> {
    if bytes.len() < 12 || &bytes[..8] != magic {
        return None;
    }
    let len = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
    let payload = &bytes[12..];
    if payload.len() != len.checked_mul(4)? {
        return None;
    }
    Some(
        payload
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

fn encode_layer_checkpoint(ckpt: &BaseLayerCheckpoint) -> Vec<u8> {
    let seq_len = ckpt.rows.len();
    let hidden = ckpt.rows.first().map_or(0, Vec::len);
    let has_emb = ckpt.emb_last.as_ref().is_some_and(|e| e.len() == hidden);
    let n_prefix = if ckpt.post_attn_last.len() == ckpt.post_layer_last.len()
        && ckpt.post_attn_last.iter().all(|v| v.len() == hidden)
        && ckpt.post_layer_last.iter().all(|v| v.len() == hidden)
    {
        ckpt.post_attn_last.len()
    } else {
        0
    };
    let total_floats = (seq_len + usize::from(has_emb) + 2 * n_prefix) * hidden;
    let mut buf = Vec::with_capacity(21 + total_floats * 4);
    buf.extend_from_slice(LAYER_MAGIC);
    buf.extend_from_slice(&(seq_len as u32).to_le_bytes());
    buf.extend_from_slice(&(hidden as u32).to_le_bytes());
    buf.push(u8::from(has_emb));
    buf.extend_from_slice(&(n_prefix as u32).to_le_bytes());
    for row in &ckpt.rows {
        for &v in row {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    if has_emb {
        if let Some(emb) = &ckpt.emb_last {
            for &v in emb {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    for row in ckpt.post_attn_last.iter().take(n_prefix) {
        for &v in row {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    for row in ckpt.post_layer_last.iter().take(n_prefix) {
        for &v in row {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    buf
}

fn decode_layer_checkpoint(bytes: &[u8]) -> Option<BaseLayerCheckpoint> {
    if bytes.len() < 21 || &bytes[..8] != LAYER_MAGIC {
        return None;
    }
    let seq_len = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
    let hidden = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
    let has_emb = bytes[16] != 0;
    let n_prefix = u32::from_le_bytes(bytes[17..21].try_into().ok()?) as usize;
    let total_rows = seq_len
        .checked_add(usize::from(has_emb))?
        .checked_add(n_prefix.checked_mul(2)?)?;
    let expected = total_rows.checked_mul(hidden)?.checked_mul(4)?;
    let payload = &bytes[21..];
    if payload.len() != expected {
        return None;
    }
    let mut iter = payload
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    let rows = take_rows(&mut iter, seq_len, hidden);
    let emb_last = has_emb.then(|| iter.by_ref().take(hidden).collect());
    let post_attn_last = take_rows(&mut iter, n_prefix, hidden);
    let post_layer_last = take_rows(&mut iter, n_prefix, hidden);
    Some(BaseLayerCheckpoint {
        rows,
        emb_last,
        post_attn_last,
        post_layer_last,
    })
}

fn take_rows(iter: &mut impl Iterator<Item = f32>, n: usize, hidden: usize) -> Vec<Vec<f32>> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(iter.by_ref().take(hidden).collect());
    }
    out
}

fn encode_rows_matrix(rows: &[Vec<f32>], magic: &[u8; 8]) -> Vec<u8> {
    let nrows = rows.len();
    let cols = rows.first().map_or(0, Vec::len);
    let mut buf = Vec::with_capacity(16 + nrows * cols * 4);
    buf.extend_from_slice(magic);
    buf.extend_from_slice(&(nrows as u32).to_le_bytes());
    buf.extend_from_slice(&(cols as u32).to_le_bytes());
    for row in rows {
        for &v in row {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    buf
}

fn decode_rows_matrix(bytes: &[u8], magic: &[u8; 8]) -> Option<Vec<Vec<f32>>> {
    if bytes.len() < 16 || &bytes[..8] != magic {
        return None;
    }
    let nrows = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
    let cols = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
    let expected = nrows.checked_mul(cols)?.checked_mul(4)?;
    let payload = &bytes[16..];
    if payload.len() != expected {
        return None;
    }
    let mut iter = payload
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    Some(take_rows(&mut iter, nrows, cols))
}

fn encode_dirty_prefix_kv(
    kv: &PrefixContinuation,
    layer: usize,
    rows: &[Vec<f32>],
) -> Option<Vec<u8>> {
    let kv_bytes = kv.encode_prefix_layers(layer)?;
    let rows_bytes = encode_rows_matrix(rows, DIRTY_ROWS_MAGIC);
    let kv_len = u32::try_from(kv_bytes.len()).ok()?;
    let mut buf = Vec::with_capacity(12 + kv_bytes.len() + rows_bytes.len());
    buf.extend_from_slice(DIRTY_KV_MAGIC);
    buf.extend_from_slice(&kv_len.to_le_bytes());
    buf.extend_from_slice(&kv_bytes);
    buf.extend_from_slice(&rows_bytes);
    Some(buf)
}

fn decode_dirty_prefix_kv(
    bytes: &[u8],
    expected_geometry: &[LayerContinuationGeometry],
    expected_saved_layers: usize,
    expected_position: usize,
) -> Option<(PrefixContinuation, Vec<Vec<f32>>)> {
    if bytes.len() < 12 || &bytes[..8] != DIRTY_KV_MAGIC {
        return None;
    }
    let kv_len = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
    let kv_end = 12usize.checked_add(kv_len)?;
    let kv_slice = bytes.get(12..kv_end)?;
    let rows_slice = bytes.get(kv_end..)?;
    let kv = PrefixContinuation::decode_prefix_layers(
        kv_slice,
        expected_geometry,
        expected_saved_layers,
        expected_position,
    )?;
    let rows = decode_rows_matrix(rows_slice, DIRTY_ROWS_MAGIC)?;
    if rows.len() != expected_position {
        return None;
    }
    Some((kv, rows))
}
