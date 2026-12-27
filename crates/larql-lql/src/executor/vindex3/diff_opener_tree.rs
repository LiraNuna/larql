//! 2–3 token opener probability-tree probe (`diff_opener_tree`) for instant Wart-1 / Wart-4 detection.
//!
//! Runs a tiny `depth = 2..3`, `branch = 3` beam probe starting at the end of each prompt (e.g.
//! right after `<think>\n`) across 32–64 prompts in parallel (`workers: N`) on CPU (`0 MB GPU`),
//! reusing `--ref-cache` for Reference trees and `PrefixStateCache` for shared chat-template
//! prefixes. Computes exact `Ref` vs `Cand` continuation probability mass over `pos0 → pos1 [→ pos2]`,
//! flagging newly emerging continuations (`p_cand >= flag_prob` & `Δp >= flag_delta`) and bad
//! bigram/fallback patterns (`"Let need"`, `"Let are"`, `"Solve "`, `"Let's parse"`, etc.).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use larql_inference::vindex3::{LogitsSession, Vindex3Session};
use larql_kv::PrefixContinuation;
use larql_vindex::format::vindex3::opplan::exec::controls::with_sim_bf16_residual;
use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared, prefill_prepared_embeds, prefill_prepared_observed_resumed, Plane,
    ResumePoint,
};
use larql_vindex::tokenizers::Tokenizer;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::disk_cache::prefix_state_fingerprint;
use super::generate::GreedyPromptSpec;
use super::ref_overlay::{first_dirty_layer_between, resolve_diff_ref};
use super::{
    encode_raw_prompt, prefix_cache, prepared_operands_for_session, PreparedCache,
    PreparedCacheKey, SoftPromptState, V3Runtime,
};
use crate::error::LqlError;
use crate::executor::Session;

/// Options controlling [`Session::diff_opener_tree`].
#[derive(Debug, Clone)]
pub struct DiffOpenerTreeOptions {
    pub prompts: Vec<GreedyPromptSpec>,
    /// Tree depth in tokens (`1..=3`; default `2` for `pos0 → pos1` bigrams).
    pub depth: usize,
    /// Top-K branches expanded at each node (`1..=6`; default `3`).
    pub branch: usize,
    /// Parallel worker threads across prompts (`default 4`).
    pub workers: usize,
    /// Minimum Candidate probability to flag a newly emerging continuation (default `0.05`).
    pub flag_prob: f32,
    /// Minimum probability increase `p_cand - p_ref` to flag an emerging continuation (default `0.03`).
    pub flag_delta: f32,
    /// Optional substring patterns for broken openers / fallback-stack leaks (e.g. `"Let need"`).
    pub bad_patterns: Vec<String>,
    /// Emulate `bf16` residual rounding (`None` = session default).
    pub sim_bf16: Option<bool>,
}

impl Default for DiffOpenerTreeOptions {
    fn default() -> Self {
        Self {
            prompts: Vec::new(),
            depth: 2,
            branch: 3,
            workers: 4,
            flag_prob: 0.05,
            flag_delta: 0.03,
            bad_patterns: Vec::new(),
            sim_bf16: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedOpenerPath {
    token_ids: Vec<u32>,
    prob: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedOpenerTree {
    paths: Vec<CachedOpenerPath>,
}

/// One `pos0 → pos1 [→ pos2]` continuation path compared between Reference and Candidate.
#[derive(Debug, Clone, Serialize)]
pub struct OpenerPathDelta {
    pub token_ids: Vec<u32>,
    pub text: String,
    pub ref_prob: f32,
    pub cand_prob: f32,
    pub delta_prob: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matched_bad_pattern: Option<String>,
}

/// Global worst-emerging opener alert entry inside [`DiffOpenerTreeReport`].
#[derive(Debug, Clone, Serialize)]
pub struct OpenerFlagSummary {
    pub prompt_id: String,
    pub text: String,
    pub ref_prob: f32,
    pub cand_prob: f32,
    pub delta_prob: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matched_bad_pattern: Option<String>,
}

/// Per-prompt opener probability-tree diff.
#[derive(Debug, Clone, Serialize)]
pub struct OpenerTreePromptReport {
    pub id: String,
    pub prompt_tokens: usize,
    pub ref_cached: bool,
    pub prefill_resumed: bool,
    pub top1_ref_path: String,
    pub top1_cand_path: String,
    pub top1_changed: bool,
    pub total_variation_dist: f32,
    pub ref_bad_mass: f32,
    pub cand_bad_mass: f32,
    pub delta_bad_mass: f32,
    pub emerging_flags: Vec<OpenerPathDelta>,
    pub top_paths: Vec<OpenerPathDelta>,
    pub elapsed_ms: f64,
}

/// Batch summary of [`Session::diff_opener_tree`].
#[derive(Debug, Clone, Serialize)]
pub struct DiffOpenerTreeReport {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_source: Option<String>,
    pub depth: usize,
    pub branch: usize,
    pub workers_used: usize,
    pub sim_bf16: bool,
    pub flag_prob: f32,
    pub flag_delta: f32,
    pub prompts_evaluated: usize,
    pub ref_cached_count: usize,
    pub prefill_resumed_count: usize,
    pub top1_changed_count: usize,
    pub mean_tv_dist: f32,
    pub total_emerging_flags: usize,
    pub bad_pattern_prompts_ref: usize,
    pub bad_pattern_prompts_cand: usize,
    pub mean_ref_bad_mass: f32,
    pub mean_cand_bad_mass: f32,
    pub worst_emerging: Vec<OpenerFlagSummary>,
    pub items: Vec<OpenerTreePromptReport>,
    pub elapsed_ms: f64,
}

impl Session {
    /// Probe exact `depth = 1..=3`, `branch = 1..=6` continuation trees on Reference vs Candidate
    /// across prompts to detect broken `pos0→pos1` bigrams and fallback-stack leaks on CPU.
    pub fn diff_opener_tree(
        &self,
        opts: &DiffOpenerTreeOptions,
    ) -> Result<DiffOpenerTreeReport, LqlError> {
        if opts.prompts.is_empty() {
            return Err(LqlError::Execution(
                "diff_opener_tree requires at least one prompt".into(),
            ));
        }
        let start = std::time::Instant::now();
        let depth = opts.depth.clamp(1, 3);
        let branch = opts.branch.clamp(1, 6);
        let session_sim_bf16 = self.sim_bf16;
        let sim_bf16 = opts.sim_bf16.unwrap_or(session_sim_bf16);
        let ref_sim_bf16 = if opts.sim_bf16.is_none() {
            session_sim_bf16
        } else {
            false
        };

        let (runtime, tokenizer, overlay, bos_token, prepared_cache) =
            self.v3_text_program("DIFF OPENER TREE")?;
        if !prefix_cache::plan_supports_prefix_cache(runtime) {
            return Err(LqlError::Execution(
                "diff_opener_tree requires a single-stream cloneable continuation topology".into(),
            ));
        }
        let ref_state = resolve_diff_ref(runtime, prepared_cache)?;
        let (cand_ops, cand_overrides, cand_key) =
            prepared_operands_for_session(runtime, overlay, prepared_cache)?;
        let soft_prompt = prepared_cache.soft_prompt();
        let dirty_ctx: Option<(String, usize)> = if soft_prompt.is_none() {
            first_dirty_layer_between(
                runtime,
                &cand_ops,
                cand_overrides.as_ref(),
                cand_key.as_ref(),
                &ref_state,
            )
            .filter(|&l| l > 0)
            .and_then(|l| {
                prefix_state_fingerprint(runtime.plan(), Some(&ref_state.key), None, l)
                    .map(|fp| (fp, l))
            })
        } else {
            None
        };

        let n_prompts = opts.prompts.len();
        let workers_used = opts.workers.max(1).min(n_prompts);

        let eval_one = |pi: usize| -> Result<OpenerTreePromptReport, LqlError> {
            eval_prompt_tree(
                runtime,
                tokenizer,
                prepared_cache,
                &ref_state,
                &cand_ops,
                cand_key.as_ref(),
                soft_prompt.as_deref(),
                dirty_ctx.as_ref().map(|(fp, l)| (fp.as_str(), *l)),
                bos_token,
                &opts.prompts[pi],
                depth,
                branch,
                opts.flag_prob,
                opts.flag_delta,
                &opts.bad_patterns,
                ref_sim_bf16,
                sim_bf16,
                session_sim_bf16,
            )
        };

        let items: Vec<OpenerTreePromptReport> = if workers_used == 1 {
            let mut out = Vec::with_capacity(n_prompts);
            for pi in 0..n_prompts {
                out.push(eval_one(pi)?);
            }
            out
        } else {
            let slots: Vec<Mutex<Option<Result<OpenerTreePromptReport, LqlError>>>> =
                (0..n_prompts).map(|_| Mutex::new(None)).collect();
            let next_idx = AtomicUsize::new(0);
            std::thread::scope(|scope| {
                for _ in 0..workers_used {
                    scope.spawn(|| loop {
                        let pi = next_idx.fetch_add(1, Ordering::Relaxed);
                        if pi >= n_prompts {
                            break;
                        }
                        let res = eval_one(pi);
                        *slots[pi].lock().unwrap() = Some(res);
                    });
                }
            });
            let mut out = Vec::with_capacity(n_prompts);
            for slot in slots {
                out.push(slot.into_inner().unwrap().expect("worker populated slot")?);
            }
            out
        };

        let mut ref_cached_count = 0usize;
        let mut prefill_resumed_count = 0usize;
        let mut top1_changed_count = 0usize;
        let mut tv_sum = 0.0f64;
        let mut total_emerging_flags = 0usize;
        let mut bad_pattern_prompts_ref = 0usize;
        let mut bad_pattern_prompts_cand = 0usize;
        let mut ref_bad_sum = 0.0f64;
        let mut cand_bad_sum = 0.0f64;
        let mut worst_emerging: Vec<OpenerFlagSummary> = Vec::new();

        for it in &items {
            if it.ref_cached {
                ref_cached_count += 1;
            }
            if it.prefill_resumed {
                prefill_resumed_count += 1;
            }
            if it.top1_changed {
                top1_changed_count += 1;
            }
            tv_sum += it.total_variation_dist as f64;
            total_emerging_flags += it.emerging_flags.len();
            if it.ref_bad_mass >= opts.flag_prob {
                bad_pattern_prompts_ref += 1;
            }
            if it.cand_bad_mass >= opts.flag_prob {
                bad_pattern_prompts_cand += 1;
            }
            ref_bad_sum += it.ref_bad_mass as f64;
            cand_bad_sum += it.cand_bad_mass as f64;
            for fl in &it.emerging_flags {
                worst_emerging.push(OpenerFlagSummary {
                    prompt_id: it.id.clone(),
                    text: fl.text.clone(),
                    ref_prob: fl.ref_prob,
                    cand_prob: fl.cand_prob,
                    delta_prob: fl.delta_prob,
                    matched_bad_pattern: fl.matched_bad_pattern.clone(),
                });
            }
        }
        worst_emerging.sort_by(|a, b| b.delta_prob.total_cmp(&a.delta_prob));
        worst_emerging.truncate(20);

        let denom = n_prompts.max(1) as f64;
        Ok(DiffOpenerTreeReport {
            ref_source: ref_state.ref_source,
            depth,
            branch,
            workers_used,
            sim_bf16,
            flag_prob: opts.flag_prob,
            flag_delta: opts.flag_delta,
            prompts_evaluated: n_prompts,
            ref_cached_count,
            prefill_resumed_count,
            top1_changed_count,
            mean_tv_dist: (tv_sum / denom) as f32,
            total_emerging_flags,
            bad_pattern_prompts_ref,
            bad_pattern_prompts_cand,
            mean_ref_bad_mass: (ref_bad_sum / denom) as f32,
            mean_cand_bad_mass: (cand_bad_sum / denom) as f32,
            worst_emerging,
            items,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_prompt_tree(
    runtime: &V3Runtime,
    tokenizer: &Tokenizer,
    prepared_cache: &PreparedCache,
    ref_state: &super::ref_overlay::DiffRefState,
    cand_ops: &PreparedOperands,
    cand_key: Option<&PreparedCacheKey>,
    soft_prompt: Option<&SoftPromptState>,
    dirty_ctx: Option<(&str, usize)>,
    bos_token: Option<u32>,
    spec: &GreedyPromptSpec,
    depth: usize,
    branch: usize,
    flag_prob: f32,
    flag_delta: f32,
    bad_patterns: &[String],
    ref_sim_bf16: bool,
    sim_bf16: bool,
    session_sim_bf16: bool,
) -> Result<OpenerTreePromptReport, LqlError> {
    let t0 = std::time::Instant::now();
    let prompt_ids = encode_raw_prompt(tokenizer, &spec.prompt, bos_token)?;
    if prompt_ids.is_empty() {
        return Err(LqlError::Execution(format!(
            "diff_opener_tree: prompt `{}` encoded to zero tokens",
            spec.id
        )));
    }

    let ckey = tree_cache_key(
        &ref_state.state_fp,
        &prompt_ids,
        depth,
        branch,
        ref_sim_bf16,
    );
    let fname = format!("opener_tree_{ckey}.json");
    let (ref_tree, ref_cached) = if let Some(hit) =
        prepared_cache.get_disk_json::<CachedOpenerTree>(&ref_state.state_fp, &fname)
    {
        (hit, true)
    } else {
        let (built, _) = build_opener_tree(
            runtime,
            &ref_state.ops,
            prepared_cache,
            Some(&ref_state.key),
            None,
            dirty_ctx,
            &prompt_ids,
            depth,
            branch,
            ref_sim_bf16,
            session_sim_bf16,
        )?;
        prepared_cache.put_disk_json(&ref_state.state_fp, &fname, &built);
        (built, false)
    };

    let (cand_tree, prefill_resumed) = build_opener_tree(
        runtime,
        cand_ops,
        prepared_cache,
        cand_key,
        soft_prompt,
        dirty_ctx,
        &prompt_ids,
        depth,
        branch,
        sim_bf16,
        session_sim_bf16,
    )?;

    let mut ref_map: BTreeMap<Vec<u32>, f32> = BTreeMap::new();
    for p in &ref_tree.paths {
        ref_map.insert(p.token_ids.clone(), p.prob);
    }
    let mut cand_map: BTreeMap<Vec<u32>, f32> = BTreeMap::new();
    for p in &cand_tree.paths {
        cand_map.insert(p.token_ids.clone(), p.prob);
    }

    let mut union_keys: Vec<Vec<u32>> = ref_map.keys().cloned().collect();
    for k in cand_map.keys() {
        if !ref_map.contains_key(k) {
            union_keys.push(k.clone());
        }
    }

    let mut all_paths: Vec<OpenerPathDelta> = Vec::with_capacity(union_keys.len());
    let mut tv_acc = 0.0f64;
    let mut ref_bad_mass = 0.0f32;
    let mut cand_bad_mass = 0.0f32;
    for ids in union_keys {
        let rp = ref_map.get(&ids).copied().unwrap_or(0.0);
        let cp = cand_map.get(&ids).copied().unwrap_or(0.0);
        let dp = cp - rp;
        tv_acc += (dp as f64).abs();
        let text = tokenizer.decode(&ids, false).unwrap_or_default();
        let matched = bad_patterns
            .iter()
            .find(|pat| !pat.is_empty() && text.contains(pat.as_str()))
            .cloned();
        if matched.is_some() {
            ref_bad_mass += rp;
            cand_bad_mass += cp;
        }
        all_paths.push(OpenerPathDelta {
            token_ids: ids,
            text,
            ref_prob: rp,
            cand_prob: cp,
            delta_prob: dp,
            matched_bad_pattern: matched,
        });
    }

    let top1_ref_path = all_paths
        .iter()
        .max_by(|a, b| a.ref_prob.total_cmp(&b.ref_prob))
        .map(|p| p.text.clone())
        .unwrap_or_default();
    let top1_cand_path = all_paths
        .iter()
        .max_by(|a, b| a.cand_prob.total_cmp(&b.cand_prob))
        .map(|p| p.text.clone())
        .unwrap_or_default();
    let top1_changed = top1_ref_path != top1_cand_path;

    let mut emerging_flags: Vec<OpenerPathDelta> = all_paths
        .iter()
        .filter(|p| {
            p.cand_prob >= flag_prob
                && (p.delta_prob >= flag_delta || p.matched_bad_pattern.is_some())
        })
        .cloned()
        .collect();
    emerging_flags.sort_by(|a, b| b.delta_prob.total_cmp(&a.delta_prob));

    all_paths.sort_by(|a, b| {
        b.cand_prob
            .total_cmp(&a.cand_prob)
            .then_with(|| b.ref_prob.total_cmp(&a.ref_prob))
    });
    all_paths.truncate((branch * branch).max(6));

    Ok(OpenerTreePromptReport {
        id: spec.id.clone(),
        prompt_tokens: prompt_ids.len(),
        ref_cached,
        prefill_resumed,
        top1_ref_path,
        top1_cand_path,
        top1_changed,
        total_variation_dist: (0.5 * tv_acc).min(1.0) as f32,
        ref_bad_mass,
        cand_bad_mass,
        delta_bad_mass: cand_bad_mass - ref_bad_mass,
        emerging_flags,
        top_paths: all_paths,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_opener_tree(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    prepared_cache: &PreparedCache,
    cache_key: Option<&PreparedCacheKey>,
    soft_prompt: Option<&SoftPromptState>,
    dirty_ctx: Option<(&str, usize)>,
    prompt_ids: &[u32],
    depth: usize,
    branch: usize,
    sim_bf16: bool,
    session_sim_bf16: bool,
) -> Result<(CachedOpenerTree, bool), LqlError> {
    let matches_session_bf16 = sim_bf16 == session_sim_bf16;
    with_sim_bf16_residual(sim_bf16, || {
        let (root_kv, root_logits, resumed) =
            if let Some((pfp, dl)) = dirty_ctx.filter(|_| soft_prompt.is_none()) {
                // For depth == 1 (no KV needed after root), also try disk/RAM prefix layer_L cache
                // strictly when `sim_bf16` matches the session's cache namespace.
                if depth == 1 && matches_session_bf16 {
                    if let Some((rl, ckpt)) = prepared_cache.get_prefix_layer_at_most(
                        runtime.plan(),
                        cache_key,
                        soft_prompt,
                        prompt_ids,
                        dl,
                    ) {
                        let mut dummy_kv = PrefixContinuation::new();
                        let out = prefill_prepared_observed_resumed(
                            runtime.plan(),
                            ops,
                            prompt_ids,
                            runtime.backend(),
                            &mut dummy_kv,
                            Some(ResumePoint {
                                next_layer: rl,
                                hidden: Plane::Rows(ckpt.rows.clone()),
                            }),
                            &mut |_| Ok(()),
                            None,
                        )
                        .map_err(|e| LqlError::exec("diff_opener_tree depth-1 resume failed", e))?;
                        let logits = out.logits.ok_or_else(|| {
                            LqlError::Execution("component carries no output head".into())
                        })?;
                        (dummy_kv, logits, true)
                    } else {
                        prefix_cache::prefill_with_dirty_layer_cache(
                            runtime,
                            ops,
                            prepared_cache,
                            pfp,
                            dl,
                            sim_bf16,
                            prompt_ids,
                        )?
                    }
                } else {
                    prefix_cache::prefill_with_dirty_layer_cache(
                        runtime,
                        ops,
                        prepared_cache,
                        pfp,
                        dl,
                        sim_bf16,
                        prompt_ids,
                    )?
                }
            } else if matches_session_bf16 {
                if let Some(wkey) = cache_key {
                    let pkey = prepared_cache.prefix_key(wkey.clone());
                    let (kv, l) = prefix_cache::prefill_for_generate_cached(
                        runtime,
                        ops,
                        prepared_cache.prefix(),
                        &pkey,
                        soft_prompt,
                        prompt_ids,
                    )?;
                    (kv, l, false)
                } else {
                    let (kv, l) = prefill_canonical(runtime, ops, soft_prompt, prompt_ids)?;
                    (kv, l, false)
                }
            } else {
                let (kv, l) = prefill_canonical(runtime, ops, soft_prompt, prompt_ids)?;
                (kv, l, false)
            };

        let mut paths = Vec::new();
        expand_tree_node(
            runtime,
            ops,
            &root_kv,
            &root_logits,
            &mut Vec::new(),
            1.0f64,
            depth,
            branch,
            &mut paths,
        )?;
        Ok((CachedOpenerTree { paths }, resumed))
    })
}

#[allow(clippy::too_many_arguments)]
fn expand_tree_node(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    kv: &PrefixContinuation,
    logits: &[f32],
    prefix: &mut Vec<u32>,
    prefix_prob: f64,
    remaining_depth: usize,
    branch: usize,
    out: &mut Vec<CachedOpenerPath>,
) -> Result<(), LqlError> {
    let top = top_k_probs(logits, branch);
    if remaining_depth <= 1 {
        for (tid, p) in top {
            let mut full = prefix.clone();
            full.push(tid);
            out.push(CachedOpenerPath {
                token_ids: full,
                prob: (prefix_prob * p) as f32,
            });
        }
        return Ok(());
    }
    for (tid, p) in top {
        let mut child_kv = kv.clone();
        let next_logits = {
            let mut sess = Vindex3Session::over_prepared(
                runtime.plan(),
                ops,
                runtime.backend(),
                &mut child_kv,
            )
            .map_err(|e| LqlError::exec("diff_opener_tree session failed", e))?;
            sess.step(tid)
                .map_err(|e| LqlError::exec("diff_opener_tree decode step failed", e))?
        };
        prefix.push(tid);
        expand_tree_node(
            runtime,
            ops,
            &child_kv,
            &next_logits,
            prefix,
            prefix_prob * p,
            remaining_depth - 1,
            branch,
            out,
        )?;
        prefix.pop();
    }
    Ok(())
}

fn prefill_canonical(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    soft_prompt: Option<&SoftPromptState>,
    prompt_ids: &[u32],
) -> Result<(PrefixContinuation, Vec<f32>), LqlError> {
    let mut kv = PrefixContinuation::new();
    if let Some(sp) = soft_prompt {
        prefill_prepared_embeds(runtime.plan(), ops, &sp.embeds, runtime.backend(), &mut kv)
            .map_err(|e| LqlError::exec("diff_opener_tree soft-prompt prefill failed", e))?;
    }
    let logits = prefill_prepared(runtime.plan(), ops, prompt_ids, runtime.backend(), &mut kv)
        .map_err(|e| LqlError::exec("diff_opener_tree prefill failed", e))?
        .logits
        .ok_or_else(|| LqlError::Execution("component carries no output head".into()))?;
    Ok((kv, logits))
}

fn top_k_probs(logits: &[f32], k: usize) -> Vec<(u32, f64)> {
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > max_l {
            max_l = v;
        }
    }
    if !max_l.is_finite() {
        return Vec::new();
    }
    let max64 = max_l as f64;
    let mut sum_exp = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            sum_exp += ((v as f64) - max64).exp();
        }
    }
    let inv_s = 1.0 / sum_exp.max(1e-30);
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if top.len() < k || v > top[top.len() - 1].1 {
            top.push((i as u32, v));
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            if top.len() > k {
                top.pop();
            }
        }
    }
    top.into_iter()
        .map(|(id, v)| (id, ((v as f64) - max64).exp() * inv_s))
        .collect()
}

fn tree_cache_key(
    state_fp: &str,
    prompt_ids: &[u32],
    depth: usize,
    branch: usize,
    sim_bf16: bool,
) -> String {
    let mut h = Sha256::new();
    h.update(state_fp.as_bytes());
    h.update(b"\0");
    h.update([u8::from(sim_bf16)]);
    h.update((depth as u64).to_le_bytes());
    h.update((branch as u64).to_le_bytes());
    h.update((prompt_ids.len() as u64).to_le_bytes());
    for &id in prompt_ids {
        h.update(id.to_le_bytes());
    }
    let digest = h.finalize();
    let mut out = String::with_capacity(24);
    for &b in digest.iter().take(12) {
        out.push_str(&format!("{b:02x}"));
    }
    out
}
