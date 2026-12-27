//! Forward-pass activation capture, resumed verification, and vocab-mean `lm_head` centering
//! helpers for [`super::fit_swiglu`].

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use larql_inference::vindex3::PlaneEvent;
use larql_kv::PrefixContinuation;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared_embeds, prefill_prepared_hidden_resumed, BatchTapOutput, BatchTapRequest,
    Plane, ResumePoint,
};
use larql_vindex::format::vindex3::opplan::{ComponentOpPlan, LayerPlan};
use larql_vindex::tokenizers::Tokenizer;
use rayon::prelude::*;

use super::dla_math::load_two_rows;
use super::fit_swiglu_opt::{round_f64_to_bf16, solve_small_linear};
use super::prefix_cache;
use super::solve_head_math::{norm_vjp, scale_layer_u};
use super::v3_continuation;
use crate::error::LqlError;

const MIN_BRANCH_PREFIX_TOKENS: usize = 16;

fn store_layer_rows(
    prepared_cache: &super::PreparedCache,
    fp: &str,
    prompt_ids: &[u32],
    layer: usize,
    rows: Vec<Vec<f32>>,
) {
    prepared_cache.put_state_layer(
        fp,
        prompt_ids.to_vec(),
        layer,
        super::BaseLayerCheckpoint {
            rows,
            emb_last: None,
            post_attn_last: Vec::new(),
            post_layer_last: Vec::new(),
        },
    );
}

pub(super) struct PosCapture {
    pub prompt_ids: Vec<u32>,
    pub ffn_in_last: Vec<f32>,
    pub down_out_last: Option<Vec<f32>>,
    pub final_pre_last: Option<Vec<f32>>,
    pub resume_rows: Option<Vec<Vec<f32>>>,
    pub before_logits: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn capture_prompt_for_swiglu(
    runtime: &super::V3Runtime,
    ops: &PreparedOperands,
    prepared_cache: &super::PreparedCache,
    state_fp: Option<&str>,
    soft_prompt_embeds: Option<&[Vec<f32>]>,
    prompt_ids: &[u32],
    layer: usize,
    last_layer: usize,
    need_jac: bool,
    target_ids: Option<&[u32]>,
) -> Result<(PosCapture, bool), LqlError> {
    let plan = runtime.plan();
    let cached_ckpt = if soft_prompt_embeds.is_none() {
        state_fp.and_then(|fp| prepared_cache.get_state_layer_at_most(fp, prompt_ids, layer))
    } else {
        None
    };
    let resumed = cached_ckpt.is_some();
    let want_cap = (layer > 0
        && soft_prompt_embeds.is_none()
        && (need_jac || state_fp.is_some())
        && cached_ckpt.as_ref().is_none_or(|(cl, _)| *cl < layer))
    .then_some(layer);

    let mut tap_req = BatchTapRequest::default();
    if need_jac && plan.layers[layer].post_ffn_norm.is_some() {
        tap_req.ffn_down_output.insert(layer);
    }
    if let Some(cl) = want_cap {
        tap_req.layer_inputs.insert(cl);
    }
    let mut tap_out = BatchTapOutput::default();
    let mut ffn_in_last: Option<Vec<f32>> = None;
    let mut final_pre_last: Option<Vec<f32>> = None;

    let mut kv = v3_continuation(runtime)?.build();
    if let Some(embeds) = soft_prompt_embeds {
        prefill_prepared_embeds(plan, ops, embeds, runtime.backend(), &mut *kv)
            .map_err(|e| LqlError::exec("fit_swiglu_neuron soft-prompt prefill failed", e))?;
    }
    let resume_pt = cached_ckpt.as_ref().map(|(cl, ck)| ResumePoint {
        next_layer: *cl,
        hidden: Plane::Rows(ck.rows.clone()),
    });
    let mut sink = |event: PlaneEvent| {
        if let PlaneEvent::Layer { index, trace } = event {
            if index == layer {
                ffn_in_last = trace.ffn_input.last().cloned();
            }
            if need_jac && index == last_layer {
                if let Plane::Rows(rows) = &trace.post_layer {
                    final_pre_last = rows.last().cloned();
                }
            }
        }
        Ok(())
    };
    let taps_opt = (!tap_req.layer_inputs.is_empty() || !tap_req.ffn_down_output.is_empty())
        .then_some((&tap_req, &mut tap_out));
    prefill_prepared_hidden_resumed(
        plan,
        ops,
        prompt_ids,
        runtime.backend(),
        &mut *kv,
        resume_pt,
        &mut sink,
        taps_opt,
    )
    .map_err(|e| LqlError::exec("fit_swiglu_neuron prompt forward failed", e))?;

    let cap_rows = want_cap.and_then(|cl| tap_out.layer_inputs.remove(&cl));
    if let (Some(fp), Some(cl), Some(rows)) = (state_fp, want_cap, &cap_rows) {
        store_layer_rows(prepared_cache, fp, prompt_ids, cl, rows.clone());
    }
    let resume_rows = if let Some(r) = cap_rows {
        Some(r)
    } else {
        cached_ckpt
            .filter(|(cl, _)| *cl == layer)
            .map(|(_, ck)| ck.rows.clone())
    };
    let ffn_in = ffn_in_last.ok_or_else(|| {
        LqlError::Execution(format!("fit_swiglu_neuron: missing ffn_input at L{layer}"))
    })?;
    let down_out_last = tap_out
        .ffn_down_output
        .remove(&layer)
        .and_then(|mut v| v.pop());
    let before_logits = match (target_ids, final_pre_last.as_deref()) {
        (Some(tids), Some(pre_fin)) => {
            let normed = ops.apply_final_norm(runtime.backend(), pre_fin);
            ops.head_over_normed_for_tokens(runtime.backend(), &normed, tids)
                .map_err(|e| LqlError::exec("fit_swiglu_neuron baseline logits failed", e))?
                .ok_or_else(|| LqlError::Execution("no output head".into()))?
        }
        _ => Vec::new(),
    };
    Ok((
        PosCapture {
            prompt_ids: prompt_ids.to_vec(),
            ffn_in_last: ffn_in,
            down_out_last,
            final_pre_last,
            resume_rows,
            before_logits,
        },
        resumed,
    ))
}

pub(super) fn capture_trace_ffn_inputs(
    runtime: &super::V3Runtime,
    ops: &PreparedOperands,
    prepared_cache: &super::PreparedCache,
    state_fp: Option<&str>,
    soft_prompt_embeds: Option<&[Vec<f32>]>,
    prompt_ids: &[u32],
    layer: usize,
) -> Result<(Vec<Vec<f32>>, bool), LqlError> {
    let plan = runtime.plan();
    let cached_ckpt = if soft_prompt_embeds.is_none() {
        state_fp.and_then(|fp| prepared_cache.get_state_layer_at_most(fp, prompt_ids, layer))
    } else {
        None
    };
    let resumed = cached_ckpt.is_some();
    let want_cap = (layer > 0
        && soft_prompt_embeds.is_none()
        && state_fp.is_some()
        && cached_ckpt.as_ref().is_none_or(|(cl, _)| *cl < layer))
    .then_some(layer);

    let mut tap_req = BatchTapRequest::default();
    if let Some(cl) = want_cap {
        tap_req.layer_inputs.insert(cl);
    }
    let mut tap_out = BatchTapOutput::default();
    let mut ffn_rows: Option<Vec<Vec<f32>>> = None;

    let mut kv = v3_continuation(runtime)?.build();
    if let Some(embeds) = soft_prompt_embeds {
        prefill_prepared_embeds(plan, ops, embeds, runtime.backend(), &mut *kv)
            .map_err(|e| LqlError::exec("fit_swiglu_neuron trace soft-prompt prefill failed", e))?;
    }
    let resume_pt = cached_ckpt.as_ref().map(|(cl, ck)| ResumePoint {
        next_layer: *cl,
        hidden: Plane::Rows(ck.rows.clone()),
    });
    let mut sink = |event: PlaneEvent| {
        if let PlaneEvent::Layer { index, trace } = event {
            if index == layer {
                ffn_rows = Some(trace.ffn_input.clone());
            }
        }
        Ok(())
    };
    let taps_opt = want_cap.map(|_| (&tap_req, &mut tap_out));
    prefill_prepared_hidden_resumed(
        plan,
        ops,
        prompt_ids,
        runtime.backend(),
        &mut *kv,
        resume_pt,
        &mut sink,
        taps_opt,
    )
    .map_err(|e| LqlError::exec("fit_swiglu_neuron neg trace forward failed", e))?;

    if let (Some(fp), Some(cl)) = (state_fp, want_cap) {
        if let Some(rows) = tap_out.layer_inputs.remove(&cl) {
            store_layer_rows(prepared_cache, fp, prompt_ids, cl, rows);
        }
    }
    let rows = ffn_rows.ok_or_else(|| {
        LqlError::Execution(format!(
            "fit_swiglu_neuron: missing trace ffn_input at L{layer}"
        ))
    })?;
    Ok((rows, resumed))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_target_logits_resumed(
    runtime: &super::V3Runtime,
    ops: &PreparedOperands,
    soft_prompt_embeds: Option<&[Vec<f32>]>,
    prompt_ids: &[u32],
    layer: usize,
    last_layer: usize,
    resume_rows: Option<&[Vec<f32>]>,
    target_ids: &[u32],
) -> Result<Vec<f32>, LqlError> {
    let plan = runtime.plan();
    let mut kv = v3_continuation(runtime)?.build();
    if let Some(embeds) = soft_prompt_embeds {
        prefill_prepared_embeds(plan, ops, embeds, runtime.backend(), &mut *kv)
            .map_err(|e| LqlError::exec("fit_swiglu_neuron verify soft-prompt failed", e))?;
    }
    let mut final_pre: Option<Vec<f32>> = None;
    let mut sink = |event: PlaneEvent| {
        if let PlaneEvent::Layer { index, trace } = event {
            if index == last_layer {
                if let Plane::Rows(rows) = &trace.post_layer {
                    final_pre = rows.last().cloned();
                }
            }
        }
        Ok(())
    };
    let resume_pt = resume_rows.filter(|_| layer > 0).map(|rows| ResumePoint {
        next_layer: layer,
        hidden: Plane::Rows(rows.to_vec()),
    });
    prefill_prepared_hidden_resumed(
        plan,
        ops,
        prompt_ids,
        runtime.backend(),
        &mut *kv,
        resume_pt,
        &mut sink,
        None,
    )
    .map_err(|e| LqlError::exec("fit_swiglu_neuron verify forward failed", e))?;
    let pre = final_pre.ok_or_else(|| {
        LqlError::Execution("fit_swiglu_neuron: missing post_layer during verify".into())
    })?;
    let normed = ops.apply_final_norm(runtime.backend(), &pre);
    ops.head_over_normed_for_tokens(runtime.backend(), &normed, target_ids)
        .map_err(|e| LqlError::exec("fit_swiglu_neuron verify logits failed", e))?
        .ok_or_else(|| LqlError::Execution("no output head".into()))
}

pub(super) fn compute_lm_head_mean_row(
    source: &OperandSource<'_>,
    proj: &larql_vindex::format::vindex3::opplan::OperandRef,
    vocab: usize,
    hidden: usize,
) -> Result<Vec<f32>, LqlError> {
    let w = source
        .load(proj)
        .map_err(|e| LqlError::exec("fit_swiglu_neuron load lm_head for centering failed", e))?;
    if w.len() < vocab * hidden {
        return Err(LqlError::Execution(format!(
            "fit_swiglu_neuron: lm_head len {} < {}*{}",
            w.len(),
            vocab,
            hidden
        )));
    }
    let inv_v = 1.0 / vocab.max(1) as f64;
    let mean: Vec<f32> = (0..hidden)
        .into_par_iter()
        .map(|col| {
            let mut s = 0.0f64;
            for r in 0..vocab {
                s += w[r * hidden + col] as f64;
            }
            (s * inv_v) as f32
        })
        .collect();
    Ok(mean)
}

/// Decode a single token and its surrounding `[pos-6..=pos+2]` context window for leak diagnostics.
pub(super) fn decode_token_window(
    tokenizer: &Tokenizer,
    ids: &[u32],
    pos: usize,
) -> (String, String) {
    if ids.is_empty() || pos >= ids.len() {
        return (String::new(), String::new());
    }
    let tok = tokenizer
        .decode(&[ids[pos]], false)
        .unwrap_or_else(|_| format!("<id:{}>", ids[pos]));
    let lo = pos.saturating_sub(6);
    let hi = (pos + 3).min(ids.len());
    let ctx = tokenizer
        .decode(&ids[lo..hi], false)
        .unwrap_or_else(|_| format!("[{lo}..{hi}]"));
    (tok, ctx)
}

/// Solve minimum-norm ballast-zeroed `w2` column for one neuron through the exact
/// `post_ffn_norm → final_norm → lm_head` Jacobian, optionally capping norm and snapping to `bf16`.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_ballast_w2_column(
    neuron_id: &str,
    plan: &ComponentOpPlan,
    lp: &LayerPlan,
    orig_ops: &PreparedOperands,
    orig_source: &OperandSource<'_>,
    resolved_targets: &[(u32, String, f32)],
    pos_caps: &[PosCapture],
    jac_n: usize,
    mean_head_row: Option<&[f32]>,
    vocab_size: usize,
    hidden: usize,
    logit_mult: f32,
    bmask: &[bool],
    act_pos_mean: f64,
    ridge: f64,
    max_w2_norm: Option<f64>,
    round_weights_bf16: bool,
) -> Result<(Vec<f64>, f64), LqlError> {
    let output_op = plan.output.as_ref().ok_or_else(|| {
        LqlError::Execution("fit_swiglu_neurons: component carries no output head".into())
    })?;
    let k_toks = resolved_targets.len();
    let mut u_rows = Vec::with_capacity(k_toks);
    for &(tid, _, _) in resolved_targets {
        let mut row = orig_ops
            .select_output_head(&[tid])
            .and_then(|h| h.row_f32(0))
            .or_else(|_| {
                load_two_rows(
                    orig_source,
                    &output_op.projection,
                    tid as usize,
                    tid as usize,
                    vocab_size,
                    hidden,
                )
                .map(|(r, _)| r)
            })
            .map_err(|e| LqlError::exec("fit_swiglu_neurons load lm_head row failed", e))?;
        if let Some(mean_r) = mean_head_row {
            for (dst, &m) in row.iter_mut().zip(mean_r) {
                *dst -= m;
            }
        }
        if logit_mult != 1.0 {
            for dst in &mut row {
                *dst *= logit_mult;
            }
        }
        u_rows.push(row);
    }

    let mut g_rows = vec![vec![0.0f64; hidden]; k_toks];
    let inv_jac = 1.0 / jac_n.max(1) as f64;
    for cap in pos_caps.iter().take(jac_n) {
        let pre_final = cap
            .final_pre_last
            .as_ref()
            .expect("captured final_pre_last");
        let down_out = cap.down_out_last.as_ref();
        for (ki, u_tok) in u_rows.iter().enumerate() {
            let u_eff = match &plan.final_norm {
                Some(norm) => norm_vjp(orig_source, norm, pre_final, u_tok)
                    .map_err(|e| LqlError::exec("fit_swiglu_neurons final_norm VJP", e))?,
                None => u_tok.clone(),
            };
            let mut u_l = scale_layer_u(&u_eff, lp, orig_source);
            if let (Some(post_norm), Some(dout)) = (&lp.post_ffn_norm, down_out) {
                u_l = norm_vjp(orig_source, post_norm, dout, &u_l)
                    .map_err(|e| LqlError::exec("fit_swiglu_neurons post_ffn_norm VJP", e))?;
            }
            for r in 0..hidden {
                if bmask[r] {
                    g_rows[ki][r] += (u_l[r] as f64) * inv_jac;
                }
            }
        }
    }

    let mut ggt = vec![vec![0.0f64; k_toks]; k_toks];
    for i in 0..k_toks {
        for j in i..k_toks {
            let mut s: f64 = g_rows[i].iter().zip(&g_rows[j]).map(|(a, b)| a * b).sum();
            if i == j {
                s += ridge.max(1e-12);
            }
            ggt[i][j] = s;
            ggt[j][i] = s;
        }
    }
    let act_denom = act_pos_mean.abs().max(1e-4);
    let sign = if act_pos_mean < 0.0 { -1.0 } else { 1.0 };
    let rhs: Vec<f64> = resolved_targets
        .iter()
        .map(|&(_, _, d)| sign * (d as f64) / act_denom)
        .collect();
    let coeff = solve_small_linear(ggt, rhs)
        .map_err(|e| LqlError::Execution(format!("fit_swiglu_neurons `{neuron_id}`: {e}")))?;

    let mut w2_col = vec![0.0f64; hidden];
    for (ki, &c) in coeff.iter().enumerate() {
        for r in 0..hidden {
            if bmask[r] {
                w2_col[r] += c * g_rows[ki][r];
            }
        }
    }
    let mut w2_norm = w2_col.iter().map(|x| x * x).sum::<f64>().sqrt();
    if let Some(cap_norm) = max_w2_norm {
        if cap_norm > 0.0 && w2_norm > cap_norm {
            let sc = cap_norm / w2_norm;
            for v in &mut w2_col {
                *v *= sc;
            }
        }
    }
    if round_weights_bf16 {
        for v in &mut w2_col {
            *v = round_f64_to_bf16(*v);
        }
    }
    w2_norm = w2_col.iter().map(|x| x * x).sum::<f64>().sqrt();
    Ok((w2_col, w2_norm))
}

/// One prompt job in a batched SwiGLU activation capture (spanning `pos_prompts` & `neg_prompts`).
pub(super) struct BatchPromptJob {
    pub prompt_ids: Vec<u32>,
    pub need_jac: bool,
    pub target_ids: Vec<u32>,
}

pub(super) struct BatchCaptureStats {
    pub captures: Vec<PosCapture>,
    pub resumed_passes: usize,
    pub prefix_branched_prompts: usize,
}

fn run_scoped_jobs(
    indices: &[usize],
    workers: usize,
    f: impl Fn(usize) -> Result<(), LqlError> + Sync,
) -> Result<(), LqlError> {
    let w = workers.max(1).min(indices.len());
    if w <= 1 {
        for &ji in indices {
            f(ji)?;
        }
        return Ok(());
    }
    let next = AtomicUsize::new(0);
    let first_err: Mutex<Option<LqlError>> = Mutex::new(None);
    std::thread::scope(|scope| {
        for _ in 0..w {
            scope.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= indices.len() || first_err.lock().unwrap().is_some() {
                    break;
                }
                if let Err(e) = f(indices[k]) {
                    let mut g = first_err.lock().unwrap();
                    if g.is_none() {
                        *g = Some(e);
                    }
                    break;
                }
            });
        }
    });
    match first_err.into_inner().unwrap() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn lcp_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Capture `ffn_input[layer]` (plus optional Jacobian taps) for a batch of prompts using:
/// 1. `layer_L` cache resume for cached prompts,
/// 2. **Shared-prefix KV branching** for clusters sharing `>= 16` leading tokens (e.g. 5-shot
///    GSM8K prompts sharing a 430-token few-shot header — prefilled ONCE, cloned per prompt!),
/// 3. Parallel execution across `workers` threads via `std::thread::scope`.
#[allow(clippy::too_many_arguments)]
pub(super) fn capture_prompts_batch_for_swiglu(
    runtime: &super::V3Runtime,
    ops: &PreparedOperands,
    prepared_cache: &super::PreparedCache,
    state_fp: Option<&str>,
    soft_prompt_embeds: Option<&[Vec<f32>]>,
    jobs: &[BatchPromptJob],
    layer: usize,
    last_layer: usize,
    workers: usize,
) -> Result<BatchCaptureStats, LqlError> {
    let n = jobs.len();
    if n == 0 {
        return Ok(BatchCaptureStats {
            captures: Vec::new(),
            resumed_passes: 0,
            prefix_branched_prompts: 0,
        });
    }
    let slots: Vec<Mutex<Option<PosCapture>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let mut cached_or_singleton: Vec<usize> = Vec::new();
    let mut uncached: Vec<usize> = Vec::new();
    let can_branch = prefix_cache::plan_supports_prefix_cache(runtime);

    for (i, job) in jobs.iter().enumerate() {
        let has_hit = soft_prompt_embeds.is_none()
            && state_fp
                .and_then(|fp| prepared_cache.get_state_layer_at_most(fp, &job.prompt_ids, layer))
                .is_some();
        if has_hit || !can_branch {
            cached_or_singleton.push(i);
        } else {
            uncached.push(i);
        }
    }

    // Group uncached prompts lexicographically into clusters sharing `>= MIN_BRANCH_PREFIX_TOKENS`.
    let mut branch_clusters: Vec<(usize, Vec<usize>)> = Vec::new();
    if uncached.len() >= 2 {
        uncached.sort_by(|&a, &b| jobs[a].prompt_ids.cmp(&jobs[b].prompt_ids));
        let mut cur: Vec<usize> = vec![uncached[0]];
        for &idx in &uncached[1..] {
            let prev = *cur.last().unwrap();
            if lcp_len(&jobs[prev].prompt_ids, &jobs[idx].prompt_ids) >= MIN_BRANCH_PREFIX_TOKENS {
                cur.push(idx);
            } else {
                flush_prefix_cluster(cur, jobs, &mut branch_clusters, &mut cached_or_singleton);
                cur = vec![idx];
            }
        }
        flush_prefix_cluster(cur, jobs, &mut branch_clusters, &mut cached_or_singleton);
    } else {
        cached_or_singleton.extend(uncached);
    }

    let resumed_passes = AtomicUsize::new(0);
    let prefix_branched_prompts = AtomicUsize::new(0);
    let plan = runtime.plan();

    // 1. Run each shared-prefix cluster: prefill common prefix ONCE into `PrefixContinuation` (skipping
    // `lm_head` and tapping `layer_inputs[layer]` so branched prompts persist to `--ref-cache`!).
    for (plen, members) in branch_clusters {
        let prefix_ids = &jobs[members[0]].prompt_ids[..plen];
        let mut shared_kv = PrefixContinuation::new();
        if let Some(embeds) = soft_prompt_embeds {
            prefill_prepared_embeds(plan, ops, embeds, runtime.backend(), &mut shared_kv)
                .map_err(|e| LqlError::exec("fit_swiglu prefix-branch soft-prompt failed", e))?;
        }
        let want_layer_cap = layer > 0
            && soft_prompt_embeds.is_none()
            && (state_fp.is_some() || members.iter().any(|&ji| jobs[ji].need_jac));
        let mut p_req = BatchTapRequest::default();
        if want_layer_cap {
            p_req.layer_inputs.insert(layer);
        }
        let mut p_out = BatchTapOutput::default();
        let p_taps = want_layer_cap.then_some((&p_req, &mut p_out));
        prefill_prepared_hidden_resumed(
            plan,
            ops,
            prefix_ids,
            runtime.backend(),
            &mut shared_kv,
            None,
            &mut |_| Ok(()),
            p_taps,
        )
        .map_err(|e| LqlError::exec("fit_swiglu shared prefix prefill failed", e))?;
        let prefix_rows = want_layer_cap
            .then(|| p_out.layer_inputs.remove(&layer))
            .flatten();

        // Long suffixes (>= 32t) already saturate all cores inside `CpuExecutor::project_many`;
        // running multiple outer OS threads on top causes pool contention and L2/L3 thrashing.
        let max_suffix = members
            .iter()
            .map(|&ji| jobs[ji].prompt_ids.len().saturating_sub(plen))
            .max()
            .unwrap_or(0);
        let w = if max_suffix >= 32 { 1 } else { workers };
        run_scoped_jobs(&members, w, |ji| {
            let job = &jobs[ji];
            let cap = capture_suffix_from_kv(
                runtime,
                ops,
                prepared_cache,
                state_fp,
                &shared_kv,
                prefix_rows.as_deref(),
                &job.prompt_ids,
                &job.prompt_ids[plen..],
                layer,
                last_layer,
                job.need_jac,
                job.need_jac.then_some(job.target_ids.as_slice()),
            )?;
            *slots[ji].lock().unwrap() = Some(cap);
            prefix_branched_prompts.fetch_add(1, Ordering::Relaxed);
            Ok(())
        })?;
    }

    // 2. Run cached & singleton prompts in parallel across `workers` threads.
    if !cached_or_singleton.is_empty() {
        run_scoped_jobs(&cached_or_singleton, workers, |ji| {
            let job = &jobs[ji];
            let (cap, resumed) = capture_prompt_for_swiglu(
                runtime,
                ops,
                prepared_cache,
                state_fp,
                soft_prompt_embeds,
                &job.prompt_ids,
                layer,
                last_layer,
                job.need_jac,
                job.need_jac.then_some(job.target_ids.as_slice()),
            )?;
            if resumed {
                resumed_passes.fetch_add(1, Ordering::Relaxed);
            }
            *slots[ji].lock().unwrap() = Some(cap);
            Ok(())
        })?;
    }

    let captures = slots
        .into_iter()
        .map(|s| s.into_inner().unwrap().expect("captured prompt slot"))
        .collect();
    Ok(BatchCaptureStats {
        captures,
        resumed_passes: resumed_passes.into_inner(),
        prefix_branched_prompts: prefix_branched_prompts.into_inner(),
    })
}

fn flush_prefix_cluster(
    cur: Vec<usize>,
    jobs: &[BatchPromptJob],
    clusters: &mut Vec<(usize, Vec<usize>)>,
    singletons: &mut Vec<usize>,
) {
    if cur.len() < 2 {
        singletons.extend(cur);
        return;
    }
    let first = &jobs[cur[0]].prompt_ids;
    let mut min_lcp = first.len().saturating_sub(1);
    for &idx in &cur[1..] {
        let ids = &jobs[idx].prompt_ids;
        let l = lcp_len(first, ids).min(ids.len().saturating_sub(1));
        min_lcp = min_lcp.min(l);
    }
    if min_lcp >= MIN_BRANCH_PREFIX_TOKENS {
        clusters.push((min_lcp, cur));
    } else {
        singletons.extend(cur);
    }
}

#[allow(clippy::too_many_arguments)]
fn capture_suffix_from_kv(
    runtime: &super::V3Runtime,
    ops: &PreparedOperands,
    prepared_cache: &super::PreparedCache,
    state_fp: Option<&str>,
    shared_kv: &PrefixContinuation,
    prefix_rows: Option<&[Vec<f32>]>,
    full_ids: &[u32],
    suffix_ids: &[u32],
    layer: usize,
    last_layer: usize,
    need_jac: bool,
    target_ids: Option<&[u32]>,
) -> Result<PosCapture, LqlError> {
    let plan = runtime.plan();
    let mut kv = shared_kv.clone();
    let mut tap_req = BatchTapRequest::default();
    if need_jac && plan.layers[layer].post_ffn_norm.is_some() {
        tap_req.ffn_down_output.insert(layer);
    }
    if prefix_rows.is_some() {
        tap_req.layer_inputs.insert(layer);
    }
    let mut tap_out = BatchTapOutput::default();
    let mut ffn_in_last: Option<Vec<f32>> = None;
    let mut final_pre_last: Option<Vec<f32>> = None;
    let mut sink = |event: PlaneEvent| {
        if let PlaneEvent::Layer { index, trace } = event {
            if index == layer {
                ffn_in_last = trace.ffn_input.last().cloned();
            }
            if need_jac && index == last_layer {
                if let Plane::Rows(rows) = &trace.post_layer {
                    final_pre_last = rows.last().cloned();
                }
            }
        }
        Ok(())
    };
    let taps_opt = (!tap_req.ffn_down_output.is_empty() || !tap_req.layer_inputs.is_empty())
        .then_some((&tap_req, &mut tap_out));
    prefill_prepared_hidden_resumed(
        plan,
        ops,
        suffix_ids,
        runtime.backend(),
        &mut kv,
        None,
        &mut sink,
        taps_opt,
    )
    .map_err(|e| LqlError::exec("fit_swiglu suffix capture failed", e))?;

    let ffn_in = ffn_in_last.ok_or_else(|| {
        LqlError::Execution(format!(
            "fit_swiglu_neurons: missing suffix ffn_input at L{layer}"
        ))
    })?;
    let down_out_last = tap_out
        .ffn_down_output
        .remove(&layer)
        .and_then(|mut v| v.pop());
    let resume_rows = match (prefix_rows, tap_out.layer_inputs.remove(&layer)) {
        (Some(pr), Some(sr)) if pr.len() + sr.len() == full_ids.len() => {
            let mut full = Vec::with_capacity(full_ids.len());
            full.extend_from_slice(pr);
            full.extend(sr);
            if let Some(fp) = state_fp {
                store_layer_rows(prepared_cache, fp, full_ids, layer, full.clone());
            }
            need_jac.then_some(full)
        }
        _ => None,
    };
    let before_logits = match (target_ids, final_pre_last.as_deref()) {
        (Some(tids), Some(pre_fin)) => {
            let normed = ops.apply_final_norm(runtime.backend(), pre_fin);
            ops.head_over_normed_for_tokens(runtime.backend(), &normed, tids)
                .map_err(|e| LqlError::exec("fit_swiglu_neurons suffix baseline logits failed", e))?
                .ok_or_else(|| LqlError::Execution("no output head".into()))?
        }
        _ => Vec::new(),
    };
    Ok(PosCapture {
        prompt_ids: full_ids.to_vec(),
        ffn_in_last: ffn_in,
        down_out_last,
        final_pre_last,
        resume_rows,
        before_logits,
    })
}
