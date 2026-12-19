//! Downstream layer amplification & `bf16` chaos profiler (`layer_chaos_profile`).
//!
//! Tracks `||Δh_l|| / ||h_l||`, per-layer amplification ratio (`rel_delta[l] / rel_delta[l-1]`),
//! and optional logit-lens `KL(P_ref || P_cand)` across layers `l = start_layer..=end_layer`
//! (reusing `first_dirty_layer` checkpoints). Immediately reveals how much downstream recurrent
//! (`ShortConv` / DeltaNet / Mamba2) or attention layers amplify an edit before burning GPU hours.

use std::collections::BTreeSet;

use larql_inference::vindex3::PlaneEvent;
use larql_vindex::format::vindex3::opplan::exec::controls::with_sim_bf16_residual;
use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared_embeds, prefill_prepared_hidden_resumed, BatchTapOutput, BatchTapRequest,
    Plane, ResumePoint,
};
use rayon::prelude::*;
use serde::Serialize;

use super::ref_overlay::{edited_layers_between, first_dirty_layer_between, resolve_diff_ref};
use super::{encode_raw_prompt, prepared_operands_for_session, v3_continuation, V3Runtime};
use crate::error::LqlError;
use crate::executor::Session;

const DEFAULT_MAX_LOGIT_POSITIONS: usize = 32;
const LOGIT_CHUNK_SIZE: usize = 32;

type LayerLogitSummary = (f64, f64, f64, f32, usize);
type LayerRows = Vec<Vec<f32>>;
type LayerRangeCapture = (Vec<LayerRows>, Option<LayerRows>);

/// Options controlling [`Session::layer_chaos_profile`].
#[derive(Debug, Clone)]
pub struct LayerChaosOptions {
    pub prompt: String,
    /// First layer to profile (defaults to `first_dirty_layer` if available, else `0`).
    pub start_layer: Option<usize>,
    /// Last layer to profile (inclusive; defaults to final layer).
    pub end_layer: Option<usize>,
    /// Optional token span start (negative indices count from end; default `0`).
    pub start_pos: Option<isize>,
    /// Optional token span end (exclusive; default `seq_len`).
    pub end_pos: Option<isize>,
    /// Whether to compute logit-lens KL (`final_norm + lm_head`) at every profiled layer.
    pub include_logit_kl: bool,
    /// Cap on positions projected through `lm_head` per layer (takes trailing positions of span).
    pub max_logit_positions: usize,
    /// Emulate GPU `bf16` residual rounding between layers on Candidate (`None` = session default).
    pub sim_bf16: Option<bool>,
    /// Also apply `bf16` rounding on Reference (default `false` so `sim_bf16` exposes 1-ULP floor).
    pub sim_bf16_ref: bool,
}

impl Default for LayerChaosOptions {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            start_layer: None,
            end_layer: None,
            start_pos: None,
            end_pos: None,
            include_logit_kl: true,
            max_logit_positions: DEFAULT_MAX_LOGIT_POSITIONS,
            sim_bf16: None,
            sim_bf16_ref: false,
        }
    }
}

/// Per-layer hidden-state divergence & logit-lens KL amplification row.
#[derive(Debug, Clone, Serialize)]
pub struct LayerChaosEntry {
    pub layer: usize,
    pub layer_type: &'static str,
    pub is_recurrent: bool,
    pub is_edited: bool,
    pub rel_hidden_delta_mean: f64,
    pub rel_hidden_delta_max: f64,
    pub rel_hidden_delta_last: f64,
    pub abs_hidden_delta_mean: f64,
    pub abs_hidden_delta_last: f64,
    pub max_abs_elem_delta: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub amplification_ratio: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logit_kl_mean: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logit_kl_max: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logit_kl_last: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logit_top1_agree: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logit_top1_flips: Option<usize>,
}

/// Structured output of [`Session::layer_chaos_profile`].
#[derive(Debug, Clone, Serialize)]
pub struct LayerChaosReport {
    pub prompt_tokens: usize,
    pub start_pos: usize,
    pub end_pos: usize,
    pub start_layer: usize,
    pub end_layer: usize,
    pub sim_bf16: bool,
    pub sim_bf16_ref: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_dirty_layer: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resume_layer: Option<usize>,
    pub edited_layers: Vec<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_nonzero_delta_layer: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_amplification_layer: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_amplification_ratio: Option<f64>,
    pub downstream_recurrent_layers_crossed: usize,
    pub final_rel_hidden_delta_mean: f64,
    pub final_rel_hidden_delta_last: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_logit_kl_mean: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_logit_kl_last: Option<f64>,
    pub layers: Vec<LayerChaosEntry>,
    pub elapsed_ms: f64,
}

impl Session {
    /// Profile per-layer `||Δh_l|| / ||h_l||`, downstream amplification ratio across recurrent /
    /// attention layers, and logit-lens KL growth from `start_layer` to `end_layer` at `0 MB GPU`.
    pub fn layer_chaos_profile(
        &self,
        opts: &LayerChaosOptions,
    ) -> Result<LayerChaosReport, LqlError> {
        let (runtime, tokenizer, overlay, bos_token, prepared_cache) =
            self.v3_text_program("LAYER CHAOS PROFILE")?;
        let plan = runtime.plan();
        if !plan.residual_topology.is_single_stream() {
            return Err(LqlError::Execution(
                "layer_chaos_profile requires a single-stream residual topology".into(),
            ));
        }
        let num_layers = plan.layers.len();
        if num_layers == 0 {
            return Err(LqlError::Execution(
                "layer_chaos_profile: model has zero layers".into(),
            ));
        }

        let prompt_ids = encode_raw_prompt(tokenizer, &opts.prompt, bos_token)?;
        let seq_len = prompt_ids.len();
        if seq_len == 0 {
            return Err(LqlError::Execution(
                "layer_chaos_profile: prompt encoded to zero tokens".into(),
            ));
        }
        let s_pos = resolve_pos(opts.start_pos.unwrap_or(0), seq_len, false)?;
        let e_pos = resolve_pos(opts.end_pos.unwrap_or(seq_len as isize), seq_len, true)?;
        if e_pos <= s_pos {
            return Err(LqlError::Execution(format!(
                "layer_chaos_profile: empty span [{s_pos}..{e_pos}) for prompt length {seq_len}"
            )));
        }

        let start = std::time::Instant::now();
        let ref_state = resolve_diff_ref(runtime, prepared_cache)?;
        let (cand_ops, cand_overrides, cand_key) =
            prepared_operands_for_session(runtime, overlay, prepared_cache)?;
        let soft_prompt = prepared_cache.soft_prompt();

        let dirty_layer = if soft_prompt.is_some() {
            None
        } else {
            first_dirty_layer_between(
                runtime,
                &cand_ops,
                cand_overrides.as_ref(),
                cand_key.as_ref(),
                &ref_state,
            )
        };
        let edited_set: BTreeSet<usize> = if soft_prompt.is_some() {
            BTreeSet::new()
        } else {
            edited_layers_between(plan, cand_key.as_ref(), &ref_state)
        };

        let sim_bf16 = opts.sim_bf16.unwrap_or(self.sim_bf16);
        let sim_bf16_ref = opts.sim_bf16_ref;
        let bf16_asymmetric = sim_bf16 != sim_bf16_ref;

        let start_l = opts
            .start_layer
            .unwrap_or_else(|| {
                if bf16_asymmetric {
                    0
                } else {
                    dirty_layer.unwrap_or(0)
                }
            })
            .min(num_layers - 1);
        let end_l = opts.end_layer.unwrap_or(num_layers - 1).min(num_layers - 1);
        if end_l < start_l {
            return Err(LqlError::Execution(format!(
                "layer_chaos_profile: end_layer ({end_l}) < start_layer ({start_l})"
            )));
        }

        // Reuse highest cached Ref checkpoint `<= min(start_l, dirty_layer)` when valid (skip when
        // session or per-call `sim_bf16` is active so layers `0..end_l` accumulate exact drift and
        // never mix f32 tensors into a `sim_bf16` session's `state_layer_cache`).
        let max_res = if self.sim_bf16 || sim_bf16 || sim_bf16_ref {
            0
        } else {
            match dirty_layer {
                Some(dl) => dl.min(start_l),
                None => 0,
            }
        };
        let cached_ckpt = if max_res > 0 {
            prepared_cache.get_prefix_layer_at_most(
                plan,
                Some(&ref_state.key),
                None,
                &prompt_ids,
                max_res,
            )
        } else {
            None
        };
        let want_cap = (max_res > 0 && cached_ckpt.as_ref().is_none_or(|(cl, _)| *cl < max_res))
            .then_some(max_res);
        let cap_pfp = want_cap
            .and_then(|l| {
                super::disk_cache::prefix_state_fingerprint(plan, Some(&ref_state.key), None, l)
            })
            .unwrap_or_else(|| ref_state.state_fp.clone());

        let (ref_layers, cap_rows) = with_sim_bf16_residual(sim_bf16_ref, || {
            capture_layer_range(
                runtime,
                &ref_state.ops,
                &prompt_ids,
                None,
                cached_ckpt
                    .as_ref()
                    .map(|(cl, ck)| (*cl, ck.rows.as_slice())),
                want_cap,
                want_cap.map(|_| (prepared_cache, cap_pfp.as_str())),
                start_l,
                end_l,
            )
        })?;

        let cand_resume = match (max_res, cap_rows, cached_ckpt) {
            (rl, Some(rows), _) if rl > 0 => Some((rl, rows)),
            (_, None, Some((cl, ck))) => Some((cl, ck.rows.clone())),
            _ => None,
        };
        let resume_layer = cand_resume.as_ref().map(|(l, _)| *l);

        let (cand_layers, _) = with_sim_bf16_residual(sim_bf16, || {
            capture_layer_range(
                runtime,
                &cand_ops,
                &prompt_ids,
                soft_prompt.as_deref().map(|sp| sp.embeds.as_slice()),
                cand_resume.as_ref().map(|(l, r)| (*l, r.as_slice())),
                None,
                None,
                start_l,
                end_l,
            )
        })?;

        let span_len = e_pos - s_pos;
        let logit_cap = opts.max_logit_positions.max(1).min(span_len);
        let logit_start = e_pos - logit_cap;
        let can_logit_kl = opts.include_logit_kl && plan.output.is_some();

        // Compute per-layer logit-lens KL in one batched `lm_head` sweep if requested.
        let mut logit_stats: Vec<Option<LayerLogitSummary>> = vec![None; end_l - start_l + 1];
        if can_logit_kl {
            let n_layers_p = end_l - start_l + 1;
            let total_vecs = n_layers_p * logit_cap;
            let mut ref_normed: Vec<Vec<f32>> = Vec::with_capacity(total_vecs);
            let mut cand_normed: Vec<Vec<f32>> = Vec::with_capacity(total_vecs);
            for offset in 0..n_layers_p {
                let r_rows = &ref_layers[offset];
                let c_rows = &cand_layers[offset];
                let r_part: Vec<Vec<f32>> = (logit_start..e_pos)
                    .into_par_iter()
                    .map(|p| {
                        ref_state
                            .ops
                            .apply_final_norm(runtime.backend(), &r_rows[p])
                    })
                    .collect();
                let c_part: Vec<Vec<f32>> = (logit_start..e_pos)
                    .into_par_iter()
                    .map(|p| cand_ops.apply_final_norm(runtime.backend(), &c_rows[p]))
                    .collect();
                ref_normed.extend(r_part);
                cand_normed.extend(c_part);
            }

            let shared_head = ref_state.ops.shares_output_head(&cand_ops);
            let mut per_vec_res: Vec<(f64, bool)> = Vec::with_capacity(total_vecs);
            for cs in (0..total_vecs).step_by(LOGIT_CHUNK_SIZE) {
                let ce = (cs + LOGIT_CHUNK_SIZE).min(total_vecs);
                let clen = ce - cs;
                let (r_log, c_log) = if shared_head {
                    let mut comb: Vec<&[f32]> = Vec::with_capacity(clen * 2);
                    for v in &ref_normed[cs..ce] {
                        comb.push(v.as_slice());
                    }
                    for v in &cand_normed[cs..ce] {
                        comb.push(v.as_slice());
                    }
                    let mut all = ref_state
                        .ops
                        .head_over_normed_many(runtime.backend(), &comb)
                        .map_err(|e| LqlError::exec("layer_chaos_profile lm_head failed", e))?
                        .ok_or_else(|| LqlError::Execution("no output head".into()))?;
                    let c_part = all.split_off(clen);
                    (all, c_part)
                } else {
                    let r_refs: Vec<&[f32]> =
                        ref_normed[cs..ce].iter().map(Vec::as_slice).collect();
                    let c_refs: Vec<&[f32]> =
                        cand_normed[cs..ce].iter().map(Vec::as_slice).collect();
                    let rl = ref_state
                        .ops
                        .head_over_normed_many(runtime.backend(), &r_refs)
                        .map_err(|e| LqlError::exec("layer_chaos_profile ref lm_head failed", e))?
                        .ok_or_else(|| LqlError::Execution("no output head".into()))?;
                    let cl = cand_ops
                        .head_over_normed_many(runtime.backend(), &c_refs)
                        .map_err(|e| LqlError::exec("layer_chaos_profile cand lm_head failed", e))?
                        .ok_or_else(|| LqlError::Execution("no output head".into()))?;
                    (rl, cl)
                };
                let chunk_out: Vec<(f64, bool)> = (0..clen)
                    .into_par_iter()
                    .map(|i| kl_and_top1_match(&r_log[i], &c_log[i]))
                    .collect();
                per_vec_res.extend(chunk_out);
            }

            for (offset, slot) in logit_stats.iter_mut().enumerate() {
                let slice = &per_vec_res[offset * logit_cap..(offset + 1) * logit_cap];
                let mut sum = 0.0f64;
                let mut mx = 0.0f64;
                let mut flips = 0usize;
                for &(kl, eq) in slice {
                    sum += kl;
                    if kl > mx {
                        mx = kl;
                    }
                    if !eq {
                        flips += 1;
                    }
                }
                let last_kl = slice.last().map_or(0.0, |&(kl, _)| kl);
                let agree = (logit_cap - flips) as f32 / logit_cap as f32;
                *slot = Some((sum / logit_cap as f64, mx, last_kl, agree, flips));
            }
        }

        // Assemble per-layer hidden delta & amplification stats.
        let mut entries = Vec::with_capacity(end_l - start_l + 1);
        let mut prev_rel: Option<f64> = None;
        let mut first_nonzero: Option<usize> = None;
        let mut peak_amp: Option<(usize, f64)> = None;

        for offset in 0..=(end_l - start_l) {
            let l = start_l + offset;
            let r_rows = &ref_layers[offset];
            let c_rows = &cand_layers[offset];
            let mut rel_sum = 0.0f64;
            let mut rel_max = 0.0f64;
            let mut rel_last = 0.0f64;
            let mut abs_sum = 0.0f64;
            let mut abs_last = 0.0f64;
            let mut max_elem = 0.0f32;
            for p in s_pos..e_pos {
                let mut diff_sq = 0.0f64;
                let mut ref_sq = 0.0f64;
                for (&rv, &cv) in r_rows[p].iter().zip(&c_rows[p]) {
                    let d = cv - rv;
                    let ad = d.abs();
                    if ad > max_elem {
                        max_elem = ad;
                    }
                    diff_sq += (d as f64) * (d as f64);
                    ref_sq += (rv as f64) * (rv as f64);
                }
                let abs_d = diff_sq.sqrt();
                let rel_d = abs_d / (ref_sq.sqrt() + 1e-12);
                rel_sum += rel_d;
                abs_sum += abs_d;
                if rel_d > rel_max {
                    rel_max = rel_d;
                }
                if p + 1 == e_pos {
                    rel_last = rel_d;
                    abs_last = abs_d;
                }
            }
            let rel_mean = rel_sum / span_len as f64;
            let abs_mean = abs_sum / span_len as f64;
            if first_nonzero.is_none() && rel_mean > 0.0 {
                first_nonzero = Some(l);
            }
            let amp = prev_rel.and_then(|pr| (pr > 1e-12).then(|| rel_mean / pr));
            if let Some(a) = amp {
                if peak_amp.is_none_or(|(_, best)| a > best) {
                    peak_amp = Some((l, a));
                }
            }
            prev_rel = Some(rel_mean);

            let lp = &plan.layers[l];
            let (kl_mean, kl_max, kl_last, top1_agree, top1_flips) = match logit_stats[offset] {
                Some((m, mx, last, ag, fl)) => (Some(m), Some(mx), Some(last), Some(ag), Some(fl)),
                None => (None, None, None, None, None),
            };
            entries.push(LayerChaosEntry {
                layer: l,
                layer_type: lp.attention.declared_name(),
                is_recurrent: lp.attention.recurrent_state_elements().is_some(),
                is_edited: edited_set.contains(&l),
                rel_hidden_delta_mean: rel_mean,
                rel_hidden_delta_max: rel_max,
                rel_hidden_delta_last: rel_last,
                abs_hidden_delta_mean: abs_mean,
                abs_hidden_delta_last: abs_last,
                max_abs_elem_delta: max_elem,
                amplification_ratio: amp,
                logit_kl_mean: kl_mean,
                logit_kl_max: kl_max,
                logit_kl_last: kl_last,
                logit_top1_agree: top1_agree,
                logit_top1_flips: top1_flips,
            });
        }

        let downstream_recurrent_layers_crossed = match dirty_layer {
            Some(dl) => plan
                .layers
                .iter()
                .enumerate()
                .filter(|(i, lp)| {
                    *i > dl && *i <= end_l && lp.attention.recurrent_state_elements().is_some()
                })
                .count(),
            None => 0,
        };
        let last_entry = entries.last().expect("non-empty layer range");

        Ok(LayerChaosReport {
            prompt_tokens: seq_len,
            start_pos: s_pos,
            end_pos: e_pos,
            start_layer: start_l,
            end_layer: end_l,
            sim_bf16,
            sim_bf16_ref,
            ref_source: ref_state.ref_source,
            first_dirty_layer: dirty_layer,
            resume_layer,
            edited_layers: edited_set.into_iter().collect(),
            first_nonzero_delta_layer: first_nonzero,
            peak_amplification_layer: peak_amp.map(|(l, _)| l),
            peak_amplification_ratio: peak_amp.map(|(_, a)| a),
            downstream_recurrent_layers_crossed,
            final_rel_hidden_delta_mean: last_entry.rel_hidden_delta_mean,
            final_rel_hidden_delta_last: last_entry.rel_hidden_delta_last,
            final_logit_kl_mean: last_entry.logit_kl_mean,
            final_logit_kl_last: last_entry.logit_kl_last,
            layers: entries,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn capture_layer_range(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    prompt_ids: &[u32],
    soft_prompt_embeds: Option<&[Vec<f32>]>,
    resume: Option<(usize, &[Vec<f32>])>,
    capture_layer: Option<usize>,
    warm_cache: Option<(&super::PreparedCache, &str)>,
    start_l: usize,
    end_l: usize,
) -> Result<LayerRangeCapture, LqlError> {
    let plan = runtime.plan();
    let mut kv = v3_continuation(runtime)?.build();
    if let Some(embeds) = soft_prompt_embeds {
        prefill_prepared_embeds(plan, ops, embeds, runtime.backend(), &mut *kv)
            .map_err(|e| LqlError::exec("layer_chaos_profile soft-prompt prefill failed", e))?;
    }
    let mut tap_req = BatchTapRequest::default();
    if let Some(cl) = capture_layer {
        tap_req.layer_inputs.insert(cl);
    }
    let mut tap_out = BatchTapOutput::default();
    let mut captured: Vec<Option<Vec<Vec<f32>>>> = vec![None; end_l - start_l + 1];

    let mut sink = |event: PlaneEvent| {
        if let PlaneEvent::Layer { index, trace } = event {
            if index >= start_l && index <= end_l {
                if let Plane::Rows(rows) = &trace.post_layer {
                    captured[index - start_l] = Some(rows.clone());
                }
            }
        }
        Ok(())
    };

    let resume_pt = resume.map(|(l, rows)| ResumePoint {
        next_layer: l,
        hidden: Plane::Rows(rows.to_vec()),
    });
    let taps_opt = capture_layer.map(|_| (&tap_req, &mut tap_out));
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
    .map_err(|e| LqlError::exec("layer_chaos_profile forward pass failed", e))?;

    let cap_rows = capture_layer.and_then(|cl| tap_out.layer_inputs.remove(&cl));
    if let (Some((cache, fp)), Some(cl), Some(rows)) = (warm_cache, capture_layer, &cap_rows) {
        cache.put_state_layer(
            fp,
            prompt_ids.to_vec(),
            cl,
            super::BaseLayerCheckpoint {
                rows: rows.clone(),
                emb_last: None,
                post_attn_last: Vec::new(),
                post_layer_last: Vec::new(),
            },
        );
    }

    let mut out = Vec::with_capacity(captured.len());
    for (off, opt) in captured.into_iter().enumerate() {
        let rows = opt.ok_or_else(|| {
            LqlError::Execution(format!(
                "layer_chaos_profile: missing post_layer rows at L{}",
                start_l + off
            ))
        })?;
        out.push(rows);
    }
    Ok((out, cap_rows))
}

pub(super) fn kl_and_top1_match(ref_logits: &[f32], cand_logits: &[f32]) -> (f64, bool) {
    let vocab = ref_logits.len().min(cand_logits.len());
    let (mut r_max, mut c_max) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    let (mut r_top, mut c_top) = (0usize, 0usize);
    for i in 0..vocab {
        let rl = ref_logits[i] as f64;
        let cl = cand_logits[i] as f64;
        if rl > r_max {
            r_max = rl;
            r_top = i;
        }
        if cl > c_max {
            c_max = cl;
            c_top = i;
        }
    }
    let mut r_sum = 0.0f64;
    let mut c_sum = 0.0f64;
    for i in 0..vocab {
        r_sum += (ref_logits[i] as f64 - r_max).exp();
        c_sum += (cand_logits[i] as f64 - c_max).exp();
    }
    let r_lse = r_max + r_sum.ln();
    let c_lse = c_max + c_sum.ln();
    let mut kl = 0.0f64;
    for i in 0..vocab {
        let log_pr = ref_logits[i] as f64 - r_lse;
        let pr = log_pr.exp();
        if pr > 1e-30 {
            let log_pc = cand_logits[i] as f64 - c_lse;
            kl += pr * (log_pr - log_pc);
        }
    }
    (kl.max(0.0), r_top == c_top)
}

fn resolve_pos(raw: isize, seq_len: usize, allow_end: bool) -> Result<usize, LqlError> {
    let resolved = if raw < 0 { seq_len as isize + raw } else { raw };
    let max_val = if allow_end {
        seq_len
    } else {
        seq_len.saturating_sub(1)
    };
    if resolved < 0 || (resolved as usize) > max_val {
        return Err(LqlError::Execution(format!(
            "layer_chaos_profile: bound {raw} out of range for prompt length {seq_len}"
        )));
    }
    Ok(resolved as usize)
}
