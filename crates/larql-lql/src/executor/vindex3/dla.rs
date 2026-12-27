//! Native Direct Logit Attribution (`DLA`) on VINDEX3 containers.
//!
//! Runs ONE batch prefill pass over the prompt (honoring any pending live weight edits),
//! linearizes the final norm at the prompt's last position to form `u_eff`, and computes:
//! - Exact additive layer attribution: `emb + sum_l (op_dla[l] + ffn_dla[l]) == pre_softcap_logit_diff`.
//! - Optional exact per-column FFN attribution (`TOP <k> COLUMNS`), linearizing `post_ffn_norm`
//!   (and `residual_scale` / `layer_scale` when declared) so `sum_c col_dla[l, c] == ffn_dla[l]`.

use std::collections::BTreeSet;

use larql_vindex::format::vindex3::opplan::exec::controls::with_sim_bf16_residual;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::exec::BatchTapRequest;
use larql_vindex::format::vindex3::opplan::{LayerAttention, LayerFfn};
use serde::{Deserialize, Serialize};

use super::dla_math::{
    dot_diff_f64, dot_f64, format_dla_report, linearize_norm, load_two_rows, mixer_label,
    plan_plain_dla_checkpoint_opts, resolve_dla_layers, resolve_dla_target, run_dla_traversal,
    DlaCheckpointOpts,
};
use super::{encode_raw_prompt, prepared_operands_for_session};
use crate::ast::{CaptureLayers, DlaTarget};
use crate::error::LqlError;
use crate::executor::Session;

/// One layer's direct logit attribution row.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DlaLayerRow {
    pub layer: usize,
    pub mixer: &'static str,
    pub operator_dla: f32,
    pub ffn_dla: f32,
    pub layer_dla: f32,
    pub cumulative_dla: f32,
}

/// One dense FFN column/neuron's direct logit attribution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DlaColumnRow {
    pub layer: usize,
    pub column: usize,
    pub activation: f32,
    pub projection: f32,
    pub contribution: f32,
}

/// One softmax attention head's direct logit attribution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DlaHeadRow {
    pub layer: usize,
    pub head: usize,
    pub head_norm: f32,
    pub contribution: f32,
    /// Pre-`o_proj` gated head output vector (`[head_dim]`) at the last position.
    /// Kept internal (skipped in public JSON) to compute exact `weight_term` / `act_term` in `DIFF DLA`.
    #[serde(default, skip_serializing)]
    pub(crate) head_out: Vec<f32>,
    /// Effective projection vector `u_attn^T W_o[:, head_slice]` (`[head_dim]`).
    #[serde(default, skip_serializing)]
    pub(crate) head_proj: Vec<f32>,
}

/// One `ShortConv` channel's direct logit attribution (`gated_y[c] * (u_conv · W_out[:, c])`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DlaChannelRow {
    pub layer: usize,
    pub channel: usize,
    pub activation: f32,
    pub projection: f32,
    pub contribution: f32,
}

/// Typed result of `DLA "<prompt>" FOR "<token_a>" VS "<token_b>" ...;`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DlaReport {
    pub prompt_ids: Vec<u32>,
    pub target_a: String,
    pub token_id_a: u32,
    pub logit_a: f32,
    pub target_b: String,
    pub token_id_b: u32,
    pub logit_b: f32,
    pub exact_logit_diff: f32,
    pub pre_softcap_diff: f32,
    pub softcapping: Option<f32>,
    pub embedding_dla: f32,
    pub total_dla: f32,
    pub layers: Vec<DlaLayerRow>,
    pub top_columns: Vec<DlaColumnRow>,
    pub dense_ffn_layers_attributed: usize,
    pub top_heads: Vec<DlaHeadRow>,
    pub softmax_layers_attributed: usize,
    pub top_channels: Vec<DlaChannelRow>,
    pub short_conv_layers_attributed: usize,
    pub executes_patched: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume_layer: Option<usize>,
    pub elapsed_ms: f64,
}

impl super::V3ReadOnlyView<'_> {
    /// Thread-safe (`Sync`) direct logit attribution over a read-only VINDEX3 view.
    #[allow(clippy::too_many_arguments)]
    pub fn dla(
        &self,
        prompt: &str,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
        layers: Option<&CaptureLayers>,
        top_columns: Option<u32>,
        top_heads: Option<u32>,
        top_channels: Option<u32>,
    ) -> Result<DlaReport, LqlError> {
        let target_a = target_a.into();
        let target_b = target_b.into();
        let (runtime, tokenizer, overlay, bos_token, prepared_cache) = (
            self.runtime,
            self.tokenizer,
            self.overlay,
            self.bos_token,
            self.prepared_cache,
        );
        let start = std::time::Instant::now();
        with_sim_bf16_residual(self.sim_bf16, || {
            let (ops, overrides, cache_key) =
                prepared_operands_for_session(runtime, overlay, prepared_cache)?;
            let soft_prompt = prepared_cache.soft_prompt();
            let ckpt_opts = if soft_prompt.is_none() && overrides.is_some() {
                plan_plain_dla_checkpoint_opts(
                    runtime.plan(),
                    tokenizer,
                    bos_token,
                    prepared_cache,
                    cache_key.as_ref(),
                    prompt,
                    layers,
                    top_columns,
                    top_heads,
                    top_channels,
                )?
            } else {
                DlaCheckpointOpts::default()
            };
            compute_dla_on(
                runtime,
                tokenizer,
                bos_token,
                prepared_cache,
                &ops,
                overrides.as_ref(),
                cache_key,
                soft_prompt.as_deref(),
                prompt,
                &target_a,
                &target_b,
                layers,
                top_columns,
                top_heads,
                top_channels,
                true,
                &ckpt_opts,
                start,
            )
        })
    }
}

/// Core DLA pass over an explicit `(ops, overrides, soft_prompt)` realization.
/// When `truncate_top == false`, returns every attributed column/head/channel across requested
/// layers (sorted by `|contribution|`) so `DIFF DLA` computes exact deltas without top-k clipping.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_dla_on(
    runtime: &super::V3Runtime,
    tokenizer: &larql_vindex::tokenizers::Tokenizer,
    bos_token: Option<u32>,
    prepared_cache: &super::PreparedCache,
    ops: &larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands,
    overrides: Option<&larql_inference::vindex3::OperandOverrides>,
    cache_key: Option<super::PreparedCacheKey>,
    soft_prompt: Option<&super::SoftPromptState>,
    prompt: &str,
    target_a: &DlaTarget,
    target_b: &DlaTarget,
    layers: Option<&CaptureLayers>,
    top_columns: Option<u32>,
    top_heads: Option<u32>,
    top_channels: Option<u32>,
    truncate_top: bool,
    ckpt_opts: &DlaCheckpointOpts,
    start: std::time::Instant,
) -> Result<DlaReport, LqlError> {
    let prompt_ids = encode_raw_prompt(tokenizer, prompt, bos_token)?;
    compute_dla_on_ids(
        runtime,
        tokenizer,
        prepared_cache,
        ops,
        overrides,
        cache_key,
        soft_prompt,
        prompt_ids,
        target_a,
        target_b,
        layers,
        top_columns,
        top_heads,
        top_channels,
        truncate_top,
        ckpt_opts,
        start,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_dla_on_ids(
    runtime: &super::V3Runtime,
    tokenizer: &larql_vindex::tokenizers::Tokenizer,
    prepared_cache: &super::PreparedCache,
    ops: &larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands,
    overrides: Option<&larql_inference::vindex3::OperandOverrides>,
    cache_key: Option<super::PreparedCacheKey>,
    soft_prompt: Option<&super::SoftPromptState>,
    prompt_ids: Vec<u32>,
    target_a: &DlaTarget,
    target_b: &DlaTarget,
    layers: Option<&CaptureLayers>,
    top_columns: Option<u32>,
    top_heads: Option<u32>,
    top_channels: Option<u32>,
    truncate_top: bool,
    ckpt_opts: &DlaCheckpointOpts,
    start: std::time::Instant,
) -> Result<DlaReport, LqlError> {
    let plan = runtime.plan();
    if !plan.residual_topology.is_single_stream() {
        return Err(LqlError::Execution(format!(
            "DLA requires a single-stream residual topology, and `{}` declares {:?}",
            plan.component, plan.residual_topology
        )));
    }
    let output_op = plan
        .output
        .as_ref()
        .ok_or_else(|| LqlError::Execution("the component carries no output head".into()))?;
    let vocab_size = output_op.projection.shape[0];
    let hidden = output_op.projection.shape[1];

    let requested_layers = resolve_dla_layers(layers, plan.layers.len())?;
    let top_k = top_columns.unwrap_or(0) as usize;
    let top_h = top_heads.unwrap_or(0) as usize;
    let top_c = top_channels.unwrap_or(0) as usize;
    if top_columns == Some(0) {
        return Err(LqlError::Execution(
            "DLA: TOP column/neuron count must be at least 1".into(),
        ));
    }
    if top_heads == Some(0) {
        return Err(LqlError::Execution(
            "DLA: TOP head count must be at least 1".into(),
        ));
    }
    if top_channels == Some(0) {
        return Err(LqlError::Execution(
            "DLA: TOP channel count must be at least 1".into(),
        ));
    }

    if prompt_ids.is_empty() {
        return Err(LqlError::Execution(
            "DLA: prompt encoded to zero tokens".into(),
        ));
    }
    let (token_id_a, label_a) = resolve_dla_target(tokenizer, target_a, "FOR", vocab_size)?;
    let (token_id_b, label_b) = resolve_dla_target(tokenizer, target_b, "VS", vocab_size)?;

    let executes_patched = overrides.is_some();
    let source = match overrides {
        Some(ov) => OperandSource::overlaid(runtime.store(), ov),
        None => runtime.operands(),
    };

    let mut taps = BatchTapRequest::default();
    let mut dense_layers: Vec<usize> = Vec::new();
    let mut softmax_layers: Vec<usize> = Vec::new();
    let mut short_conv_layers: Vec<usize> = Vec::new();
    if top_k > 0 {
        for &l in &requested_layers {
            if plan.layers[l]
                .ffn
                .as_ref()
                .and_then(LayerFfn::dense)
                .is_some()
            {
                taps.ffn_down_input.insert(l);
                if plan.layers[l].post_ffn_norm.is_some() {
                    taps.ffn_down_output.insert(l);
                }
                dense_layers.push(l);
            }
        }
    }
    if top_h > 0 {
        for &l in &requested_layers {
            if plan.layers[l].attention.softmax().is_some() {
                taps.attn_head_out.insert(l);
                softmax_layers.push(l);
            }
        }
    }
    if top_c > 0 {
        for &l in &requested_layers {
            if matches!(plan.layers[l].attention, LayerAttention::ShortConv(_)) {
                taps.short_conv.insert(l);
                short_conv_layers.push(l);
            }
        }
    }

    let trav = run_dla_traversal(
        runtime,
        prepared_cache,
        ops,
        cache_key.clone(),
        soft_prompt,
        &prompt_ids,
        &mut taps,
        ckpt_opts,
    )?;
    let observed = trav.observed;
    let tap_out = trav.tap_out;
    let post_attn = trav.post_attn;
    let post_layer = trav.post_layer;

    let exit = observed
        .exits
        .first()
        .ok_or_else(|| LqlError::Execution("DLA: traversal returned no exit logits".into()))?;
    if let Some(fp) = super::disk_cache::state_fingerprint(cache_key.as_ref(), soft_prompt) {
        prepared_cache.put_state_hidden(&fp, prompt_ids.clone(), exit.hidden.clone());
    }
    let logit_a = exit.logits[token_id_a as usize];
    let logit_b = exit.logits[token_id_b as usize];
    let exact_logit_diff = logit_a - logit_b;

    let resume_last = ckpt_opts
        .resume_from
        .as_ref()
        .and_then(|(_, ckpt)| ckpt.last_row());
    let pre_final = if plan.layers.is_empty() {
        trav.h_emb
            .clone()
            .ok_or_else(|| LqlError::Execution("DLA: embedding state was not captured".into()))?
    } else if let Some(pl) = post_layer[plan.layers.len() - 1].clone() {
        pl
    } else if let Some(last_row) = resume_last {
        last_row.clone()
    } else {
        return Err(LqlError::Execution(
            "DLA: final layer residual was not captured".into(),
        ));
    };

    // Read the two vocabulary rows from the resident prepared output head (matching the
    // exact Q8 or BF16 realization that computed `exit.logits`), falling back to a
    // 2-row range read from `source` for exotic packed head representations.
    let (row_a, row_b) = if token_id_a == token_id_b {
        match ops
            .select_output_head(&[token_id_a])
            .and_then(|h| h.row_f32(0))
        {
            Ok(r) => (r.clone(), r),
            Err(_) => load_two_rows(
                &source,
                &output_op.projection,
                token_id_a as usize,
                token_id_b as usize,
                vocab_size,
                hidden,
            )
            .map_err(|e| LqlError::exec("DLA failed to read output head rows", e))?,
        }
    } else {
        match ops
            .select_output_head(&[token_id_a, token_id_b])
            .and_then(|h| Ok((h.row_f32(0)?, h.row_f32(1)?)))
        {
            Ok(pair) => pair,
            Err(_) => load_two_rows(
                &source,
                &output_op.projection,
                token_id_a as usize,
                token_id_b as usize,
                vocab_size,
                hidden,
            )
            .map_err(|e| LqlError::exec("DLA failed to read output head rows", e))?,
        }
    };

    let mult = output_op.multiplier.unwrap_or(1.0) as f32;
    let u_diff: Vec<f32> = row_a
        .iter()
        .zip(row_b.iter())
        .map(|(&a, &b)| (a - b) * mult)
        .collect();

    // Pre-softcap exact difference is `dot(u_diff, final_hidden)`.
    let pre_softcap_diff = dot_f64(&u_diff, &exit.hidden) as f32;

    // Pull `u_diff` back through `final_norm` at the operating point `pre_final`.
    let u_eff = match &plan.final_norm {
        Some(norm) => linearize_norm(&source, norm, &pre_final, &u_diff)
            .map_err(|e| LqlError::exec("DLA failed to linearize final norm", e))?,
        None => u_diff,
    };

    let last_pos = soft_prompt.map_or(0, |sp| sp.n_soft) + prompt_ids.len().saturating_sub(1);
    let h_emb_fallback = if trav.h_emb.is_none() {
        prompt_ids
            .last()
            .and_then(|&tid| ops.embed_token(plan, runtime.backend(), tid, last_pos).ok())
    } else {
        None
    };
    let embedding_dla = trav
        .h_emb
        .as_deref()
        .or(h_emb_fallback.as_deref())
        .map(|h| dot_f64(&u_eff, h) as f32)
        .unwrap_or(0.0);
    let requested_set: BTreeSet<usize> = requested_layers.iter().copied().collect();

    let resume_layer = ckpt_opts.resume_from.as_ref().map(|(rl, _)| *rl);
    let skip_prefix_layers = resume_layer.is_some_and(|rl| rl > 0 && post_attn[0].is_none());
    let start_l = if skip_prefix_layers {
        resume_layer.unwrap_or(0)
    } else {
        0
    };
    let mut prev: &[f32] = if start_l > 0 {
        resume_last.map(Vec::as_slice).ok_or_else(|| {
            LqlError::Execution("DLA: resume checkpoint has no last-position residual".into())
        })?
    } else {
        trav.h_emb
            .as_deref()
            .or(h_emb_fallback.as_deref())
            .ok_or_else(|| LqlError::Execution("DLA: embedding state was not captured".into()))?
    };
    let mut cum = if start_l > 0 {
        dot_f64(&u_eff, prev)
    } else {
        embedding_dla as f64
    };
    let mut all_layer_rows: Vec<DlaLayerRow> = Vec::with_capacity(requested_layers.len());
    for (l, layer_plan) in plan.layers.iter().enumerate().skip(start_l) {
        let pa = post_attn[l]
            .as_ref()
            .ok_or_else(|| LqlError::Execution(format!("DLA: layer {l} post_attention missing")))?;
        let pl = post_layer[l]
            .as_ref()
            .ok_or_else(|| LqlError::Execution(format!("DLA: layer {l} post_layer missing")))?;

        // Note: if `layer_scale` is present, `pl = layer_scale * (pa + ffn_delta)`,
        // so `pl - prev` still telescopes cleanly to `pre_final - h_emb`.
        let op_dla = dot_diff_f64(&u_eff, pa, prev) as f32;
        let ffn_dla = dot_diff_f64(&u_eff, pl, pa) as f32;
        let layer_dla = op_dla + ffn_dla;
        cum += (op_dla as f64) + (ffn_dla as f64);

        if requested_set.contains(&l) {
            all_layer_rows.push(DlaLayerRow {
                layer: l,
                mixer: mixer_label(&layer_plan.attention),
                operator_dla: op_dla,
                ffn_dla,
                layer_dla,
                cumulative_dla: cum as f32,
            });
        }
        prev = pl;
    }
    let total_dla = cum as f32;

    // Optional exact per-column FFN attribution across requested dense FFN layers.
    let mut columns: Vec<DlaColumnRow> = Vec::new();
    for &l in &dense_layers {
        let layer_plan = &plan.layers[l];
        let Some(ffn) = layer_plan.ffn.as_ref().and_then(LayerFfn::dense) else {
            continue;
        };
        let down_in_rows = tap_out.ffn_down_input.get(&l).ok_or_else(|| {
            LqlError::Execution(format!("DLA: layer {l} ffn.down_input was not captured"))
        })?;
        let act = down_in_rows
            .last()
            .ok_or_else(|| LqlError::Execution(format!("DLA: layer {l} ffn.down_input empty")))?;

        // Effective direction entering `W_down` output space (`down_output` before post_ffn_norm).
        let mut u_ffn = scale_u_for_layer(&source, layer_plan, &u_eff)?;
        if let Some(post_norm) = &layer_plan.post_ffn_norm {
            let down_out_rows = tap_out.ffn_down_output.get(&l).ok_or_else(|| {
                LqlError::Execution(format!("DLA: layer {l} ffn.down_output was not captured"))
            })?;
            let down_out_last = down_out_rows.last().ok_or_else(|| {
                LqlError::Execution(format!("DLA: layer {l} ffn.down_output empty"))
            })?;
            u_ffn = linearize_norm(&source, post_norm, down_out_last, &u_ffn)
                .map_err(|e| LqlError::exec("DLA failed to linearize post_ffn_norm", e))?;
        }

        let w_down = ops
            .dense_ffn_down_f32(plan, l)
            .or_else(|_| source.load(&ffn.down))
            .map_err(|e| LqlError::exec("DLA failed to load FFN down projection", e))?;
        let intermediate = ffn.intermediate_size;
        if w_down.len() != hidden * intermediate || act.len() != intermediate {
            return Err(LqlError::Execution(format!(
                    "DLA: layer {l} down projection shape mismatch (got {} weights, {} activations, expected {hidden}x{intermediate})",
                    w_down.len(),
                    act.len()
                )));
        }

        // Compute `col_proj[c] = sum_r u_ffn[r] * W_down[r, c]` in row-major order (cache-friendly!).
        let mut col_proj = vec![0.0f64; intermediate];
        for (r, &ur) in u_ffn.iter().enumerate() {
            let ur = ur as f64;
            if ur == 0.0 {
                continue;
            }
            let row = &w_down[r * intermediate..(r + 1) * intermediate];
            for (acc, &w) in col_proj.iter_mut().zip(row.iter()) {
                *acc += ur * (w as f64);
            }
        }

        for (c, (&a, &p)) in act.iter().zip(col_proj.iter()).enumerate() {
            let proj = p as f32;
            let contrib = ((a as f64) * p) as f32;
            columns.push(DlaColumnRow {
                layer: l,
                column: c,
                activation: a,
                projection: proj,
                contribution: contrib,
            });
        }
    }

    columns.sort_by(|a, b| {
        b.contribution
            .abs()
            .total_cmp(&a.contribution.abs())
            .then_with(|| a.layer.cmp(&b.layer))
            .then_with(|| a.column.cmp(&b.column))
    });
    if truncate_top {
        columns.truncate(top_k);
    }

    // Optional exact per-head softmax attention attribution across requested softmax layers.
    let mut heads: Vec<DlaHeadRow> = Vec::new();
    for &l in &softmax_layers {
        let layer_plan = &plan.layers[l];
        let Some(attn_op) = layer_plan.attention.softmax() else {
            continue;
        };
        let head_out_rows = tap_out.attn_head_out.get(&l).ok_or_else(|| {
            LqlError::Execution(format!("DLA: layer {l} attn.head_out was not captured"))
        })?;
        let head_out = head_out_rows
            .last()
            .ok_or_else(|| LqlError::Execution(format!("DLA: layer {l} attn.head_out empty")))?;
        let q_rows = attn_op.num_q_heads * attn_op.head_dim;
        let w_o = ops
            .attention_o_proj_f32(plan, l)
            .or_else(|_| source.load(&attn_op.o))
            .map_err(|e| LqlError::exec("DLA failed to load attention o_proj", e))?;
        if w_o.len() != hidden * q_rows || head_out.len() != q_rows {
            return Err(LqlError::Execution(format!(
                    "DLA: layer {l} o_proj shape mismatch (got {} weights, {} head_out, expected {hidden}x{q_rows})",
                    w_o.len(),
                    head_out.len()
                )));
        }

        let mut u_attn = scale_u_for_layer(&source, layer_plan, &u_eff)?;
        if let Some(post_norm) = &layer_plan.post_attention_norm {
            // Reconstruct exact pre-post_attention_norm output `W_o @ head_out + o_bias`
            // as the linearization operating point.
            let o_bias = attn_op
                .o_bias
                .as_ref()
                .map(|b| source.load(b))
                .transpose()
                .map_err(|e| LqlError::exec("DLA failed to load o_proj bias", e))?;
            let mut attn_out = vec![0.0f32; hidden];
            for (r, dst) in attn_out.iter_mut().enumerate() {
                let row = &w_o[r * q_rows..(r + 1) * q_rows];
                let mut sum: f64 = row
                    .iter()
                    .zip(head_out.iter())
                    .map(|(&w, &x)| (w as f64) * (x as f64))
                    .sum();
                if let Some(ref bias) = o_bias {
                    sum += bias[r] as f64;
                }
                *dst = sum as f32;
            }
            u_attn = linearize_norm(&source, post_norm, &attn_out, &u_attn)
                .map_err(|e| LqlError::exec("DLA failed to linearize post_attention_norm", e))?;
        }

        // Compute `in_proj[j] = sum_r u_attn[r] * W_o[r, j]` in cache-friendly row-major order.
        let mut in_proj = vec![0.0f64; q_rows];
        for (r, &ur) in u_attn.iter().enumerate() {
            let ur = ur as f64;
            if ur == 0.0 {
                continue;
            }
            let row = &w_o[r * q_rows..(r + 1) * q_rows];
            for (acc, &w) in in_proj.iter_mut().zip(row.iter()) {
                *acc += ur * (w as f64);
            }
        }

        let hd = attn_op.head_dim;
        for h in 0..attn_op.num_q_heads {
            let ho = &head_out[h * hd..(h + 1) * hd];
            let pr = &in_proj[h * hd..(h + 1) * hd];
            let contrib: f64 = ho
                .iter()
                .zip(pr.iter())
                .map(|(&x, &p)| (x as f64) * p)
                .sum();
            let norm: f64 = ho
                .iter()
                .map(|&x| (x as f64) * (x as f64))
                .sum::<f64>()
                .sqrt();
            heads.push(DlaHeadRow {
                layer: l,
                head: h,
                head_norm: norm as f32,
                contribution: contrib as f32,
                head_out: ho.to_vec(),
                head_proj: pr.iter().map(|&p| p as f32).collect(),
            });
        }
    }
    heads.sort_by(|a, b| {
        b.contribution
            .abs()
            .total_cmp(&a.contribution.abs())
            .then_with(|| a.layer.cmp(&b.layer))
            .then_with(|| a.head.cmp(&b.head))
    });
    if truncate_top {
        heads.truncate(top_h);
    }

    // Optional exact per-channel ShortConv attribution across requested ShortConv layers.
    let mut channels: Vec<DlaChannelRow> = Vec::new();
    for &l in &short_conv_layers {
        let layer_plan = &plan.layers[l];
        let LayerAttention::ShortConv(sc_op) = &layer_plan.attention else {
            continue;
        };
        let planes = tap_out.short_conv.get(&l).ok_or_else(|| {
            LqlError::Execution(format!(
                "DLA: layer {l} short_conv.gated_y was not captured"
            ))
        })?;
        let gated_y = planes.gated_y.last().ok_or_else(|| {
            LqlError::Execution(format!("DLA: layer {l} short_conv.gated_y empty"))
        })?;
        let conv_dim = sc_op.out_proj.shape[1];
        let w_out = ops
            .short_conv_out_proj_f32(plan, l)
            .or_else(|_| source.load(&sc_op.out_proj))
            .map_err(|e| LqlError::exec("DLA failed to load ShortConv out_proj", e))?;
        if w_out.len() != hidden * conv_dim || gated_y.len() != conv_dim {
            return Err(LqlError::Execution(format!(
                    "DLA: layer {l} ShortConv out_proj shape mismatch (got {} weights, {} gated_y, expected {hidden}x{conv_dim})",
                    w_out.len(),
                    gated_y.len()
                )));
        }

        let mut u_conv = scale_u_for_layer(&source, layer_plan, &u_eff)?;
        if let Some(post_norm) = &layer_plan.post_attention_norm {
            let out_bias = sc_op
                .out_proj_bias
                .as_ref()
                .map(|b| source.load(b))
                .transpose()
                .map_err(|e| LqlError::exec("DLA failed to load ShortConv out_proj bias", e))?;
            let mut conv_out = vec![0.0f32; hidden];
            for (r, dst) in conv_out.iter_mut().enumerate() {
                let row = &w_out[r * conv_dim..(r + 1) * conv_dim];
                let mut sum: f64 = row
                    .iter()
                    .zip(gated_y.iter())
                    .map(|(&w, &x)| (w as f64) * (x as f64))
                    .sum();
                if let Some(ref bias) = out_bias {
                    sum += bias[r] as f64;
                }
                *dst = sum as f32;
            }
            u_conv = linearize_norm(&source, post_norm, &conv_out, &u_conv)
                .map_err(|e| LqlError::exec("DLA failed to linearize post_operator_norm", e))?;
        }

        let mut chan_proj = vec![0.0f64; conv_dim];
        for (r, &ur) in u_conv.iter().enumerate() {
            let ur = ur as f64;
            if ur == 0.0 {
                continue;
            }
            let row = &w_out[r * conv_dim..(r + 1) * conv_dim];
            for (acc, &w) in chan_proj.iter_mut().zip(row.iter()) {
                *acc += ur * (w as f64);
            }
        }

        for (c, (&y, &p)) in gated_y.iter().zip(chan_proj.iter()).enumerate() {
            channels.push(DlaChannelRow {
                layer: l,
                channel: c,
                activation: y,
                projection: p as f32,
                contribution: ((y as f64) * p) as f32,
            });
        }
    }
    channels.sort_by(|a, b| {
        b.contribution
            .abs()
            .total_cmp(&a.contribution.abs())
            .then_with(|| a.layer.cmp(&b.layer))
            .then_with(|| a.channel.cmp(&b.channel))
    });
    if truncate_top {
        channels.truncate(top_c);
    }

    Ok(DlaReport {
        prompt_ids,
        target_a: label_a,
        token_id_a,
        logit_a,
        target_b: label_b,
        token_id_b,
        logit_b,
        exact_logit_diff,
        pre_softcap_diff,
        softcapping: output_op.softcapping,
        embedding_dla,
        total_dla,
        layers: all_layer_rows,
        top_columns: columns,
        dense_ffn_layers_attributed: dense_layers.len(),
        top_heads: heads,
        softmax_layers_attributed: softmax_layers.len(),
        top_channels: channels,
        short_conv_layers_attributed: short_conv_layers.len(),
        executes_patched,
        resume_layer,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    })
}

impl Session {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exec_dla(
        &self,
        prompt: &str,
        target_a: &DlaTarget,
        target_b: &DlaTarget,
        layers: Option<&CaptureLayers>,
        top_columns: Option<u32>,
        top_heads: Option<u32>,
        top_channels: Option<u32>,
    ) -> Result<Vec<String>, LqlError> {
        let report = self.dla(
            prompt,
            target_a,
            target_b,
            layers,
            top_columns,
            top_heads,
            top_channels,
        )?;
        Ok(format_dla_report(&report))
    }
}

fn scale_u_for_layer(
    source: &OperandSource<'_>,
    layer_plan: &larql_vindex::format::vindex3::opplan::LayerPlan,
    u_eff: &[f32],
) -> Result<Vec<f32>, LqlError> {
    let mut u = u_eff.to_vec();
    if let Some(scale) = layer_plan.residual_scale {
        for v in &mut u {
            *v *= scale;
        }
    }
    if let Some(layer_scale_ref) = &layer_plan.layer_scale {
        let s = source
            .load(layer_scale_ref)
            .map_err(|e| LqlError::exec("DLA failed to load layer_scale", e))?;
        if let Some(&scalar) = s.first() {
            for v in &mut u {
                *v *= scalar;
            }
        }
    }
    Ok(u)
}
