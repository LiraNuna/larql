//! Extended batch op dispatch for `larql lql --prompts-jsonl` (keeps `lql_batch.rs` < 800 lines).

use larql_lql::operations::{
    DiffOpenerTreeOptions, DiffRolloutOptions, DiffSeqKlBatchOptions, DiffTraceDivergenceOptions,
    DlaTarget, FitSwigluNeuronOptions, FitSwigluNeuronsOptions, FitSwigluTokenDelta,
    GreedyPromptSpec, LayerChaosOptions, RolloutStartSpec, ScaleOverlayOptions, ScanFfnRankBy,
    ScanFfnSlotsOptions, SeqKlBatchItem, SeqKlTeacher, SwigluNeuronSpec, TraceDivergenceItem,
};
use larql_lql::Session;
use serde_json::Value;

use super::lql_batch_overlay::exec_overlay_op;
use super::lql_batch_parse::{
    parse_layers, parse_nullspace_traces, parse_optional_layer_vec, parse_target,
};
use super::lql_batch_record::{
    parse_compare_baseline, parse_greedy_prompts_and_stops, ProbeRecord,
};

pub(super) fn exec_advanced_probe(
    session: &mut Session,
    op: &str,
    rec: &ProbeRecord,
    default_workers: usize,
) -> Option<Result<Value, String>> {
    if let Some(res) = exec_overlay_op(session, op, rec, default_workers) {
        return Some(res);
    }
    match op {
        "diff_rollout" => Some(exec_diff_rollout(session, rec)),
        "diff_trace_divergence" | "pf_dla" | "first_divergence_dla" => {
            Some(exec_diff_trace_divergence(session, rec, default_workers))
        }
        "diff_opener_tree" => Some(exec_diff_opener_tree(session, rec)),
        "layer_chaos_profile" => Some(exec_layer_chaos(session, rec)),
        "scan_ffn_slots" => Some(exec_scan_ffn_slots(session, rec)),
        "fit_swiglu_neuron" => Some(exec_fit_swiglu(session, rec)),
        "fit_swiglu_neurons" => Some(exec_fit_swiglu_multi(session, rec)),
        "scale_overlay" | "scale_ref_delta" => Some(exec_scale_overlay(session, rec)),
        "diff_seq_kl_batch" => Some(exec_diff_seq_kl_batch(session, rec)),
        _ => None,
    }
}

fn parse_anchor_spec_value(v: &Value) -> Result<RolloutStartSpec, String> {
    if let Some(s) = v.as_str() {
        let trimmed = s.trim();
        if let Ok(at) = trimmed.parse::<isize>() {
            return Ok(RolloutStartSpec {
                start_at: Some(at),
                start_anchor: None,
                anchor_offset_tokens: 0,
            });
        }
        if let Some((head, tail)) = trimmed.rsplit_once(':') {
            if let Ok(off) = tail.trim().parse::<isize>() {
                let hl = head.trim();
                if hl.eq_ignore_ascii_case("pos") || hl.eq_ignore_ascii_case("at") {
                    return Ok(RolloutStartSpec {
                        start_at: Some(off),
                        start_anchor: None,
                        anchor_offset_tokens: 0,
                    });
                }
                if hl.eq_ignore_ascii_case("end") {
                    return Ok(RolloutStartSpec {
                        start_at: Some(if off > 0 { -off } else { off }),
                        start_anchor: None,
                        anchor_offset_tokens: 0,
                    });
                }
                return Ok(RolloutStartSpec {
                    start_at: None,
                    start_anchor: Some(head.to_string()),
                    anchor_offset_tokens: off,
                });
            }
        }
        return Ok(RolloutStartSpec {
            start_at: None,
            start_anchor: Some(trimmed.to_string()),
            anchor_offset_tokens: 0,
        });
    }
    if let Some(obj) = v.as_object() {
        return Ok(RolloutStartSpec {
            start_at: obj
                .get("start_at")
                .and_then(Value::as_i64)
                .map(|x| x as isize),
            start_anchor: obj
                .get("start_anchor")
                .and_then(Value::as_str)
                .map(str::to_string),
            anchor_offset_tokens: obj
                .get("anchor_offset_tokens")
                .and_then(Value::as_i64)
                .unwrap_or(0) as isize,
        });
    }
    Err("anchor spec must be string (e.g. \"</think>:-12\") or object".to_string())
}

fn exec_diff_rollout(session: &Session, rec: &ProbeRecord) -> Result<Value, String> {
    let (prompts, stop_tokens) = parse_greedy_prompts_and_stops(rec)?;
    let prompt_starts: Vec<Option<RolloutStartSpec>> = rec
        .prompts
        .as_deref()
        .map(|arr| {
            arr.iter()
                .map(|v| {
                    let obj = v.as_object()?;
                    let start_at = obj
                        .get("start_at")
                        .and_then(Value::as_i64)
                        .map(|x| x as isize);
                    let start_anchor = obj
                        .get("start_anchor")
                        .and_then(Value::as_str)
                        .map(str::to_string);
                    let anchor_offset_tokens = obj
                        .get("anchor_offset_tokens")
                        .and_then(Value::as_i64)
                        .unwrap_or(0) as isize;
                    (start_at.is_some() || start_anchor.is_some()).then_some(RolloutStartSpec {
                        start_at,
                        start_anchor,
                        anchor_offset_tokens,
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    let default_start =
        (rec.start_at.is_some() || rec.start_anchor.is_some()).then(|| RolloutStartSpec {
            start_at: rec.start_at,
            start_anchor: rec.start_anchor.clone(),
            anchor_offset_tokens: rec.anchor_offset_tokens.unwrap_or(0),
        });
    let anchors: Vec<RolloutStartSpec> = match rec.anchors.as_deref() {
        Some(arr) => arr
            .iter()
            .map(parse_anchor_spec_value)
            .collect::<Result<Vec<_>, _>>()?,
        None => Vec::new(),
    };
    let closure_token = match rec.closure_token.as_deref() {
        Some("") => None,
        Some(s) => Some(s.to_string()),
        None => Some("</think>".to_string()),
    };
    let compare_against = parse_compare_baseline(rec.compare_against.as_deref())?;
    let dla_layers = parse_layers(rec.layers.as_ref())?;
    let opts = DiffRolloutOptions {
        prompts,
        prompt_starts,
        default_start,
        anchors,
        max_new_tokens: rec.max_tokens.unwrap_or(64) as usize,
        stop_tokens,
        borderline_margin: rec.borderline_margin.unwrap_or(0.3),
        low_margin_threshold: rec.low_margin_threshold.unwrap_or(0.15),
        closure_token,
        include_text: rec.include_text.unwrap_or(true),
        sim_bf16: rec.sim_bf16,
        sim_bf16_ref: rec.sim_bf16_ref.unwrap_or(false),
        workers: rec.workers.unwrap_or(1),
        ref_self_chaos: rec.ref_self_chaos.unwrap_or(false),
        compare_against,
        dla_at_first_divergence: rec.dla_at_first_divergence.unwrap_or(false),
        dla_layers,
        dla_top_columns: rec.top_columns.or(Some(16)),
        dla_top_heads: rec.top_heads.or(Some(16)),
        dla_top_channels: rec.top_channels.or(Some(8)),
        dla_top_culprits: rec.top_culprits.unwrap_or(20),
    };
    let rep = session.diff_rollout(&opts).map_err(|e| e.to_string())?;
    serde_json::to_value(&rep).map_err(|e| e.to_string())
}

fn exec_diff_trace_divergence(
    session: &Session,
    rec: &ProbeRecord,
    default_workers: usize,
) -> Result<Value, String> {
    let raw_items = rec
        .items
        .as_deref()
        .or(rec.traces.as_deref())
        .or(rec.pairs.as_deref())
        .ok_or_else(|| {
            "`diff_trace_divergence` requires `items` (or `traces`/`pairs`) array of {id?, prompt, ref_completion, cand_completion}"
                .to_string()
        })?;
    let mut items = Vec::with_capacity(raw_items.len());
    for (i, v) in raw_items.iter().enumerate() {
        let obj = v.as_object().ok_or_else(|| {
            format!("`diff_trace_divergence.items[{i}]` must be a JSON object")
        })?;
        let id = obj
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("item_{i}"));
        let prompt = obj
            .get("prompt")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                format!("`diff_trace_divergence.items[{i}]` missing string `prompt`")
            })?;
        let ref_completion = obj
            .get("ref_completion")
            .or_else(|| obj.get("ref"))
            .or_else(|| obj.get("pass_completion"))
            .and_then(Value::as_str)
            .ok_or_else(|| {
                format!("`diff_trace_divergence.items[{i}]` missing string `ref_completion`")
            })?;
        let cand_completion = obj
            .get("cand_completion")
            .or_else(|| obj.get("cand"))
            .or_else(|| obj.get("fail_completion"))
            .and_then(Value::as_str)
            .ok_or_else(|| {
                format!("`diff_trace_divergence.items[{i}]` missing string `cand_completion`")
            })?;
        items.push(TraceDivergenceItem {
            id,
            prompt: prompt.to_string(),
            ref_completion: ref_completion.to_string(),
            cand_completion: cand_completion.to_string(),
        });
    }
    let compare_against = parse_compare_baseline(rec.compare_against.as_deref())?;
    let layers = parse_layers(rec.layers.as_ref())?;
    let opts = DiffTraceDivergenceOptions {
        items,
        compare_against,
        layers,
        top_columns: rec.top_columns.or(Some(16)),
        top_heads: rec.top_heads.or(Some(16)),
        top_channels: rec.top_channels.or(Some(8)),
        top_culprits: rec.top_culprits.or(rec.top_k).unwrap_or(20),
        include_item_dla: rec.include_item_dla.unwrap_or(false),
        workers: rec.workers.unwrap_or(default_workers).max(1),
    };
    let rep = session
        .diff_trace_divergence(&opts)
        .map_err(|e| e.to_string())?;
    serde_json::to_value(&rep).map_err(|e| e.to_string())
}

fn exec_diff_opener_tree(session: &Session, rec: &ProbeRecord) -> Result<Value, String> {
    let (prompts, _) = parse_greedy_prompts_and_stops(rec)?;
    let d = DiffOpenerTreeOptions::default();
    let opts = DiffOpenerTreeOptions {
        prompts,
        depth: rec.depth.unwrap_or(d.depth),
        branch: rec.branch.unwrap_or(d.branch),
        workers: rec.workers.unwrap_or(d.workers),
        flag_prob: rec.flag_prob.unwrap_or(d.flag_prob),
        flag_delta: rec.flag_delta.unwrap_or(d.flag_delta),
        bad_patterns: rec.bad_patterns.clone().unwrap_or_default(),
        sim_bf16: rec.sim_bf16,
    };
    let rep = session.diff_opener_tree(&opts).map_err(|e| e.to_string())?;
    serde_json::to_value(&rep).map_err(|e| e.to_string())
}

fn exec_layer_chaos(session: &Session, rec: &ProbeRecord) -> Result<Value, String> {
    let prompt = rec
        .prompt
        .as_deref()
        .ok_or_else(|| "`layer_chaos_profile` requires `prompt`".to_string())?;
    let opts = LayerChaosOptions {
        prompt: prompt.to_string(),
        start_layer: rec.start_layer,
        end_layer: rec.end_layer,
        start_pos: rec.start_pos,
        end_pos: rec.end_pos,
        include_logit_kl: rec.include_logit_kl.unwrap_or(true),
        max_logit_positions: rec.max_logit_positions.unwrap_or(32),
        sim_bf16: rec.sim_bf16,
        sim_bf16_ref: rec.sim_bf16_ref.unwrap_or(false),
    };
    let rep = session
        .layer_chaos_profile(&opts)
        .map_err(|e| e.to_string())?;
    serde_json::to_value(&rep).map_err(|e| e.to_string())
}

fn exec_scan_ffn_slots(session: &Session, rec: &ProbeRecord) -> Result<Value, String> {
    let raw_traces = rec
        .traces
        .as_deref()
        .or(rec.nullspace_traces.as_deref())
        .or(rec.prompts.as_deref());
    let traces = parse_nullspace_traces(raw_traces, "traces")?;
    let rank_by = match rec.rank_by.as_deref().map(str::trim) {
        None | Some("") => ScanFfnRankBy::AblationMeanKl,
        Some(s) => match s.to_ascii_lowercase().as_str() {
            "ablation_mean_kl" | "mean_kl" | "kl" => ScanFfnRankBy::AblationMeanKl,
            "max_abs_then_rms" | "quiet6" | "max_abs_dz" => ScanFfnRankBy::MaxAbsThenRms,
            "max_impact" => ScanFfnRankBy::MaxImpact,
            "rms_impact" => ScanFfnRankBy::RmsImpact,
            other => {
                return Err(format!(
                    "invalid `scan_ffn_slots.rank_by` `{other}` (expected ablation_mean_kl, max_abs_then_rms, quiet6, max_impact, or rms_impact)"
                ));
            }
        },
    };
    let opts = ScanFfnSlotsOptions {
        layer: rec.layer,
        traces,
        top_k: rec
            .top_k
            .or_else(|| rec.top.map(|t| t as usize))
            .unwrap_or(32),
        eval_ablation_top_n: rec.eval_ablation_top_n.unwrap_or(64),
        include_slots: rec
            .include_slots
            .clone()
            .or_else(|| rec.columns.clone())
            .unwrap_or_default(),
        exclude_slots: rec.exclude_slots.clone().unwrap_or_default(),
        protect_modified_slots: rec.protect_modified_slots.unwrap_or(true),
        zero_ballast: rec.zero_ballast.unwrap_or(true),
        max_ablation_tokens: rec.max_ablation_tokens.unwrap_or(256),
        rank_by,
    };
    let rep = session.scan_ffn_slots(&opts).map_err(|e| e.to_string())?;
    serde_json::to_value(&rep).map_err(|e| e.to_string())
}

fn exec_fit_swiglu(session: &mut Session, rec: &ProbeRecord) -> Result<Value, String> {
    let slot = rec
        .slot
        .or(rec.column)
        .ok_or_else(|| "`fit_swiglu_neuron` requires integer `slot` (or `column`)".to_string())?;
    let pos_prompts = rec
        .pos_prompts
        .clone()
        .ok_or_else(|| "`fit_swiglu_neuron` requires `pos_prompts`".to_string())?;
    let neg_traces = parse_nullspace_traces(
        rec.neg_traces
            .as_deref()
            .or(rec.traces.as_deref())
            .or(rec.nullspace_traces.as_deref()),
        "neg_traces",
    )?;
    let neg_prompts = rec.neg_prompts.clone().unwrap_or_default();
    let token_deltas = parse_token_deltas(rec.token_deltas.as_ref())?;

    let defaults = FitSwigluNeuronOptions::default();
    let opts = FitSwigluNeuronOptions {
        layer: rec.layer,
        slot,
        pos_prompts,
        neg_traces,
        neg_prompts,
        token_deltas,
        pos_tgt: rec.pos_tgt.unwrap_or(defaults.pos_tgt),
        neg_tgt: rec.neg_tgt.unwrap_or(defaults.neg_tgt),
        l2: rec.l2.unwrap_or(defaults.l2),
        neg_weight: rec.neg_weight.unwrap_or(defaults.neg_weight),
        hard_neg_weight: rec.hard_neg_weight.unwrap_or(defaults.hard_neg_weight),
        max_iter: rec.max_iter.unwrap_or(defaults.max_iter),
        w2_ridge: rec.w2_ridge.or(rec.ridge).unwrap_or(defaults.w2_ridge),
        max_w2_norm: rec.max_w2_norm.or(rec.max_column_norm),
        jacobian_samples: rec.jacobian_samples.unwrap_or(defaults.jacobian_samples),
        center_vocab: rec.center_vocab.unwrap_or(defaults.center_vocab),
        zero_ballast: rec.zero_ballast.unwrap_or(defaults.zero_ballast),
        round_weights_bf16: rec
            .round_weights_bf16
            .unwrap_or(defaults.round_weights_bf16),
        focal_pass: rec.focal_pass.unwrap_or(defaults.focal_pass),
        focal_top_k: rec.focal_top_k.unwrap_or(defaults.focal_top_k),
        focal_boost: rec.focal_boost.unwrap_or(defaults.focal_boost),
        dry_run: rec.dry_run.unwrap_or(false),
    };
    let rep = session
        .fit_swiglu_neuron(&opts)
        .map_err(|e| e.to_string())?;
    serde_json::to_value(&rep).map_err(|e| e.to_string())
}

fn parse_token_deltas(raw: Option<&Value>) -> Result<Vec<FitSwigluTokenDelta>, String> {
    let val = raw.ok_or_else(|| {
        "`fit_swiglu_neuron` requires `token_deltas` (object `{tok: delta}` or array)".to_string()
    })?;
    match val {
        Value::Object(map) => {
            let mut out = Vec::with_capacity(map.len());
            for (tok, v) in map {
                let delta = v
                    .as_f64()
                    .ok_or_else(|| format!("`token_deltas.{tok}` must be a finite number"))?
                    as f32;
                let target = if let Ok(id) = tok.parse::<u32>() {
                    DlaTarget::Id(id)
                } else {
                    DlaTarget::Text(tok.clone())
                };
                out.push(FitSwigluTokenDelta { target, delta });
            }
            Ok(out)
        }
        Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for (i, item) in arr.iter().enumerate() {
                let obj = item.as_object().ok_or_else(|| {
                    format!("`token_deltas[{i}]` must be an object {{token, delta}}")
                })?;
                let tok_val = obj.get("token").or_else(|| obj.get("target"));
                let target = parse_target(tok_val, &format!("token_deltas[{i}].token"))?;
                let delta = obj
                    .get("delta")
                    .and_then(Value::as_f64)
                    .ok_or_else(|| format!("`token_deltas[{i}]` missing numeric `delta`"))?
                    as f32;
                out.push(FitSwigluTokenDelta { target, delta });
            }
            Ok(out)
        }
        _ => Err("`token_deltas` must be a JSON object `{tok: delta}` or array".to_string()),
    }
}

fn exec_scale_overlay(session: &mut Session, rec: &ProbeRecord) -> Result<Value, String> {
    let mut layer_scales = std::collections::BTreeMap::new();
    if let Some(ref raw_map) = rec.layer_scales {
        for (k, &v) in raw_map {
            let l = k
                .trim_start_matches('L')
                .trim_start_matches('l')
                .parse::<usize>()
                .map_err(|_| format!("invalid layer key `{k}` in `layer_scales`"))?;
            layer_scales.insert(l, v);
        }
    }
    let scale = rec.scale.or(rec.weight).unwrap_or(1.0);
    let layers = parse_optional_layer_vec(rec.layers.as_ref())?;
    let opts = ScaleOverlayOptions {
        scale,
        layers,
        layer_scales,
        relative_to_ref: rec.relative_to_ref.unwrap_or(true),
        source_snapshot: rec.source_snapshot.clone(),
    };
    let rep = session.scale_overlay(&opts).map_err(|e| e.to_string())?;
    serde_json::to_value(&rep).map_err(|e| e.to_string())
}

fn exec_diff_seq_kl_batch(session: &Session, rec: &ProbeRecord) -> Result<Value, String> {
    let raw_items = rec
        .traces
        .as_deref()
        .or(rec.prompts.as_deref())
        .ok_or_else(|| "`diff_seq_kl_batch` requires `traces` (or `prompts`) array".to_string())?;
    let mut items = Vec::with_capacity(raw_items.len());
    for (i, v) in raw_items.iter().enumerate() {
        if let Some(s) = v.as_str() {
            items.push(SeqKlBatchItem {
                id: format!("t_{i}"),
                prompt: s.to_string(),
                start_pos: rec.start_pos,
                end_pos: rec.end_pos,
            });
        } else if let Some(obj) = v.as_object() {
            let prompt = obj
                .get("prompt")
                .or_else(|| obj.get("text"))
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    format!("`diff_seq_kl_batch.traces[{i}]` missing string `prompt`")
                })?;
            let id = obj
                .get("id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("t_{i}"));
            let start_pos = obj
                .get("start_pos")
                .and_then(Value::as_i64)
                .map(|x| x as isize)
                .or(rec.start_pos);
            let end_pos = obj
                .get("end_pos")
                .and_then(Value::as_i64)
                .map(|x| x as isize)
                .or(rec.end_pos);
            items.push(SeqKlBatchItem {
                id,
                prompt: prompt.to_string(),
                start_pos,
                end_pos,
            });
        } else {
            return Err(format!(
                "`diff_seq_kl_batch.traces[{i}]` must be string or object"
            ));
        }
    }
    let compare_against = parse_compare_baseline(rec.compare_against.as_deref())?;
    let opts = DiffSeqKlBatchOptions {
        items,
        teacher_side: rec.teacher.unwrap_or(SeqKlTeacher::Reference),
        top_k: rec
            .top_k
            .or_else(|| rec.top.map(|t| t as usize))
            .unwrap_or(3),
        top_tokens: rec.top_tokens.unwrap_or(3),
        buckets: rec.buckets.unwrap_or(4),
        include_per_token: rec.include_per_token.unwrap_or(false),
        workers: rec.workers.unwrap_or(2),
        compare_against,
    };
    let rep = session
        .diff_seq_kl_batch(&opts)
        .map_err(|e| e.to_string())?;
    serde_json::to_value(&rep).map_err(|e| e.to_string())
}

fn parse_seq_kl_items(
    raw_items: &[Value],
    def_start: Option<isize>,
    def_end: Option<isize>,
) -> Result<Vec<SeqKlBatchItem>, String> {
    let mut items = Vec::with_capacity(raw_items.len());
    for (i, v) in raw_items.iter().enumerate() {
        if let Some(s) = v.as_str() {
            items.push(SeqKlBatchItem {
                id: format!("t_{i}"),
                prompt: s.to_string(),
                start_pos: def_start,
                end_pos: def_end,
            });
        } else if let Some(obj) = v.as_object() {
            let prompt = obj
                .get("prompt")
                .or_else(|| obj.get("text"))
                .and_then(Value::as_str)
                .ok_or_else(|| format!("trace item [{i}] missing string `prompt`"))?;
            let id = obj
                .get("id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("t_{i}"));
            let start_pos = obj
                .get("start_pos")
                .and_then(Value::as_i64)
                .map(|x| x as isize)
                .or(def_start);
            let end_pos = obj
                .get("end_pos")
                .and_then(Value::as_i64)
                .map(|x| x as isize)
                .or(def_end);
            items.push(SeqKlBatchItem {
                id,
                prompt: prompt.to_string(),
                start_pos,
                end_pos,
            });
        } else {
            return Err(format!("trace item [{i}] must be string or object"));
        }
    }
    Ok(items)
}

fn exec_fit_swiglu_multi(session: &mut Session, rec: &ProbeRecord) -> Result<Value, String> {
    let raw_neurons = rec.neurons_spec.as_deref().ok_or_else(|| {
        "`fit_swiglu_neurons` requires `neurons_spec` (or `slot_specs`) array".to_string()
    })?;
    let mut neurons = Vec::with_capacity(raw_neurons.len());
    for (i, v) in raw_neurons.iter().enumerate() {
        let obj = v
            .as_object()
            .ok_or_else(|| format!("`neurons[{i}]` must be an object"))?;
        let slot: Option<usize> = match obj.get("slot").or_else(|| obj.get("column")) {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if s.eq_ignore_ascii_case("auto") => None,
            Some(v) => Some(
                v.as_u64()
                    .ok_or_else(|| format!("`neurons[{i}].slot` must be integer or \"auto\""))?
                    as usize,
            ),
        };
        let id = obj
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| match slot {
                Some(s) => format!("n_{i}_slot_{s}"),
                None => format!("n_{i}_auto"),
            });
        let pos_prompts: Vec<String> = obj
            .get("pos_prompts")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("`neurons[{i}]` missing string array `pos_prompts`"))?
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect();
        let neg_prompts: Vec<String> = obj
            .get("neg_prompts")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let token_deltas = parse_token_deltas(obj.get("token_deltas"))?;
        neurons.push(SwigluNeuronSpec {
            id,
            slot,
            pos_prompts,
            neg_prompts,
            token_deltas,
            pos_tgt: obj.get("pos_tgt").and_then(Value::as_f64),
            neg_tgt: obj.get("neg_tgt").and_then(Value::as_f64),
            l2: obj.get("l2").and_then(Value::as_f64),
            neg_weight: obj.get("neg_weight").and_then(Value::as_f64),
            hard_neg_weight: obj.get("hard_neg_weight").and_then(Value::as_f64),
            max_iter: obj
                .get("max_iter")
                .and_then(Value::as_u64)
                .map(|x| x as usize),
            w2_ridge: obj.get("w2_ridge").and_then(Value::as_f64),
            max_w2_norm: obj.get("max_w2_norm").and_then(Value::as_f64),
            jacobian_samples: obj
                .get("jacobian_samples")
                .and_then(Value::as_u64)
                .map(|x| x as usize),
            focal_pass: obj.get("focal_pass").and_then(Value::as_bool),
            ridge_v: obj.get("ridge_v").and_then(Value::as_bool),
            exclude_neg_tags: obj
                .get("exclude_neg_tags")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default(),
            exclude_neg_trace_indices: obj
                .get("exclude_neg_trace_indices")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_u64)
                        .map(|x| x as usize)
                        .collect()
                })
                .unwrap_or_default(),
        });
    }
    let raw_neg = rec
        .neg_traces
        .as_deref()
        .or(rec.traces.as_deref())
        .or(rec.nullspace_traces.as_deref());
    let neg_traces = parse_nullspace_traces(raw_neg, "neg_traces")?;
    let neg_trace_tags: Vec<Vec<String>> = raw_neg
        .unwrap_or(&[])
        .iter()
        .map(|v| {
            let mut tags = Vec::new();
            if let Some(o) = v.as_object() {
                if let Some(arr) = o.get("tags").and_then(Value::as_array) {
                    tags.extend(arr.iter().filter_map(Value::as_str).map(str::to_string));
                }
                if let Some(t) = o.get("tag").and_then(Value::as_str) {
                    tags.push(t.to_string());
                }
            }
            tags
        })
        .collect();
    let verify_kl_traces = match rec.verify_kl_traces.as_deref() {
        Some(arr) => parse_seq_kl_items(arr, None, None)?,
        None => Vec::new(),
    };
    let verify_rollout = match rec.verify_rollout.as_ref() {
        Some(Value::Object(obj)) => {
            let prompts: Vec<GreedyPromptSpec> = obj
                .get("prompts")
                .and_then(Value::as_array)
                .ok_or_else(|| "`verify_rollout` requires `prompts` array".to_string())?
                .iter()
                .enumerate()
                .map(|(i, pv)| {
                    if let Some(s) = pv.as_str() {
                        Ok(GreedyPromptSpec {
                            id: format!("vr_{i}"),
                            prompt: s.to_string(),
                        })
                    } else if let Some(po) = pv.as_object() {
                        let p = po
                            .get("prompt")
                            .or_else(|| po.get("text"))
                            .and_then(Value::as_str)
                            .ok_or_else(|| {
                                format!("`verify_rollout.prompts[{i}]` missing `prompt`")
                            })?;
                        let id = po
                            .get("id")
                            .and_then(Value::as_str)
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("vr_{i}"));
                        Ok(GreedyPromptSpec {
                            id,
                            prompt: p.to_string(),
                        })
                    } else {
                        Err(format!(
                            "`verify_rollout.prompts[{i}]` must be string or object"
                        ))
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            let default_start = (obj.get("start_at").is_some()
                || obj.get("start_anchor").is_some())
            .then(|| RolloutStartSpec {
                start_at: obj
                    .get("start_at")
                    .and_then(Value::as_i64)
                    .map(|x| x as isize),
                start_anchor: obj
                    .get("start_anchor")
                    .and_then(Value::as_str)
                    .map(str::to_string),
                anchor_offset_tokens: obj
                    .get("anchor_offset_tokens")
                    .and_then(Value::as_i64)
                    .unwrap_or(0) as isize,
            });
            Some(DiffRolloutOptions {
                prompts,
                default_start,
                max_new_tokens: obj
                    .get("max_new_tokens")
                    .or_else(|| obj.get("max_tokens"))
                    .and_then(Value::as_u64)
                    .unwrap_or(32) as usize,
                include_text: obj
                    .get("include_text")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                sim_bf16: obj.get("sim_bf16").and_then(Value::as_bool),
                ..DiffRolloutOptions::default()
            })
        }
        Some(_) => return Err("`verify_rollout` must be a JSON object".to_string()),
        None => None,
    };

    let d = FitSwigluNeuronsOptions::default();
    let opts = FitSwigluNeuronsOptions {
        layer: rec.layer,
        neurons,
        neg_traces,
        neg_trace_tags,
        pos_tgt: rec.pos_tgt.unwrap_or(d.pos_tgt),
        neg_tgt: rec.neg_tgt.unwrap_or(d.neg_tgt),
        l2: rec.l2.unwrap_or(d.l2),
        neg_weight: rec.neg_weight.unwrap_or(d.neg_weight),
        hard_neg_weight: rec.hard_neg_weight.unwrap_or(d.hard_neg_weight),
        max_iter: rec.max_iter.unwrap_or(d.max_iter),
        w2_ridge: rec.w2_ridge.or(rec.ridge).unwrap_or(d.w2_ridge),
        max_w2_norm: rec.max_w2_norm.or(rec.max_column_norm),
        jacobian_samples: rec.jacobian_samples.unwrap_or(d.jacobian_samples),
        center_vocab: rec.center_vocab.unwrap_or(d.center_vocab),
        zero_ballast: rec.zero_ballast.unwrap_or(d.zero_ballast),
        round_weights_bf16: rec.round_weights_bf16.unwrap_or(d.round_weights_bf16),
        focal_pass: rec.focal_pass.unwrap_or(d.focal_pass),
        focal_top_k: rec.focal_top_k.unwrap_or(d.focal_top_k),
        focal_boost: rec.focal_boost.unwrap_or(d.focal_boost),
        cv_folds: rec.cv_folds.unwrap_or(d.cv_folds),
        auto_l2_grid: rec.auto_l2_grid.clone().unwrap_or_default(),
        ridge_v: rec.ridge_v.unwrap_or(d.ridge_v),
        ridge_v_alpha: rec.ridge_v_alpha.unwrap_or(d.ridge_v_alpha),
        ridge_v_lambda: rec.ridge_v_lambda.unwrap_or(d.ridge_v_lambda),
        check_quant_safety: rec.check_quant_safety.unwrap_or(d.check_quant_safety),
        top_neg_leaks_k: rec.top_neg_leaks_k.unwrap_or(d.top_neg_leaks_k),
        auto_slot_ablation_top_n: rec
            .eval_ablation_top_n
            .unwrap_or(d.auto_slot_ablation_top_n),
        auto_slot_max_ablation_tokens: rec
            .max_ablation_tokens
            .unwrap_or(d.auto_slot_max_ablation_tokens),
        exclude_slots: rec.exclude_slots.clone().unwrap_or_default(),
        protect_modified_slots: rec
            .protect_modified_slots
            .unwrap_or(d.protect_modified_slots),
        capture_workers: rec.workers.unwrap_or(d.capture_workers),
        dry_run: rec.dry_run.unwrap_or(false),
        verify_kl_traces,
        verify_rollout,
    };
    let rep = session
        .fit_swiglu_neurons(&opts)
        .map_err(|e| e.to_string())?;
    serde_json::to_value(&rep).map_err(|e| e.to_string())
}
