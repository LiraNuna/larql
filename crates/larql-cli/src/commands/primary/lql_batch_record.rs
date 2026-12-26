//! JSONL probe record schema for `larql lql --prompts-jsonl`.

use larql_lql::operations::{
    AttnKeySpan, AttnSpanProbeSpec, BlendComponent, CompareBaseline, ConditionalDlaSpec,
    FrozenCompareAgainst, FrozenSpec, GreedyPromptSpec, GreedyStopToken, OverlayTargetSpec,
    SeqKlTeacher, ThresholdOp,
};
use serde::{Deserialize, Deserializer};
use serde_json::Value;

pub(super) use super::lql_batch_overlay::parse_resume_dla_spec;
use super::lql_batch_parse::{parse_layers, parse_optional_layer_vec};

/// Deserialize a field that may be omitted (`None`) OR explicitly present as JSON `null`
/// (`Some(Value::Null)`), unlike standard `Option<Value>` which collapses `null` into `None`.
fn deserialize_present_value<'de, D>(de: D) -> Result<Option<Value>, D::Error>
where
    D: Deserializer<'de>,
{
    Value::deserialize(de).map(Some)
}

#[derive(Debug, Deserialize)]
pub(super) struct ProbeRecord {
    #[serde(default)]
    pub(super) id: Option<String>,
    #[serde(default)]
    pub(super) op: Option<String>,
    #[serde(default)]
    pub(super) prompt: Option<String>,
    #[serde(default)]
    pub(super) path: Option<String>,
    #[serde(
        default,
        alias = "overlay_a",
        alias = "base",
        alias = "candidate",
        alias = "primary"
    )]
    pub(super) path_a: Option<String>,
    #[serde(
        default,
        alias = "overlay_b",
        alias = "donor",
        alias = "protect",
        alias = "protected"
    )]
    pub(super) path_b: Option<String>,
    #[serde(default)]
    pub(super) weight: Option<f64>,
    #[serde(default)]
    pub(super) only_destructive: Option<bool>,
    #[serde(default)]
    pub(super) add_protected: Option<bool>,
    #[serde(default)]
    pub(super) output: Option<String>,
    #[serde(default, alias = "source_checkpoint")]
    pub(super) base_checkpoint: Option<String>,
    #[serde(default)]
    pub(super) overwrite: Option<bool>,
    #[serde(default)]
    pub(super) scale: Option<f64>,
    #[serde(default)]
    pub(super) statement: Option<String>,
    #[serde(default, rename = "for", alias = "target_a")]
    pub(super) for_target: Option<Value>,
    #[serde(default, rename = "vs", alias = "target_b")]
    pub(super) vs_target: Option<Value>,
    #[serde(default)]
    pub(super) layers: Option<Value>,
    #[serde(default, alias = "top_neurons")]
    pub(super) top_columns: Option<u32>,
    #[serde(default)]
    pub(super) top_heads: Option<u32>,
    #[serde(default)]
    pub(super) top_channels: Option<u32>,
    #[serde(default)]
    pub(super) top: Option<u32>,
    #[serde(default, alias = "max_new_tokens")]
    pub(super) max_tokens: Option<u32>,
    #[serde(default)]
    pub(super) prompts: Option<Vec<Value>>,
    #[serde(default, alias = "stop")]
    pub(super) stop_tokens: Option<Vec<Value>>,
    #[serde(default)]
    pub(super) targets: Option<Vec<OverlayTargetSpec>>,
    #[serde(default)]
    pub(super) layer: Option<usize>,
    #[serde(default, alias = "neuron")]
    pub(super) column: Option<usize>,
    #[serde(default, alias = "neurons")]
    pub(super) columns: Option<Vec<usize>>,
    #[serde(default)]
    pub(super) head: Option<usize>,
    #[serde(default)]
    pub(super) heads: Option<Value>,
    #[serde(default, alias = "w2_columns")]
    pub(super) ffn_columns: Option<Value>,
    #[serde(default)]
    pub(super) matrix: Option<String>,
    #[serde(default)]
    pub(super) channel: Option<usize>,
    #[serde(default)]
    pub(super) channels: Option<Vec<usize>>,
    #[serde(default)]
    pub(super) tensor: Option<String>,
    #[serde(default, alias = "overlays", alias = "components")]
    pub(super) sources: Option<Vec<BlendComponent>>,
    #[serde(default)]
    pub(super) pairs: Option<Vec<Value>>,
    #[serde(default)]
    pub(super) positions: Option<Vec<isize>>,
    #[serde(default, alias = "query_pos")]
    pub(super) position: Option<isize>,
    #[serde(default, alias = "top_positions")]
    pub(super) top_k: Option<usize>,
    #[serde(default)]
    pub(super) granularity: Option<String>,
    #[serde(default, alias = "target_prompts")]
    pub(super) target_probes: Option<Vec<Value>>,
    #[serde(default)]
    pub(super) target_groups: Option<Value>,
    #[serde(default)]
    pub(super) contrast_prompts: Option<Vec<Value>>,
    #[serde(default)]
    pub(super) save_protected_stats: Option<String>,
    #[serde(default)]
    pub(super) protected_stats_path: Option<String>,
    #[serde(default)]
    pub(super) protected_probes: Option<Vec<Value>>,
    #[serde(default)]
    pub(super) max_heads: Option<usize>,
    #[serde(default)]
    pub(super) collision_penalty: Option<f32>,
    #[serde(default)]
    pub(super) min_target_score: Option<f32>,
    #[serde(default)]
    pub(super) use_absolute: Option<bool>,
    #[serde(default, alias = "mask_out")]
    pub(super) head_mask_out: Option<String>,
    #[serde(default)]
    pub(super) continuous_weights: Option<bool>,
    #[serde(default)]
    pub(super) start_pos: Option<isize>,
    #[serde(default)]
    pub(super) end_pos: Option<isize>,
    #[serde(default, alias = "teacher_side")]
    pub(super) teacher: Option<SeqKlTeacher>,
    #[serde(default)]
    pub(super) top_tokens: Option<usize>,
    #[serde(default)]
    pub(super) buckets: Option<usize>,
    #[serde(default)]
    pub(super) include_per_token: Option<bool>,
    #[serde(default)]
    pub(super) ridge: Option<f64>,
    #[serde(default)]
    pub(super) protected_ridge: Option<f64>,
    #[serde(default)]
    pub(super) ffn_weight: Option<Value>,
    #[serde(default)]
    pub(super) ffn_ridge: Option<f64>,
    #[serde(default)]
    pub(super) max_delta_norm: Option<f64>,
    #[serde(default)]
    pub(super) max_attn_norm: Option<f64>,
    #[serde(default)]
    pub(super) max_ffn_norm: Option<f64>,
    #[serde(default)]
    pub(super) max_column_norm: Option<f64>,
    #[serde(default, alias = "diagonal_ffn_nullspace", alias = "ffn_sniper_metric")]
    pub(super) ffn_diagonal_nullspace: Option<bool>,
    #[serde(default)]
    pub(super) steps: Option<usize>,
    #[serde(default)]
    pub(super) tol: Option<f32>,
    #[serde(default)]
    pub(super) zero_ballast: Option<bool>,
    #[serde(default)]
    pub(super) dry_run: Option<bool>,
    #[serde(default)]
    pub(super) probes: Option<Vec<Value>>,
    #[serde(default, alias = "protected_traces")]
    pub(super) traces: Option<Vec<Value>>,
    #[serde(default)]
    pub(super) near_flip_threshold: Option<f32>,
    #[serde(default)]
    pub(super) modules: Option<Vec<String>>,
    #[serde(default)]
    pub(super) rel_lam: Option<f64>,
    #[serde(default)]
    pub(super) apply_to_overlay: Option<bool>,
    #[serde(default)]
    pub(super) projector_out: Option<String>,
    #[serde(default)]
    pub(super) nullspace_traces: Option<Vec<Value>>,
    #[serde(default, alias = "token_weights")]
    pub(super) nullspace_token_weights: Option<Value>,
    #[serde(default)]
    pub(super) nullspace_rel_lam: Option<f64>,
    #[serde(default, alias = "block_diagonal")]
    pub(super) nullspace_block_diagonal: Option<bool>,
    #[serde(default, alias = "projectors", alias = "projector_in")]
    pub(super) projector_path: Option<String>,
    #[serde(default)]
    pub(super) save_projector_path: Option<String>,
    #[serde(default)]
    pub(super) diff_ref: Option<bool>,
    #[serde(default, alias = "snapshot")]
    pub(super) name: Option<String>,
    #[serde(default, alias = "delta")]
    pub(super) delta_file: Option<String>,
    #[serde(default)]
    pub(super) borderline_margin: Option<f32>,
    #[serde(default)]
    pub(super) closure_token: Option<String>,
    #[serde(default)]
    pub(super) include_text: Option<bool>,
    #[serde(default)]
    pub(super) start_layer: Option<usize>,
    #[serde(default)]
    pub(super) end_layer: Option<usize>,
    #[serde(default)]
    pub(super) include_logit_kl: Option<bool>,
    #[serde(default)]
    pub(super) max_logit_positions: Option<usize>,
    #[serde(default)]
    pub(super) eval_ablation_top_n: Option<usize>,
    #[serde(default, alias = "slots")]
    pub(super) include_slots: Option<Vec<usize>>,
    #[serde(default)]
    pub(super) exclude_slots: Option<Vec<usize>>,
    #[serde(default)]
    pub(super) protect_modified_slots: Option<bool>,
    #[serde(default)]
    pub(super) max_ablation_tokens: Option<usize>,
    #[serde(default)]
    pub(super) slot: Option<usize>,
    #[serde(default)]
    pub(super) pos_prompts: Option<Vec<String>>,
    #[serde(default)]
    pub(super) neg_prompts: Option<Vec<String>>,
    #[serde(default)]
    pub(super) neg_traces: Option<Vec<Value>>,
    #[serde(default)]
    pub(super) token_deltas: Option<Value>,
    #[serde(default)]
    pub(super) pos_tgt: Option<f64>,
    #[serde(default)]
    pub(super) neg_tgt: Option<f64>,
    #[serde(default)]
    pub(super) l2: Option<f64>,
    #[serde(default)]
    pub(super) neg_weight: Option<f64>,
    #[serde(default)]
    pub(super) hard_neg_weight: Option<f64>,
    #[serde(default)]
    pub(super) max_iter: Option<usize>,
    #[serde(default)]
    pub(super) w2_ridge: Option<f64>,
    #[serde(default)]
    pub(super) max_w2_norm: Option<f64>,
    #[serde(default)]
    pub(super) jacobian_samples: Option<usize>,
    #[serde(default)]
    pub(super) center_vocab: Option<bool>,
    #[serde(default)]
    pub(super) start_at: Option<isize>,
    #[serde(default)]
    pub(super) start_anchor: Option<String>,
    #[serde(default)]
    pub(super) anchor_offset_tokens: Option<isize>,
    #[serde(default)]
    pub(super) anchors: Option<Vec<Value>>,
    #[serde(default)]
    pub(super) ref_self_chaos: Option<bool>,
    #[serde(default)]
    pub(super) low_margin_threshold: Option<f32>,
    #[serde(default)]
    pub(super) sim_bf16: Option<bool>,
    #[serde(default)]
    pub(super) sim_bf16_ref: Option<bool>,
    #[serde(default)]
    pub(super) layer_scales: Option<std::collections::BTreeMap<String, f64>>,
    #[serde(default)]
    pub(super) relative_to_ref: Option<bool>,
    #[serde(default, alias = "from_snapshot")]
    pub(super) source_snapshot: Option<String>,
    #[serde(default)]
    pub(super) workers: Option<usize>,
    #[serde(default, alias = "slot_specs")]
    pub(super) neurons_spec: Option<Vec<Value>>,
    #[serde(default)]
    pub(super) verify_kl_traces: Option<Vec<Value>>,
    #[serde(default)]
    pub(super) verify_rollout: Option<Value>,
    #[serde(default)]
    pub(super) round_weights_bf16: Option<bool>,
    #[serde(default)]
    pub(super) focal_pass: Option<bool>,
    #[serde(default)]
    pub(super) focal_top_k: Option<usize>,
    #[serde(default)]
    pub(super) focal_boost: Option<f64>,
    #[serde(default)]
    pub(super) top_neg_leaks_k: Option<usize>,
    #[serde(default)]
    pub(super) cv_folds: Option<usize>,
    #[serde(default)]
    pub(super) auto_l2_grid: Option<Vec<f64>>,
    #[serde(default)]
    pub(super) ridge_v: Option<bool>,
    #[serde(default)]
    pub(super) ridge_v_alpha: Option<f64>,
    #[serde(default)]
    pub(super) ridge_v_lambda: Option<f64>,
    #[serde(default)]
    pub(super) check_quant_safety: Option<bool>,
    #[serde(default)]
    pub(super) depth: Option<usize>,
    #[serde(default)]
    pub(super) branch: Option<usize>,
    #[serde(default)]
    pub(super) flag_prob: Option<f32>,
    #[serde(default)]
    pub(super) flag_delta: Option<f32>,
    #[serde(default)]
    pub(super) bad_patterns: Option<Vec<String>>,
    #[serde(default)]
    pub(super) dla_if: Option<Value>,
    #[serde(default)]
    pub(super) assert_frozen: Option<Value>,
    #[serde(default)]
    pub(super) spans: Option<Vec<Value>>,
    #[serde(default, alias = "attn_probe")]
    pub(super) attn_spans: Option<Value>,
    #[serde(default)]
    pub(super) default_mode: Option<Value>,
    #[serde(default)]
    pub(super) default_t: Option<f64>,
    #[serde(default)]
    pub(super) rules: Option<Value>,
    #[serde(default, deserialize_with = "deserialize_present_value")]
    pub(super) ballast_rel: Option<Value>,
    #[serde(default)]
    pub(super) ballast_abs: Option<f64>,
    #[serde(default)]
    pub(super) freeze_slices: Option<Vec<String>>,
    #[serde(default)]
    pub(super) freeze_heads: Option<Vec<(usize, usize)>>,
    #[serde(default)]
    pub(super) freeze_kv_groups: Option<Vec<(usize, usize)>>,
    #[serde(default)]
    pub(super) slerp_spec: Option<Value>,
    #[serde(default)]
    pub(super) anchor: Option<String>,
    #[serde(default, alias = "patches")]
    pub(super) slot_patches: Option<Value>,
    #[serde(default)]
    pub(super) patch_file: Option<String>,
    #[serde(default)]
    pub(super) pin_ballast: Option<bool>,
    #[serde(default)]
    pub(super) resume_dla_if: Option<Value>,
    #[serde(default, alias = "against")]
    pub(super) compare_against: Option<String>,
    #[serde(default, alias = "parent", alias = "parent_overlay")]
    pub(super) base_overlay: Option<String>,
    #[serde(default)]
    pub(super) rank_by: Option<String>,
    #[serde(default)]
    pub(super) dla_at_first_divergence: Option<bool>,
    #[serde(default)]
    pub(super) dla_top_k_flips: Option<usize>,
    #[serde(default)]
    pub(super) include_item_dla: Option<bool>,
    #[serde(default)]
    pub(super) top_culprits: Option<usize>,
    #[serde(default)]
    pub(super) items: Option<Vec<Value>>,
    #[serde(default)]
    pub(super) emit_delta_vs_resume: Option<bool>,
}

pub(super) fn parse_compare_baseline(raw: Option<&str>) -> Result<CompareBaseline, String> {
    match raw.map(str::trim) {
        None | Some("") => Ok(CompareBaseline::Ref),
        Some(s) => match s.to_ascii_lowercase().as_str() {
            "ref" | "reference" => Ok(CompareBaseline::Ref),
            "resume_ref" | "resume" => Ok(CompareBaseline::ResumeRef),
            "base" | "raw_base" => Ok(CompareBaseline::Base),
            other => Err(format!(
                "invalid `compare_against` `{other}` (expected ref, resume_ref, or base)"
            )),
        },
    }
}

pub(super) fn parse_attn_probe_spec(
    rec: &ProbeRecord,
) -> Result<Option<AttnSpanProbeSpec>, String> {
    let Some(ref raw) = rec.attn_spans else {
        return Ok(None);
    };
    if raw.is_null() {
        return Ok(None);
    }
    let obj = raw
        .as_object()
        .ok_or_else(|| "`attn_spans` must be a JSON object".to_string())?;
    let layer =
        obj.get("layer")
            .and_then(Value::as_u64)
            .ok_or_else(|| "`attn_spans` requires integer `layer`".to_string())? as usize;
    let heads = match obj.get("heads") {
        None | Some(Value::Null) => None,
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for (i, item) in arr.iter().enumerate() {
                let h = item
                    .as_u64()
                    .ok_or_else(|| format!("`attn_spans.heads[{i}]` must be an integer"))?
                    as usize;
                out.push(h);
            }
            Some(out)
        }
        Some(Value::Number(n)) => Some(vec![n
            .as_u64()
            .ok_or_else(|| "`attn_spans.heads` must be a non-negative integer".to_string())?
            as usize]),
        Some(_) => return Err("`attn_spans.heads` must be an array of integers".to_string()),
    };
    let top_k = match obj.get("top_k") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_u64()
                .ok_or_else(|| "`attn_spans.top_k` must be a positive integer".to_string())?
                as usize,
        ),
    };
    let spans = match obj.get("spans") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(arr)) => parse_attn_spans(Some(arr))?,
        Some(_) => return Err("`attn_spans.spans` must be an array of span objects".to_string()),
    };
    Ok(Some(AttnSpanProbeSpec {
        layer,
        heads,
        top_k,
        spans,
    }))
}

pub(super) fn parse_attn_spans(val: Option<&[Value]>) -> Result<Vec<AttnKeySpan>, String> {
    let Some(items) = val else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let obj = item
            .as_object()
            .ok_or_else(|| format!("`spans[{i}]` must be an object with `name`, `start`, `end`"))?;
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("`spans[{i}]` missing string `name`"))?
            .to_string();
        let start = obj
            .get("start")
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("`spans[{i}]` missing integer `start`"))?
            as usize;
        let end =
            obj.get("end")
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("`spans[{i}]` missing integer `end`"))? as usize;
        out.push(AttnKeySpan { name, start, end });
    }
    Ok(out)
}

pub(super) fn parse_frozen_spec(raw: &Value) -> Result<FrozenSpec, String> {
    let obj = raw
        .as_object()
        .ok_or_else(|| "`assert_frozen` must be a JSON object".to_string())?;
    let layers = parse_optional_layer_vec(obj.get("layers"))?.unwrap_or_default();
    let attn_layers = parse_optional_layer_vec(obj.get("attn_layers"))?.unwrap_or_default();
    let ffn_layers = parse_optional_layer_vec(obj.get("ffn_layers"))?.unwrap_or_default();
    let embeddings = obj
        .get("embeddings")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let norms = obj.get("norms").and_then(Value::as_bool).unwrap_or(false);
    let short_conv = obj
        .get("short_conv")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let ballast = obj.get("ballast").and_then(Value::as_bool).unwrap_or(false);
    let tol = match obj.get("tol") {
        None | Some(Value::Null) => 0.0,
        Some(v) => {
            let t = v
                .as_f64()
                .ok_or_else(|| "`assert_frozen.tol` must be a non-negative number".to_string())?;
            if !t.is_finite() || t < 0.0 {
                return Err("`assert_frozen.tol` must be finite and non-negative".to_string());
            }
            t
        }
    };
    let parse_unit_pairs = |key: &str, kind: char| -> Result<Vec<(usize, usize)>, String> {
        let Some(val) = obj.get(key) else {
            return Ok(Vec::new());
        };
        if val.is_null() {
            return Ok(Vec::new());
        }
        let arr = val
            .as_array()
            .ok_or_else(|| format!("`assert_frozen.{key}` must be an array"))?;
        let mut out = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            if let Some(pair) = item.as_array() {
                if pair.len() != 2 {
                    return Err(format!(
                        "`assert_frozen.{key}[{i}]` must be [layer, unit] or \"L<l>.{}<u>\"",
                        if kind == 'H' { "H" } else { "KV" }
                    ));
                }
                let l = pair[0]
                    .as_u64()
                    .ok_or_else(|| format!("`assert_frozen.{key}[{i}][0]` must be integer"))?
                    as usize;
                let u = pair[1]
                    .as_u64()
                    .ok_or_else(|| format!("`assert_frozen.{key}[{i}][1]` must be integer"))?
                    as usize;
                out.push((l, u));
            } else if let Some(s) = item.as_str() {
                let Some((lhs, rhs)) = s.trim().split_once('.') else {
                    return Err(format!("invalid `assert_frozen.{key}[{i}]`: `{s}`"));
                };
                let l: usize = lhs
                    .strip_prefix('L')
                    .or_else(|| lhs.strip_prefix('l'))
                    .unwrap_or(lhs)
                    .parse()
                    .map_err(|_| format!("invalid layer in `assert_frozen.{key}[{i}]`: `{s}`"))?;
                let u_str = if kind == 'H' {
                    rhs.strip_prefix('H')
                        .or_else(|| rhs.strip_prefix('h'))
                        .unwrap_or(rhs)
                } else {
                    rhs.strip_prefix("KV")
                        .or_else(|| rhs.strip_prefix("kv"))
                        .or_else(|| rhs.strip_prefix('K'))
                        .or_else(|| rhs.strip_prefix('k'))
                        .unwrap_or(rhs)
                };
                let u: usize = u_str
                    .parse()
                    .map_err(|_| format!("invalid unit in `assert_frozen.{key}[{i}]`: `{s}`"))?;
                out.push((l, u));
            } else {
                return Err(format!(
                    "`assert_frozen.{key}[{i}]` must be [layer, unit] or string"
                ));
            }
        }
        Ok(out)
    };
    let heads = parse_unit_pairs("heads", 'H')?;
    let kv_groups = parse_unit_pairs("kv_groups", 'K')?;
    let tensors: Vec<String> = match obj.get("tensors") {
        None | Some(Value::Null) => Vec::new(),
        Some(v) => v
            .as_array()
            .ok_or_else(|| "`assert_frozen.tensors` must be an array of strings".to_string())?
            .iter()
            .enumerate()
            .map(|(i, x)| {
                x.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| format!("`assert_frozen.tensors[{i}]` must be a string"))
            })
            .collect::<Result<Vec<_>, _>>()?,
    };
    let against = match obj.get("against").or_else(|| obj.get("compare_against")) {
        None | Some(Value::Null) => FrozenCompareAgainst::Base,
        Some(v) => {
            let s = v.as_str().ok_or_else(|| {
                "`assert_frozen.against` must be a string (base, resume_ref, or ref)".to_string()
            })?;
            match s.trim().to_ascii_lowercase().as_str() {
                "base" | "raw_base" => FrozenCompareAgainst::Base,
                "resume_ref" | "resume" => FrozenCompareAgainst::ResumeRef,
                "ref" | "reference" => FrozenCompareAgainst::Ref,
                other => {
                    return Err(format!(
                        "invalid `assert_frozen.against` `{other}` (expected base, resume_ref, or ref)"
                    ));
                }
            }
        }
    };
    Ok(FrozenSpec {
        layers,
        embeddings,
        norms,
        short_conv,
        attn_layers,
        ffn_layers,
        heads,
        kv_groups,
        tensors,
        ballast,
        tol,
        against,
    })
}

pub(super) fn parse_conditional_dla(
    rec: &ProbeRecord,
) -> Result<Option<ConditionalDlaSpec>, String> {
    let Some(ref raw) = rec.dla_if else {
        return Ok(None);
    };
    if raw.is_null() {
        return Ok(None);
    }
    let obj = raw
        .as_object()
        .ok_or_else(|| "`dla_if` must be a JSON object".to_string())?;
    let op_str = obj
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| "`dla_if` requires string `op` (<, <=, >, >=, lt, le, gt, ge, outside_band, outside_base_band)".to_string())?;
    let op = match op_str.to_ascii_lowercase().as_str() {
        "<" | "lt" => ThresholdOp::Lt,
        "<=" | "le" | "lte" => ThresholdOp::Le,
        ">" | "gt" => ThresholdOp::Gt,
        ">=" | "ge" | "gte" => ThresholdOp::Ge,
        "outside_band" | "outside" => ThresholdOp::OutsideBand,
        "outside_base_band" | "outside_base" => ThresholdOp::OutsideBaseBand,
        other => {
            return Err(format!(
                "invalid `dla_if.op` `{other}` (expected <, <=, >, >=, lt, le, gt, ge, outside_band, or outside_base_band)"
            ));
        }
    };
    let threshold = match obj.get("threshold").or_else(|| obj.get("ref")) {
        Some(v) => {
            let f = v
                .as_f64()
                .ok_or_else(|| "`dla_if.threshold` must be a finite number".to_string())?;
            if !f.is_finite() {
                return Err("`dla_if.threshold` must be finite".to_string());
            }
            f
        }
        None if op == ThresholdOp::OutsideBaseBand => 0.0,
        None => return Err("`dla_if` requires numeric `threshold`".to_string()),
    };
    let band_tol = match obj.get("band_tol").or_else(|| obj.get("tol")) {
        Some(v) if !v.is_null() => {
            let t = v.as_f64().ok_or_else(|| {
                "`dla_if.band_tol` must be a non-negative finite number".to_string()
            })?;
            if !t.is_finite() || t < 0.0 {
                return Err("`dla_if.band_tol` must be a non-negative finite number".to_string());
            }
            Some(t)
        }
        _ if matches!(op, ThresholdOp::OutsideBand | ThresholdOp::OutsideBaseBand) => {
            return Err(
                "`dla_if` with `outside_band`/`outside_base_band` requires non-negative `band_tol`"
                    .to_string(),
            );
        }
        _ => None,
    };
    let layers = parse_layers(obj.get("layers").or(rec.layers.as_ref()))?;
    let parse_opt_u32 =
        |key: &str, alias: Option<&str>, fallback: Option<u32>| -> Result<Option<u32>, String> {
            let v = obj.get(key).or_else(|| alias.and_then(|a| obj.get(a)));
            match v {
                None | Some(Value::Null) => Ok(fallback),
                Some(val) => {
                    let n = val
                        .as_u64()
                        .ok_or_else(|| format!("`dla_if.{key}` must be a positive integer"))?;
                    let n =
                        u32::try_from(n).map_err(|_| format!("`dla_if.{key}` overflows u32"))?;
                    Ok(Some(n))
                }
            }
        };
    let top_columns = parse_opt_u32("top_columns", Some("top_neurons"), rec.top_columns)?;
    let top_heads = parse_opt_u32("top_heads", None, rec.top_heads)?;
    let top_channels = parse_opt_u32("top_channels", None, rec.top_channels)?;
    Ok(Some(ConditionalDlaSpec {
        op,
        threshold,
        band_tol,
        layers,
        top_columns,
        top_heads,
        top_channels,
    }))
}

pub(super) fn parse_greedy_prompts_and_stops(
    rec: &ProbeRecord,
) -> Result<(Vec<GreedyPromptSpec>, Vec<GreedyStopToken>), String> {
    let specs: Vec<GreedyPromptSpec> = if let Some(ref arr) = rec.prompts {
        arr.iter()
            .enumerate()
            .map(|(i, v)| {
                if let Some(s) = v.as_str() {
                    Ok(GreedyPromptSpec {
                        id: format!("p_{i}"),
                        prompt: s.to_string(),
                    })
                } else if let Some(o) = v.as_object() {
                    let p = o
                        .get("prompt")
                        .or_else(|| o.get("text"))
                        .and_then(Value::as_str)
                        .ok_or_else(|| format!("`prompts[{i}]` missing string `prompt`"))?;
                    let id = o
                        .get("id")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("p_{i}"));
                    Ok(GreedyPromptSpec {
                        id,
                        prompt: p.to_string(),
                    })
                } else {
                    Err(format!("`prompts[{i}]` must be string or {{id, prompt}}"))
                }
            })
            .collect::<Result<Vec<_>, _>>()?
    } else if let Some(ref p) = rec.prompt {
        vec![GreedyPromptSpec {
            id: rec.id.clone().unwrap_or_else(|| "p_0".into()),
            prompt: p.clone(),
        }]
    } else {
        return Err("`generate_greedy` requires `prompts` or `prompt`".to_string());
    };
    let stops: Vec<GreedyStopToken> = rec
        .stop_tokens
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .enumerate()
        .map(|(i, v)| {
            if let Some(id) = v.as_u64() {
                Ok(GreedyStopToken::Id(id as u32))
            } else if let Some(s) = v.as_str() {
                Ok(GreedyStopToken::Text(s.to_string()))
            } else {
                Err(format!("`stop_tokens[{i}]` must be integer ID or string"))
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((specs, stops))
}
