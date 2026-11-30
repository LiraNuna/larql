//! JSONL probe record schema for `larql lql --prompts-jsonl`.

use larql_lql::operations::{
    BlendComponent, GreedyPromptSpec, GreedyStopToken, OverlayTargetSpec, SeqKlTeacher,
};
use serde::Deserialize;
use serde_json::Value;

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
    #[serde(default, alias = "overlay_a", alias = "base", alias = "candidate")]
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
