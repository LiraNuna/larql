//! Extended batch op dispatch for `larql lql --prompts-jsonl` (keeps `lql_batch.rs` < 800 lines).

use larql_lql::operations::{DiffRolloutOptions, LayerChaosOptions, ScanFfnSlotsOptions};
use larql_lql::Session;
use serde_json::Value;

use super::lql_batch_parse::parse_nullspace_traces;
use super::lql_batch_record::{parse_greedy_prompts_and_stops, ProbeRecord};

pub(super) fn exec_advanced_probe(
    session: &mut Session,
    op: &str,
    rec: &ProbeRecord,
) -> Option<Result<Value, String>> {
    match op {
        "diff_rollout" => Some(exec_diff_rollout(session, rec)),
        "layer_chaos_profile" => Some(exec_layer_chaos(session, rec)),
        "scan_ffn_slots" => Some(exec_scan_ffn_slots(session, rec)),
        _ => None,
    }
}

fn exec_diff_rollout(session: &Session, rec: &ProbeRecord) -> Result<Value, String> {
    let (prompts, stop_tokens) = parse_greedy_prompts_and_stops(rec)?;
    let closure_token = match rec.closure_token.as_deref() {
        Some("") => None,
        Some(s) => Some(s.to_string()),
        None => Some("</think>".to_string()),
    };
    let opts = DiffRolloutOptions {
        prompts,
        max_new_tokens: rec.max_tokens.unwrap_or(64) as usize,
        stop_tokens,
        borderline_margin: rec.borderline_margin.unwrap_or(0.3),
        closure_token,
        include_text: rec.include_text.unwrap_or(true),
    };
    let rep = session.diff_rollout(&opts).map_err(|e| e.to_string())?;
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
    let opts = ScanFfnSlotsOptions {
        layer: rec.layer,
        traces,
        top_k: rec.top_k.or_else(|| rec.top.map(|t| t as usize)).unwrap_or(32),
        eval_ablation_top_n: rec.eval_ablation_top_n.unwrap_or(64),
        include_slots: rec
            .include_slots
            .clone()
            .or_else(|| rec.columns.clone())
            .unwrap_or_default(),
        zero_ballast: rec.zero_ballast.unwrap_or(true),
        max_ablation_tokens: rec.max_ablation_tokens.unwrap_or(256),
    };
    let rep = session.scan_ffn_slots(&opts).map_err(|e| e.to_string())?;
    serde_json::to_value(&rep).map_err(|e| e.to_string())
}
