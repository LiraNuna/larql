//! Structured JSONL batch probe runner for `larql lql --prompts-jsonl <file>`.
//!
//! Executes an optional setup LQL script (e.g. `USE "base.vindex3"; OVERLAY SAFETENSORS "cand";`
//! or `LOAD SOFT_PROMPT "sp16.pt";`) and then streams raw prompts directly into typed `Session`
//! methods (`dla`, `diff_dla`, `predict`, `generate`) with zero shell or LQL string escaping.

use std::io::Write;
use std::path::Path;

use larql_lql::ast::OverlayKind;
use larql_lql::operations::{
    CausalGranularity, OrthogonalGranularity, SeqKlTeacher, SolveHeadDeltaOptions,
};
use larql_lql::{run_batch_json_in, Session, EXIT_ERROR, EXIT_OK};
use serde_json::{json, Value};

use super::lql_batch_parse::{
    extract_overlay_targets, parse_audit_probes, parse_audit_traces, parse_head_mask_probes,
    parse_layers, parse_nullspace_options, parse_nullspace_traces, parse_optional_layer_vec,
    parse_optional_usize_vec, parse_pairs, parse_profile_snr_options, parse_solve_ffn_columns,
    parse_solve_heads, parse_solve_protected, parse_solve_targets, parse_target,
    parse_token_weight_rules,
};
use super::lql_batch_plan::{execute_planned_items, parse_jsonl_items};
use super::lql_batch_record::{
    parse_attn_probe_spec, parse_attn_spans, parse_conditional_dla, parse_frozen_spec,
    parse_greedy_prompts_and_stops, ProbeRecord,
};

pub fn run_prompts_jsonl(
    session: &mut Session,
    setup_statement: Option<&str>,
    prompts_path: &Path,
    default_head_mask_out: Option<&Path>,
    default_projector_out: Option<&Path>,
    stream_jsonl: bool,
    workers: usize,
) -> i32 {
    let mut setup_results = Vec::new();
    if let Some(stmt) = setup_statement.map(str::trim).filter(|s| !s.is_empty()) {
        let setup = run_batch_json_in(session, stmt);
        setup_results = setup.results;
        if setup.errors > 0 || setup.contract_violations > 0 {
            let doc = json!({
                "ok": false,
                "errors": setup.errors,
                "contract_violations": setup.contract_violations,
                "setup": setup_results,
                "probes": [],
            });
            println!("{}", serde_json::to_string_pretty(&doc).unwrap());
            return if setup.errors > 0 {
                EXIT_ERROR
            } else {
                larql_lql::EXIT_CONTRACT_VIOLATED
            };
        }
    }

    let text = match std::fs::read_to_string(prompts_path) {
        Ok(t) => t,
        Err(e) => {
            let doc = json!({
                "ok": false,
                "errors": 1,
                "error": format!("read --prompts-jsonl {}: {e}", prompts_path.display()),
                "setup": setup_results,
                "probes": [],
            });
            println!("{}", serde_json::to_string_pretty(&doc).unwrap());
            return EXIT_ERROR;
        }
    };

    let items = parse_jsonl_items(&text);
    let total = items.len();
    let (probes, errors) = execute_planned_items(
        session,
        items,
        default_head_mask_out,
        default_projector_out,
        stream_jsonl,
        workers,
    );

    if stream_jsonl {
        let summary = json!({
            "_summary": true,
            "ok": errors == 0,
            "errors": errors,
            "total": total,
        });
        println!("{}", serde_json::to_string(&summary).unwrap());
        let _ = std::io::stdout().flush();
    } else {
        let doc = json!({
            "ok": errors == 0,
            "errors": errors,
            "setup": setup_results,
            "probes": probes,
        });
        println!("{}", serde_json::to_string_pretty(&doc).unwrap());
    }
    if errors > 0 {
        EXIT_ERROR
    } else {
        EXIT_OK
    }
}

pub(super) fn exec_probe(
    session: &mut Session,
    op: &str,
    rec: &ProbeRecord,
    default_head_mask_out: Option<&Path>,
    default_projector_out: Option<&Path>,
) -> Result<Value, String> {
    match op {
        "overlay_safetensors" => {
            let path = rec
                .path
                .as_deref()
                .ok_or_else(|| "overlay_safetensors requires `path`".to_string())?;
            let summary = session
                .apply_external_overlay(&OverlayKind::Safetensors {
                    path: path.to_string(),
                })
                .map_err(|e| e.to_string())?;
            let mut val = serde_json::to_value(&summary).map_err(|e| e.to_string())?;
            if let Some(ref raw_af) = rec.assert_frozen {
                let spec = parse_frozen_spec(raw_af)?;
                let rep = session.assert_frozen(&spec).map_err(|e| e.to_string())?;
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("frozen_ok".to_string(), json!(rep.ok));
                    obj.insert(
                        "frozen_violations".to_string(),
                        serde_json::to_value(&rep.violations).map_err(|e| e.to_string())?,
                    );
                }
            }
            Ok(val)
        }
        "overlay_lora" => {
            let path = rec
                .path
                .as_deref()
                .ok_or_else(|| "overlay_lora requires `path`".to_string())?;
            let summary = session
                .apply_external_overlay(&OverlayKind::Lora {
                    path: path.to_string(),
                    scale: rec.scale,
                })
                .map_err(|e| e.to_string())?;
            let mut val = serde_json::to_value(&summary).map_err(|e| e.to_string())?;
            if let Some(ref raw_af) = rec.assert_frozen {
                let spec = parse_frozen_spec(raw_af)?;
                let rep = session.assert_frozen(&spec).map_err(|e| e.to_string())?;
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("frozen_ok".to_string(), json!(rep.ok));
                    obj.insert(
                        "frozen_violations".to_string(),
                        serde_json::to_value(&rep.violations).map_err(|e| e.to_string())?,
                    );
                }
            }
            Ok(val)
        }
        "assert_frozen" => {
            let raw_af = rec.assert_frozen.as_ref().ok_or_else(|| {
                "`assert_frozen` requires `assert_frozen` spec object".to_string()
            })?;
            let spec = parse_frozen_spec(raw_af)?;
            let rep = session.assert_frozen(&spec).map_err(|e| e.to_string())?;
            serde_json::to_value(&rep).map_err(|e| e.to_string())
        }
        "overlay_clear" => {
            session
                .apply_external_overlay(&OverlayKind::Clear)
                .map_err(|e| e.to_string())?;
            Ok(json!({ "cleared": true }))
        }
        "load_soft_prompt" => {
            let path = rec
                .path
                .as_deref()
                .ok_or_else(|| "load_soft_prompt requires `path`".to_string())?;
            let summary = session.load_soft_prompt(path).map_err(|e| e.to_string())?;
            serde_json::to_value(&summary).map_err(|e| e.to_string())
        }
        "clear_soft_prompt" => {
            let cleared = session.clear_soft_prompt().map_err(|e| e.to_string())?;
            Ok(json!({ "cleared": cleared }))
        }
        "discard_weight_edits" => {
            let stmt = larql_lql::parse("DISCARD WEIGHT EDITS;").map_err(|e| e.to_string())?;
            let lines = session.execute(&stmt).map_err(|e| e.to_string())?;
            Ok(json!({ "lines": lines }))
        }
        "restore_from_base" => {
            let targets = extract_overlay_targets(rec)?;
            let summary = session
                .restore_from_base(&targets)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(&summary).map_err(|e| e.to_string())
        }
        "scale_delta" => {
            let scale = rec
                .scale
                .ok_or_else(|| "`scale_delta` requires `scale`".to_string())?;
            let targets = extract_overlay_targets(rec)?;
            let summary = session
                .scale_delta(&targets, scale)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(&summary).map_err(|e| e.to_string())
        }
        "reset_patches" => {
            let reset = session.reset_patches().map_err(|e| e.to_string())?;
            Ok(json!({ "reset": reset }))
        }
        "blend_overlays" => {
            let sources = rec.sources.as_deref().ok_or_else(|| {
                "`blend_overlays` requires `sources: [{\"path\": ..., \"weight\": ...}, ...]`"
                    .to_string()
            })?;
            let summary = session.blend_overlays(sources).map_err(|e| e.to_string())?;
            serde_json::to_value(&summary).map_err(|e| e.to_string())
        }
        "set_ref_overlay" => {
            let path = rec
                .path
                .as_deref()
                .ok_or_else(|| "`set_ref_overlay` requires `path`".to_string())?;
            let summary = session.set_ref_overlay(path).map_err(|e| e.to_string())?;
            serde_json::to_value(&summary).map_err(|e| e.to_string())
        }
        "restore_ref_overlay" => {
            let summary = session.restore_ref_overlay().map_err(|e| e.to_string())?;
            serde_json::to_value(&summary).map_err(|e| e.to_string())
        }
        "snapshot_overlay" => {
            let name = rec
                .name
                .as_deref()
                .or(rec.id.as_deref())
                .ok_or_else(|| "`snapshot_overlay` requires `name`".to_string())?;
            let summary = session.snapshot_overlay(name).map_err(|e| e.to_string())?;
            Ok(json!({ "snapshot": name, "overlay": summary }))
        }
        "restore_overlay" => {
            let name = rec
                .name
                .as_deref()
                .ok_or_else(|| "`restore_overlay` requires `name`".to_string())?;
            let summary = session.restore_overlay(name).map_err(|e| e.to_string())?;
            Ok(json!({ "restored": name, "overlay": summary }))
        }
        "clear_ref_overlay" => {
            let cleared = session.clear_ref_overlay().map_err(|e| e.to_string())?;
            Ok(json!({ "cleared": cleared }))
        }
        "set_resume_overlay" => {
            let path = rec
                .path
                .as_deref()
                .ok_or_else(|| "`set_resume_overlay` requires `path`".to_string())?;
            let summary = session
                .set_resume_overlay(path)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(&summary).map_err(|e| e.to_string())
        }
        "clear_resume_overlay" => {
            let cleared = session.clear_resume_overlay().map_err(|e| e.to_string())?;
            Ok(json!({ "cleared": cleared }))
        }
        "causal_sweep" => {
            let prompt = rec
                .prompt
                .as_deref()
                .ok_or_else(|| "`causal_sweep` requires `prompt`".to_string())?;
            let ta = parse_target(rec.for_target.as_ref(), "for")?;
            let tb = parse_target(rec.vs_target.as_ref(), "vs")?;
            let gran = match rec.granularity.as_deref().unwrap_or("layer") {
                "layer" => CausalGranularity::Layer,
                "matrix" => CausalGranularity::Matrix,
                "kv_group" => CausalGranularity::KvGroup,
                "head" => CausalGranularity::Head,
                other => {
                    return Err(format!(
                        "invalid `causal_sweep` granularity `{other}` (expected layer, matrix, kv_group, or head)"
                    ));
                }
            };
            let layer_list = parse_optional_layer_vec(rec.layers.as_ref())?;
            let scale = rec.scale.unwrap_or(0.0);
            let report = session
                .causal_sweep(
                    prompt,
                    ta,
                    tb,
                    gran,
                    layer_list.as_deref(),
                    rec.matrix.as_deref(),
                    scale,
                )
                .map_err(|e| e.to_string())?;
            serde_json::to_value(&report).map_err(|e| e.to_string())
        }
        "lql" => {
            let stmt_str = rec
                .statement
                .as_deref()
                .ok_or_else(|| "`lql` op requires `statement`".to_string())?;
            let out = run_batch_json_in(session, stmt_str);
            if out.errors > 0 {
                return Err(format!("inline LQL failed: {:?}", out.results));
            }
            Ok(json!({ "results": out.results }))
        }
        "logit_diff" | "diff_logit_diff" => {
            let prompt = rec
                .prompt
                .as_deref()
                .ok_or_else(|| format!("`{op}` requires `prompt`"))?;
            if rec.pairs.is_some() || rec.positions.is_some() {
                if rec.dla_if.is_some() || rec.attn_spans.is_some() {
                    return Err(format!(
                        "`{op}` does not support `dla_if`/`attn_spans` together with multi-pair `pairs`/`positions`"
                    ));
                }
                let pairs = parse_pairs(rec)?;
                if op == "diff_logit_diff" {
                    let report = session
                        .diff_logit_diff_multi(prompt, &pairs, rec.positions.as_deref())
                        .map_err(|e| e.to_string())?;
                    serde_json::to_value(&report).map_err(|e| e.to_string())
                } else {
                    let report = session
                        .logit_diff_multi(prompt, &pairs, rec.positions.as_deref())
                        .map_err(|e| e.to_string())?;
                    serde_json::to_value(&report).map_err(|e| e.to_string())
                }
            } else {
                let ta = parse_target(rec.for_target.as_ref(), "for")?;
                let tb = parse_target(rec.vs_target.as_ref(), "vs")?;
                let cond = parse_conditional_dla(rec)?;
                let attn_probe = parse_attn_probe_spec(rec)?;
                if op == "diff_logit_diff" {
                    let report = session
                        .diff_logit_diff_with_options(
                            prompt,
                            ta,
                            tb,
                            cond.as_ref(),
                            attn_probe.as_ref(),
                        )
                        .map_err(|e| e.to_string())?;
                    serde_json::to_value(&report).map_err(|e| e.to_string())
                } else {
                    let report = session
                        .logit_diff_with_options(prompt, ta, tb, cond.as_ref(), attn_probe.as_ref())
                        .map_err(|e| e.to_string())?;
                    serde_json::to_value(&report).map_err(|e| e.to_string())
                }
            }
        }
        "dla" | "diff_dla" => {
            let prompt = rec
                .prompt
                .as_deref()
                .ok_or_else(|| format!("`{op}` requires `prompt`"))?;
            let ta = parse_target(rec.for_target.as_ref(), "for")?;
            let tb = parse_target(rec.vs_target.as_ref(), "vs")?;
            let layers = parse_layers(rec.layers.as_ref())?;
            if op == "diff_dla" {
                let report = session
                    .diff_dla(
                        prompt,
                        ta,
                        tb,
                        layers.as_ref(),
                        rec.top_columns,
                        rec.top_heads,
                        rec.top_channels,
                    )
                    .map_err(|e| e.to_string())?;
                serde_json::to_value(&report).map_err(|e| e.to_string())
            } else {
                let report = session
                    .dla(
                        prompt,
                        ta,
                        tb,
                        layers.as_ref(),
                        rec.top_columns,
                        rec.top_heads,
                        rec.top_channels,
                    )
                    .map_err(|e| e.to_string())?;
                serde_json::to_value(&report).map_err(|e| e.to_string())
            }
        }
        "diff_attn" => {
            let prompt = rec
                .prompt
                .as_deref()
                .ok_or_else(|| "`diff_attn` requires `prompt`".to_string())?;
            let layer = rec
                .layer
                .ok_or_else(|| "`diff_attn` requires integer `layer`".to_string())?;
            let heads_vec: Option<Vec<usize>> = match (
                parse_optional_usize_vec(rec.heads.as_ref(), "heads")?,
                rec.head,
            ) {
                (Some(hs), _) => Some(hs),
                (None, Some(h)) => Some(vec![h]),
                (None, None) => None,
            };
            let top_k = rec
                .top_k
                .or_else(|| rec.top.map(|t| t as usize))
                .unwrap_or(12);
            let spans = parse_attn_spans(rec.spans.as_deref())?;
            let report = session
                .diff_attn_with_spans(
                    prompt,
                    layer,
                    heads_vec.as_deref(),
                    rec.position,
                    top_k,
                    &spans,
                )
                .map_err(|e| e.to_string())?;
            serde_json::to_value(&report).map_err(|e| e.to_string())
        }
        "infer" | "predict" => {
            let prompt = rec
                .prompt
                .as_deref()
                .ok_or_else(|| format!("`{op}` requires `prompt`"))?;
            let pred = session
                .predict(prompt, rec.top.unwrap_or(5) as usize)
                .map_err(|e| e.to_string())?;
            let top_rows: Vec<Value> = pred
                .top
                .iter()
                .map(|p| {
                    json!({
                        "token_id": p.token_id,
                        "token": p.token,
                        "probability": p.probability,
                    })
                })
                .collect();
            Ok(json!({
                "mode": "predict",
                "prompt_ids": pred.prompt_ids,
                "top": top_rows,
                "elapsed_ms": pred.elapsed_ms,
            }))
        }
        "profile_nullspace_snr" | "nullspace_snr" | "profile_circuits" => {
            let opts = parse_profile_snr_options(rec)?;
            let rep = session
                .profile_nullspace_snr(&opts)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(&rep).map_err(|e| e.to_string())
        }
        "nullspace_project_overlay" => {
            let opts = parse_nullspace_options(rec, default_projector_out)?;
            let rep = session
                .nullspace_project_overlay(&opts)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(&rep).map_err(|e| e.to_string())
        }
        "superposition_audit" => {
            let a = rec.path_a.as_deref().ok_or_else(|| {
                "`superposition_audit` requires `overlay_a` / `path_a`".to_string()
            })?;
            let b = rec.path_b.as_deref().ok_or_else(|| {
                "`superposition_audit` requires `overlay_b` / `path_b`".to_string()
            })?;
            let probes = parse_audit_probes(rec.probes.as_deref())?;
            let traces = parse_audit_traces(rec.traces.as_deref())?;
            let thresh = rec.near_flip_threshold.unwrap_or(0.25);
            let top_k = rec
                .top_k
                .or_else(|| rec.top.map(|t| t as usize))
                .unwrap_or(20);
            let rep = session
                .superposition_audit(a, b, &probes, &traces, thresh, top_k)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(&rep).map_err(|e| e.to_string())
        }
        "solve_head_delta" | "solve_w2_delta" => {
            let heads = parse_solve_heads(rec.heads.as_ref())?;
            let ffn_columns = parse_solve_ffn_columns(rec.ffn_columns.as_ref())?;
            let targets = parse_solve_targets(rec.target_probes.as_deref())?;
            let protected = parse_solve_protected(rec.protected_probes.as_deref())?;
            let nullspace_traces = parse_nullspace_traces(
                rec.nullspace_traces.as_deref().or(rec.traces.as_deref()),
                "nullspace_traces",
            )?;
            let nullspace_token_weights =
                parse_token_weight_rules(rec.nullspace_token_weights.as_ref())?;
            let (ffn_weight, ffn_auto_balance) = match rec.ffn_weight.as_ref() {
                None | Some(Value::Null) => (None, false),
                Some(Value::String(s)) if s.eq_ignore_ascii_case("auto") => (None, true),
                Some(Value::Number(n)) => (
                    Some(n.as_f64().ok_or_else(|| {
                        "`ffn_weight` must be a positive number or \"auto\"".to_string()
                    })?),
                    false,
                ),
                Some(_) => {
                    return Err("`ffn_weight` must be a positive number or \"auto\"".to_string())
                }
            };
            let opts = SolveHeadDeltaOptions {
                heads,
                ffn_columns,
                ridge: rec.ridge.unwrap_or(1e-3),
                protected_ridge: rec.protected_ridge.unwrap_or(1e-6),
                ffn_weight,
                ffn_ridge: rec.ffn_ridge,
                ffn_auto_balance,
                max_delta_norm: rec.max_delta_norm,
                max_attn_norm: rec.max_attn_norm,
                max_ffn_norm: rec.max_ffn_norm,
                max_column_norm: rec.max_column_norm,
                steps: rec.steps.unwrap_or(2),
                tol: rec.tol.unwrap_or(0.05),
                zero_ballast: rec.zero_ballast.unwrap_or(true),
                dry_run: rec.dry_run.unwrap_or(false),
                nullspace_traces,
                nullspace_token_weights,
                nullspace_rel_lam: rec.nullspace_rel_lam.or(rec.rel_lam).unwrap_or(0.02),
                nullspace_block_diagonal: rec.nullspace_block_diagonal.unwrap_or(false),
                ffn_diagonal_nullspace: rec.ffn_diagonal_nullspace.unwrap_or(false),
                projector_path: rec
                    .projector_path
                    .clone()
                    .or_else(|| rec.protected_stats_path.clone()),
                save_projector_path: rec
                    .save_projector_path
                    .clone()
                    .or_else(|| rec.projector_out.clone()),
            };
            let report = session
                .solve_head_delta(&targets, &protected, &opts)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(&report).map_err(|e| e.to_string())
        }
        "diff_seq_kl" => {
            let prompt = rec
                .prompt
                .as_deref()
                .ok_or_else(|| "`diff_seq_kl` requires `prompt`".to_string())?;
            let teacher = rec.teacher.unwrap_or(SeqKlTeacher::Candidate);
            let top_k = rec
                .top_k
                .or_else(|| rec.top.map(|t| t as usize))
                .unwrap_or(15);
            let top_tokens = rec.top_tokens.unwrap_or(5);
            let buckets = rec.buckets.unwrap_or(8);
            let include_per_token = rec.include_per_token.unwrap_or(true);
            let report = session
                .diff_seq_kl(
                    prompt,
                    rec.start_pos,
                    rec.end_pos,
                    teacher,
                    top_k,
                    top_tokens,
                    buckets,
                    include_per_token,
                )
                .map_err(|e| e.to_string())?;
            serde_json::to_value(&report).map_err(|e| e.to_string())
        }
        "suggest_head_mask" => {
            let target_probes =
                parse_head_mask_probes(rec.target_probes.as_deref(), "target_probes")?;
            let protected_probes =
                parse_head_mask_probes(rec.protected_probes.as_deref(), "protected_probes")?;
            let layers = parse_layers(rec.layers.as_ref())?;
            let max_heads = rec
                .max_heads
                .or(rec.top_k)
                .or_else(|| rec.top_heads.map(|h| h as usize))
                .unwrap_or(12);
            let penalty = rec.collision_penalty.unwrap_or(1.0);
            let min_target = rec.min_target_score.unwrap_or(0.05);
            let report = session
                .suggest_head_mask(
                    &target_probes,
                    &protected_probes,
                    layers.as_ref(),
                    max_heads,
                    penalty,
                    min_target,
                    rec.use_absolute,
                )
                .map_err(|e| e.to_string())?;
            let out_path = rec
                .head_mask_out
                .as_deref()
                .map(Path::new)
                .or(default_head_mask_out);
            if let Some(p) = out_path {
                report
                    .write_pytorch_mask_json(p, rec.continuous_weights.unwrap_or(false))
                    .map_err(|e| e.to_string())?;
            }
            let mut val = serde_json::to_value(&report).map_err(|e| e.to_string())?;
            if let (Some(p), Some(obj)) = (out_path, val.as_object_mut()) {
                obj.insert(
                    "head_mask_out".to_string(),
                    Value::String(p.display().to_string()),
                );
            }
            Ok(val)
        }
        "overlay_interference" => {
            let a = rec
                .path_a
                .as_deref()
                .or(rec.path.as_deref())
                .ok_or_else(|| {
                    "`overlay_interference` requires `path_a` (or `overlay_a`)".to_string()
                })?;
            let b = rec.path_b.as_deref().ok_or_else(|| {
                "`overlay_interference` requires `path_b` (or `overlay_b`)".to_string()
            })?;
            let top_k = rec
                .top_k
                .or_else(|| rec.top.map(|t| t as usize))
                .unwrap_or(24);
            let report = session
                .overlay_interference(a, b, top_k)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(&report).map_err(|e| e.to_string())
        }
        "project_orthogonal" => {
            let cand = rec
                .path_a
                .as_deref()
                .or(rec.path.as_deref())
                .ok_or_else(|| {
                    "`project_orthogonal` requires `candidate` / `path_a`".to_string()
                })?;
            let prot = rec
                .path_b
                .as_deref()
                .ok_or_else(|| "`project_orthogonal` requires `protect` / `path_b`".to_string())?;
            let w = rec.weight.or(rec.scale).unwrap_or(1.0);
            let gran = match rec.granularity.as_deref().unwrap_or("head") {
                "head" => OrthogonalGranularity::Head,
                "tensor" => OrthogonalGranularity::Tensor,
                "row" => OrthogonalGranularity::Row,
                other => {
                    return Err(format!(
                        "invalid `project_orthogonal` granularity `{other}` (expected head, tensor, or row)"
                    ));
                }
            };
            let only_dest = rec.only_destructive.unwrap_or(false);
            let add_prot = rec.add_protected.unwrap_or(true);
            let summary = session
                .project_orthogonal(cand, prot, w, gran, only_dest, add_prot)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(&summary).map_err(|e| e.to_string())
        }
        "graft_overlay" => {
            let base = rec
                .path_a
                .as_deref()
                .ok_or_else(|| "`graft_overlay` requires `base` / `path_a`".to_string())?;
            let donor = rec
                .path_b
                .as_deref()
                .ok_or_else(|| "`graft_overlay` requires `donor` / `path_b`".to_string())?;
            let targets = extract_overlay_targets(rec)?;
            let scale = rec.scale.or(rec.weight).unwrap_or(1.0);
            let summary = session
                .graft_overlay(base, donor, &targets, scale)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(&summary).map_err(|e| e.to_string())
        }
        "export_overlay_delta" => {
            let output = rec
                .output
                .as_deref()
                .or(rec.path.as_deref())
                .ok_or_else(|| {
                    "`export_overlay_delta` requires `output` (or `path`) .safetensors file path"
                        .to_string()
                })?;
            let diff_ref = rec.diff_ref.unwrap_or(true);
            let report = session
                .export_overlay_delta(output, diff_ref)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(&report).map_err(|e| e.to_string())
        }
        "apply_overlay_delta" => {
            let base = rec
                .base_checkpoint
                .as_deref()
                .or(rec.path_a.as_deref())
                .ok_or_else(|| {
                    "`apply_overlay_delta` requires `base_checkpoint` (or `base`) directory"
                        .to_string()
                })?;
            let delta = rec
                .delta_file
                .as_deref()
                .or(rec.path_b.as_deref())
                .or(rec.path.as_deref())
                .ok_or_else(|| {
                    "`apply_overlay_delta` requires `delta_file` (or `delta` / `path`)".to_string()
                })?;
            let output = rec
                .output
                .as_deref()
                .ok_or_else(|| "`apply_overlay_delta` requires `output` directory".to_string())?;
            let overwrite = rec.overwrite.unwrap_or(false);
            let report = session
                .apply_overlay_delta(base, delta, output, overwrite)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(&report).map_err(|e| e.to_string())
        }
        "export_overlay_safetensors" | "export_safetensors" => {
            let output = rec
                .output
                .as_deref()
                .or(rec.path.as_deref())
                .ok_or_else(|| {
                    "`export_overlay_safetensors` requires `output` (or `path`) directory"
                        .to_string()
                })?;
            let out_path = Path::new(output);
            if rec.overwrite.unwrap_or(false) && out_path.exists() {
                if !out_path.is_dir() {
                    return Err(format!(
                        "`export_overlay_safetensors` overwrite target `{output}` is not a directory"
                    ));
                }
                std::fs::remove_dir_all(out_path)
                    .map_err(|e| format!("remove existing `{output}` failed: {e}"))?;
            }
            let t0 = std::time::Instant::now();
            let report = session
                .export_safetensors(output, rec.base_checkpoint.as_deref())
                .map_err(|e| e.to_string())?;
            Ok(json!({
                "output": output,
                "model": report.model,
                "total_tensors": report.total_tensors,
                "live_overridden_tensors": report.live_overridden_tensors,
                "total_bytes": report.total_bytes,
                "shards": report.shards,
                "copied_files": report.copied_files,
                "verified": report.verified,
                "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
            }))
        }
        "generate_greedy" => {
            let (specs, stops) = parse_greedy_prompts_and_stops(rec)?;
            let max_new = rec.max_tokens.unwrap_or(16) as usize;
            let rep = session
                .generate_greedy(&specs, max_new, &stops)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(&rep).map_err(|e| e.to_string())
        }
        "generate" => {
            let prompt = rec
                .prompt
                .as_deref()
                .ok_or_else(|| format!("`{op}` requires `prompt`"))?;
            let gen = session
                .generate(prompt, rec.max_tokens.unwrap_or(32) as usize)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(&gen).map_err(|e| e.to_string())
        }
        other => {
            if let Some(res) = super::lql_batch_advanced::exec_advanced_probe(session, other, rec) {
                return res;
            }
            Err(format!(
                "unknown probe op `{other}` (expected logit_diff, diff_logit_diff, dla, diff_dla, diff_attn, diff_seq_kl, diff_rollout, layer_chaos_profile, scan_ffn_slots, fit_swiglu_neuron, causal_sweep, export_overlay_safetensors, infer, generate, generate_greedy, overlay_safetensors, overlay_lora, overlay_clear, set_ref_overlay, clear_ref_overlay, blend_overlays, load_soft_prompt, clear_soft_prompt, discard_weight_edits, restore_from_base, scale_delta, reset_patches, or lql)"
            ))
        }
    }
}
