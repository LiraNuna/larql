//! In-RAM overlay synthesis, sparse FFN slot mounting, and warm-resume batch handlers
//! (`slerp_overlays`, `mount_ffn_slots` / `mount_l23_slots`, `zero_modified_ffn_slots`,
//! `warm_resume_ref`), split out of `lql_batch_advanced.rs` to keep every file < 800 lines.

use std::path::Path;

use larql_lql::ast::OverlayKind;
use larql_lql::operations::{
    load_ffn_slot_patches_from_safetensors, FfnSlotPatch, ResumeDlaSpec, SlerpMode, SlerpRule,
    SlerpSpec,
};
use larql_lql::Session;
use serde_json::{json, Value};

use super::lql_batch_parse::{parse_layers, parse_target};
use super::lql_batch_record::{parse_frozen_spec, ProbeRecord};

pub(super) fn exec_overlay_op(
    session: &mut Session,
    op: &str,
    rec: &ProbeRecord,
    default_workers: usize,
) -> Option<Result<Value, String>> {
    match op {
        "overlay_safetensors" => Some(exec_overlay_safetensors(session, rec)),
        "overlay_lora" => Some(exec_overlay_lora(session, rec)),
        "assert_frozen" => Some(exec_assert_frozen(session, rec)),
        "warm_resume_ref" | "warm_resume_layer" => {
            Some(exec_warm_resume_layer(session, rec, default_workers))
        }
        "set_resume_overlay_from_snapshot" => Some(exec_set_resume_from_snapshot(session, rec)),
        "slerp_overlays" => Some(exec_slerp_overlays(session, rec)),
        "mount_ffn_slots" => Some(exec_mount_ffn_slots(session, rec)),
        "zero_modified_ffn_slots" => Some(exec_zero_modified_ffn_slots(session, rec)),
        "diff_resume_dla" => Some(exec_diff_resume_dla(session, rec)),
        _ => None,
    }
}

fn exec_set_resume_from_snapshot(session: &mut Session, rec: &ProbeRecord) -> Result<Value, String> {
    let snap = rec
        .name
        .as_deref()
        .or(rec.source_snapshot.as_deref())
        .ok_or_else(|| {
            "`set_resume_overlay_from_snapshot` requires `snapshot` (or `name` / `source_snapshot`)"
                .to_string()
        })?;
    let summary = session
        .set_resume_overlay_from_snapshot(snap)
        .map_err(|e| e.to_string())?;
    Ok(json!({ "snapshot": snap, "overlay": summary }))
}

fn exec_overlay_safetensors(session: &mut Session, rec: &ProbeRecord) -> Result<Value, String> {
    let path = rec
        .path
        .as_deref()
        .ok_or_else(|| "overlay_safetensors requires `path`".to_string())?;
    let summary = session
        .apply_external_overlay(&OverlayKind::Safetensors {
            path: path.to_string(),
        })
        .map_err(|e| e.to_string())?;
    let val = serde_json::to_value(&summary).map_err(|e| e.to_string())?;
    attach_optional_frozen(session, rec, val)
}

fn exec_overlay_lora(session: &mut Session, rec: &ProbeRecord) -> Result<Value, String> {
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
    let val = serde_json::to_value(&summary).map_err(|e| e.to_string())?;
    attach_optional_frozen(session, rec, val)
}

fn exec_assert_frozen(session: &Session, rec: &ProbeRecord) -> Result<Value, String> {
    let raw_af = rec
        .assert_frozen
        .as_ref()
        .ok_or_else(|| "`assert_frozen` requires `assert_frozen` spec object".to_string())?;
    let spec = parse_frozen_spec(raw_af)?;
    let rep = session.assert_frozen(&spec).map_err(|e| e.to_string())?;
    serde_json::to_value(&rep).map_err(|e| e.to_string())
}

fn exec_diff_resume_dla(session: &Session, rec: &ProbeRecord) -> Result<Value, String> {
    let prompt = rec
        .prompt
        .as_deref()
        .ok_or_else(|| "`diff_resume_dla` requires `prompt`".to_string())?;
    let ta = parse_target(rec.for_target.as_ref(), "for")?;
    let tb = parse_target(rec.vs_target.as_ref(), "vs")?;
    let layers = parse_layers(rec.layers.as_ref())?;
    let rep = session
        .diff_dla_against_resume_ref(
            prompt,
            ta,
            tb,
            layers.as_ref(),
            rec.top_columns,
            rec.top_heads,
            rec.top_channels,
        )
        .map_err(|e| e.to_string())?;
    serde_json::to_value(&rep).map_err(|e| e.to_string())
}

fn attach_optional_frozen(
    session: &Session,
    rec: &ProbeRecord,
    mut val: Value,
) -> Result<Value, String> {
    let mut resume_stats_opt = None;
    if let Some(ref raw_af) = rec.assert_frozen {
        let fspec = parse_frozen_spec(raw_af)?;
        let (rep, rel_stats) = session
            .assert_frozen_with_relative_stats(&fspec)
            .map_err(|e| e.to_string())?;
        resume_stats_opt = rel_stats;
        if let Some(obj) = val.as_object_mut() {
            obj.insert("frozen_ok".to_string(), json!(rep.ok));
            obj.insert(
                "frozen_against".to_string(),
                serde_json::to_value(rep.against).map_err(|e| e.to_string())?,
            );
            obj.insert(
                "frozen_violations".to_string(),
                serde_json::to_value(&rep.violations).map_err(|e| e.to_string())?,
            );
        }
    }
    if rec.emit_delta_vs_resume.unwrap_or(true) {
        let rel = match resume_stats_opt {
            Some(pair) => Some(pair),
            None => session
                .relative_resume_overlay_stats()
                .map_err(|e| e.to_string())?,
        };
        if let (Some((src, stats)), Some(obj)) = (rel, val.as_object_mut()) {
            obj.insert(
                "delta_vs_resume_ref".to_string(),
                json!({
                    "source": src,
                    "delta_frobenius_norm": stats.delta_frobenius_norm,
                    "per_layer_norms": stats.per_layer_norms,
                    "per_layer_attn_frob": stats.per_layer_attn_frob,
                    "per_layer_ffn_frob": stats.per_layer_ffn_frob,
                    "per_layer_attn_norms": stats.per_layer_attn_norms,
                    "max_rel_ballast_drift": stats.max_rel_ballast_drift,
                    "rel_ballast_rows_checked": stats.rel_ballast_rows_checked,
                }),
            );
        }
    }
    Ok(val)
}

fn exec_warm_resume_layer(
    session: &Session,
    rec: &ProbeRecord,
    default_workers: usize,
) -> Result<Value, String> {
    let mut prompts = Vec::new();
    let mut push_from_arr = |arr: &[Value], field: &str, dedup: bool| -> Result<(), String> {
        for (i, v) in arr.iter().enumerate() {
            let p = if let Some(s) = v.as_str() {
                s.to_string()
            } else if let Some(s) = v
                .as_object()
                .and_then(|o| o.get("prompt").or_else(|| o.get("text")))
                .and_then(Value::as_str)
            {
                s.to_string()
            } else {
                return Err(format!(
                    "`warm_resume_ref.{field}[{i}]` must be a string or object with `prompt`"
                ));
            };
            if !dedup || !prompts.contains(&p) {
                prompts.push(p);
            }
        }
        Ok(())
    };
    let had_prompts = rec.prompts.as_ref().is_some_and(|a| !a.is_empty());
    if let Some(ref arr) = rec.prompts {
        push_from_arr(arr, "prompts", false)?;
    }
    if let Some(ref arr) = rec.traces {
        push_from_arr(arr, "traces", had_prompts)?;
    }
    if prompts.is_empty() {
        if let Some(ref p) = rec.prompt {
            prompts.push(p.clone());
        } else {
            return Err(
                "`warm_resume_ref` requires `prompts`, `traces`, or `prompt`".to_string(),
            );
        }
    }
    let workers = rec.workers.unwrap_or(default_workers).max(1);
    let rep = session
        .warm_resume_layer_with_workers(&prompts, rec.layer, workers)
        .map_err(|e| e.to_string())?;
    serde_json::to_value(&rep).map_err(|e| e.to_string())
}

fn exec_slerp_overlays(session: &mut Session, rec: &ProbeRecord) -> Result<Value, String> {
    let primary = rec
        .path_a
        .as_deref()
        .or(rec.path.as_deref())
        .ok_or_else(|| "`slerp_overlays` requires `primary` (or `path_a`/`path`)".to_string())?;
    let donor = rec.path_b.as_deref();
    let mut spec: SlerpSpec = if let Some(ref raw) = rec.slerp_spec {
        serde_json::from_value(raw.clone())
            .map_err(|e| format!("invalid `slerp_spec` for `slerp_overlays`: {e}"))?
    } else {
        SlerpSpec::default()
    };
    if let Some(ref dm) = rec.default_mode {
        spec.default_mode = serde_json::from_value::<SlerpMode>(dm.clone())
            .map_err(|e| format!("invalid `default_mode` in `slerp_overlays`: {e}"))?;
    }
    if let Some(dt) = rec.default_t.or(rec.weight) {
        spec.default_t = dt;
    }
    if let Some(ref raw_rules) = rec.rules {
        spec.rules = serde_json::from_value::<Vec<SlerpRule>>(raw_rules.clone())
            .map_err(|e| format!("invalid `rules` in `slerp_overlays`: {e}"))?;
    }
    if let Some(ref br) = rec.ballast_rel {
        spec.ballast_rel = if br.is_null() || br == &Value::Bool(false) {
            None
        } else if let Some(v) = br.as_f64() {
            Some(v)
        } else {
            return Err(
                "`slerp_overlays.ballast_rel` must be a number, false, or null".to_string(),
            );
        };
    }
    if let Some(ba) = rec.ballast_abs {
        spec.ballast_abs = ba;
    }
    if let Some(ref fs) = rec.freeze_slices {
        spec.freeze_slices.extend(fs.iter().cloned());
    }
    if let Some(ref fh) = rec.freeze_heads {
        spec.freeze_heads.extend(fh.iter().copied());
    }
    if let Some(ref fk) = rec.freeze_kv_groups {
        spec.freeze_kv_groups.extend(fk.iter().copied());
    }
    let summary = session
        .slerp_overlays(primary, donor, &spec)
        .map_err(|e| e.to_string())?;
    let val = serde_json::to_value(&summary).map_err(|e| e.to_string())?;
    attach_optional_frozen(session, rec, val)
}

fn exec_mount_ffn_slots(session: &mut Session, rec: &ProbeRecord) -> Result<Value, String> {
    let mut patches: Vec<FfnSlotPatch> = Vec::new();
    if let Some(ref pf) = rec.patch_file {
        let loaded = load_ffn_slot_patches_from_safetensors(Path::new(pf), rec.scale)
            .map_err(|e| e.to_string())?;
        patches.extend(loaded);
    }
    if let Some(ref raw_patches) = rec.slot_patches {
        let parsed: Vec<FfnSlotPatch> = serde_json::from_value(raw_patches.clone())
            .map_err(|e| format!("invalid `slot_patches` for `mount_ffn_slots`: {e}"))?;
        patches.extend(parsed);
    }
    if patches.is_empty() {
        return Err(
            "`mount_ffn_slots` requires non-empty `slot_patches` (or `patch_file`)".to_string(),
        );
    }
    let ballast_rel = match rec.ballast_rel.as_ref() {
        None => Some(0.10),
        Some(v) if v.is_null() || v == &Value::Bool(false) => None,
        Some(v) => Some(
            v.as_f64()
                .ok_or_else(|| "`ballast_rel` must be a number, false, or null".to_string())?,
        ),
    };
    let ballast_abs = rec.ballast_abs.unwrap_or(1e-3);
    let pin_ballast = rec.pin_ballast.unwrap_or(true);
    let summary = session
        .mount_ffn_slots(
            rec.anchor.as_deref(),
            rec.layer,
            &patches,
            pin_ballast,
            ballast_abs,
            ballast_rel,
        )
        .map_err(|e| e.to_string())?;
    let val = serde_json::to_value(&summary).map_err(|e| e.to_string())?;
    attach_optional_frozen(session, rec, val)
}

fn exec_zero_modified_ffn_slots(session: &mut Session, rec: &ProbeRecord) -> Result<Value, String> {
    let pin_ballast = rec.pin_ballast.unwrap_or(true);
    let (zeroed_slots, summary) = session
        .zero_modified_ffn_slots(rec.anchor.as_deref(), rec.layer, pin_ballast)
        .map_err(|e| e.to_string())?;
    let mut val = serde_json::to_value(&summary).map_err(|e| e.to_string())?;
    if let Some(obj) = val.as_object_mut() {
        obj.insert("zeroed_slots".to_string(), json!(zeroed_slots));
    }
    attach_optional_frozen(session, rec, val)
}

pub(super) fn parse_resume_dla_spec(rec: &ProbeRecord) -> Result<Option<ResumeDlaSpec>, String> {
    let Some(ref raw) = rec.resume_dla_if else {
        return Ok(None);
    };
    if raw.is_null() {
        return Ok(None);
    }
    if let Some(b) = raw.as_bool() {
        if !b {
            return Ok(None);
        }
        return Ok(Some(ResumeDlaSpec {
            on_breach: true,
            max_drift: Some(0.05),
            drop_dir: None,
            layers: None,
            top_columns: Some(16),
            top_heads: Some(16),
            top_channels: Some(8),
        }));
    }
    let obj = raw
        .as_object()
        .ok_or_else(|| "`resume_dla_if` must be a boolean or JSON object".to_string())?;
    let on_breach = match obj.get("on_breach") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("`resume_dla_if.on_breach` must be a boolean".to_string()),
    };
    let max_drift = match obj.get("max_drift").or_else(|| obj.get("drop_threshold")) {
        None | Some(Value::Null) => None,
        Some(v) => {
            let f = v
                .as_f64()
                .ok_or_else(|| "`resume_dla_if.max_drift` must be a finite number".to_string())?;
            if !f.is_finite() || f < 0.0 {
                return Err("`resume_dla_if.max_drift` must be finite and >= 0".to_string());
            }
            Some(f)
        }
    };
    let drop_dir = match obj.get("drop_dir").or_else(|| obj.get("direction")) {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => match s.to_ascii_lowercase().as_str() {
            "drop" | "down" | "le" | "lt" | "neg" => Some(-1),
            "rise" | "up" | "ge" | "gt" | "pos" => Some(1),
            "both" | "abs" | "any" => None,
            other => {
                return Err(format!(
                    "invalid `resume_dla_if.drop_dir` `{other}` (expected drop, rise, or both)"
                ));
            }
        },
        Some(Value::Number(n)) => match n.as_i64() {
            Some(-1) => Some(-1),
            Some(1) => Some(1),
            Some(0) => None,
            _ => {
                return Err(
                    "invalid numeric `resume_dla_if.drop_dir` (expected -1, 0, or 1)".to_string(),
                )
            }
        },
        Some(_) => {
            return Err("`resume_dla_if.drop_dir` must be a string or integer (-1/0/1)".to_string())
        }
    };
    let parse_pos_u32 =
        |v: Option<&Value>, field: &str, default: Option<u32>| -> Result<Option<u32>, String> {
            match v {
                None | Some(Value::Null) => Ok(default),
                Some(val) => {
                    let n = val.as_u64().ok_or_else(|| {
                        format!("`resume_dla_if.{field}` must be a positive integer")
                    })?;
                    if n == 0 || n > u32::MAX as u64 {
                        return Err(format!("`resume_dla_if.{field}` must be >= 1"));
                    }
                    Ok(Some(n as u32))
                }
            }
        };
    let layers = parse_layers(obj.get("layers"))?;
    let top_columns = parse_pos_u32(
        obj.get("top_columns").or_else(|| obj.get("top_neurons")),
        "top_columns",
        Some(16),
    )?;
    let top_heads = parse_pos_u32(obj.get("top_heads"), "top_heads", Some(16))?;
    let top_channels = parse_pos_u32(obj.get("top_channels"), "top_channels", None)?;
    Ok(Some(ResumeDlaSpec {
        on_breach,
        max_drift,
        drop_dir,
        layers,
        top_columns,
        top_heads,
        top_channels,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ballast_rel_explicit_null_is_preserved_as_some_null() {
        let omitted: ProbeRecord =
            serde_json::from_str(r#"{"op":"slerp_overlays","primary":"a"}"#).unwrap();
        assert!(omitted.ballast_rel.is_none());

        let explicit_null: ProbeRecord =
            serde_json::from_str(r#"{"op":"slerp_overlays","primary":"a","ballast_rel":null}"#)
                .unwrap();
        assert_eq!(explicit_null.ballast_rel, Some(Value::Null));

        let num: ProbeRecord =
            serde_json::from_str(r#"{"op":"mount_ffn_slots","ballast_rel":0.05}"#).unwrap();
        assert_eq!(num.ballast_rel, Some(json!(0.05)));
    }

    #[test]
    fn parse_resume_dla_spec_rejects_invalid_types_and_zero_top_k() {
        let bad_dir: ProbeRecord =
            serde_json::from_str(r#"{"op":"logit_diff","resume_dla_if":{"drop_dir":true}}"#)
                .unwrap();
        assert!(parse_resume_dla_spec(&bad_dir).is_err());

        let zero_heads: ProbeRecord =
            serde_json::from_str(r#"{"op":"logit_diff","resume_dla_if":{"top_heads":0}}"#).unwrap();
        assert!(parse_resume_dla_spec(&zero_heads).is_err());

        let bad_cols: ProbeRecord =
            serde_json::from_str(r#"{"op":"logit_diff","resume_dla_if":{"top_columns":"abc"}}"#)
                .unwrap();
        assert!(parse_resume_dla_spec(&bad_cols).is_err());
    }
}
