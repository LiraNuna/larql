//! In-RAM overlay synthesis, sparse FFN slot mounting, and warm-resume batch handlers
//! (`slerp_overlays`, `mount_ffn_slots` / `mount_l23_slots`, `zero_modified_ffn_slots`,
//! `warm_resume_ref`), split out of `lql_batch_advanced.rs` to keep every file < 800 lines.

use std::path::Path;

use larql_lql::ast::OverlayKind;
use larql_lql::operations::{
    load_ffn_slot_patches_from_safetensors, FfnSlotPatch, SlerpMode, SlerpRule, SlerpSpec,
};
use larql_lql::Session;
use serde_json::{json, Value};

use super::lql_batch_parse::{parse_layers, parse_target};
use super::lql_batch_record::{parse_frozen_spec, ProbeRecord};

pub(super) fn exec_overlay_op(
    session: &mut Session,
    op: &str,
    rec: &ProbeRecord,
) -> Option<Result<Value, String>> {
    match op {
        "overlay_safetensors" => Some(exec_overlay_safetensors(session, rec)),
        "overlay_lora" => Some(exec_overlay_lora(session, rec)),
        "assert_frozen" => Some(exec_assert_frozen(session, rec)),
        "warm_resume_ref" | "warm_resume_layer" => Some(exec_warm_resume_layer(session, rec)),
        "slerp_overlays" => Some(exec_slerp_overlays(session, rec)),
        "mount_ffn_slots" | "mount_l23_slots" => Some(exec_mount_ffn_slots(session, rec)),
        "zero_modified_ffn_slots" | "zero_modified_l23_slots" => {
            Some(exec_zero_modified_ffn_slots(session, rec))
        }
        "diff_resume_dla" => Some(exec_diff_resume_dla(session, rec)),
        _ => None,
    }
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
    if let Some(ref raw_af) = rec.assert_frozen {
        let fspec = parse_frozen_spec(raw_af)?;
        let rep = session.assert_frozen(&fspec).map_err(|e| e.to_string())?;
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

fn exec_warm_resume_layer(session: &Session, rec: &ProbeRecord) -> Result<Value, String> {
    let mut prompts = Vec::new();
    if let Some(ref arr) = rec.prompts {
        for (i, v) in arr.iter().enumerate() {
            if let Some(s) = v.as_str() {
                prompts.push(s.to_string());
            } else if let Some(s) = v
                .as_object()
                .and_then(|o| o.get("prompt").or_else(|| o.get("text")))
                .and_then(Value::as_str)
            {
                prompts.push(s.to_string());
            } else {
                return Err(format!(
                    "`warm_resume_ref.prompts[{i}]` must be a string or object with `prompt`"
                ));
            }
        }
    } else if let Some(ref p) = rec.prompt {
        prompts.push(p.clone());
    } else {
        return Err("`warm_resume_ref` requires `prompts` array or `prompt` string".to_string());
    }
    let rep = session
        .warm_resume_layer(&prompts, rec.layer)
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
