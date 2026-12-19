//! Parsing and stderr progress-formatting helpers for `larql lql --prompts-jsonl`.

use larql_lql::operations::{
    AuditProbeSpec, AuditTraceSpec, CaptureLayers, DlaTarget, HeadMaskProbe,
    NullspaceProjectOptions, NullspaceTokenWeightRule, NullspaceTraceSpec, OverlayTargetSpec,
    ProfileNullspaceSnrOptions, SolveProtectedConstraint, SolveTargetConstraint,
};
use serde_json::Value;

use super::lql_batch_record::ProbeRecord;

pub(super) fn parse_optional_layer_vec(val: Option<&Value>) -> Result<Option<Vec<usize>>, String> {
    match val {
        None => Ok(None),
        Some(Value::Number(n)) => Ok(Some(vec![n
            .as_u64()
            .ok_or_else(|| "`layers` must be non-negative".to_string())?
            as usize])),
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(
                    item.as_u64()
                        .ok_or_else(|| "`layers` entries must be integers".to_string())?
                        as usize,
                );
            }
            Ok(Some(out))
        }
        Some(Value::String(s)) => match parse_layers(Some(&Value::String(s.clone())))? {
            None => Ok(None),
            Some(CaptureLayers::One(l)) => Ok(Some(vec![l])),
            Some(CaptureLayers::Many(ls)) => Ok(Some(ls)),
        },
        Some(_) => Err("`layers` must be an integer, range string, or array of integers".into()),
    }
}

pub(super) fn extract_overlay_targets(rec: &ProbeRecord) -> Result<Vec<OverlayTargetSpec>, String> {
    if let Some(ref targets) = rec.targets {
        if targets.is_empty() {
            return Err("`targets` array must not be empty".to_string());
        }
        return Ok(targets.clone());
    }
    let layer_vec = parse_optional_layer_vec(rec.layers.as_ref())?;
    let heads_vec = parse_optional_usize_vec(rec.heads.as_ref(), "heads")?;
    let inline = OverlayTargetSpec {
        layer: rec.layer,
        layers: layer_vec,
        column: rec.column,
        columns: rec.columns.clone(),
        head: rec.head,
        heads: heads_vec,
        matrix: rec.matrix.clone(),
        channel: rec.channel,
        channels: rec.channels.clone(),
        tensor: rec.tensor.clone(),
    };
    if inline.is_empty() {
        return Err(
            "expected `targets: [...]` or inline target fields (`layer`/`layers`, `head`/`column`/`channel`/`tensor`)"
                .to_string(),
        );
    }
    Ok(vec![inline])
}

pub(super) fn format_progress_meta(data: &Value) -> String {
    let mut tags: Vec<String> = Vec::new();
    if let Some(arr) = data.get("prompt_ids").and_then(Value::as_array) {
        tags.push(format!("{}t", arr.len()));
    }
    if let Some(bc) = data.get("base_cached").and_then(Value::as_bool) {
        tags.push(format!("base_cached={bc}"));
    }
    if data
        .get("candidate_cached")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        tags.push("cand_cached=true".to_string());
    }
    if data
        .get("ref_cached")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        tags.push("ref_cached=true".to_string());
    }
    if let Some(rl) = data.get("resume_layer").and_then(Value::as_u64) {
        tags.push(format!("resume=L{rl}"));
    }
    if let Some(n) = data.get("overlaid_tensors").and_then(Value::as_u64) {
        tags.push(format!("overlaid={n}"));
        if let Some(frob) = data.get("delta_frobenius_norm").and_then(Value::as_f64) {
            tags.push(format!("||ΔW||={frob:.3}"));
        }
        if let Some(bd) = data.get("max_ballast_drift").and_then(Value::as_f64) {
            if data
                .get("ballast_rows_checked")
                .and_then(Value::as_u64)
                .unwrap_or(0)
                > 0
            {
                tags.push(format!("ballast={bd:.2e}"));
            }
        }
    }
    if let Some(rem) = data
        .get("overlaid_tensors_remaining")
        .and_then(Value::as_u64)
    {
        tags.push(format!("rem={rem}"));
    }
    if let Some(n) = data.get("live_overridden_tensors").and_then(Value::as_u64) {
        if let Some(tot) = data.get("total_tensors").and_then(Value::as_u64) {
            tags.push(format!("exported={tot}({n} ov)"));
        }
    }
    if let Some(kl) = data.get("mean_kl").and_then(Value::as_f64) {
        tags.push(format!("mean_kl={kl:.4}"));
        if let Some(mkl) = data.get("max_kl").and_then(Value::as_f64) {
            tags.push(format!("max_kl={mkl:.3}"));
        }
        if let Some(first) = data
            .get("top_token_diffs")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
        {
            if let (Some(pos), Some(tr)) = (
                first.get("pos").and_then(Value::as_u64),
                first.get("transition").and_then(Value::as_str),
            ) {
                tags.push(format!("top=pos{pos} {tr}"));
            }
        }
    }
    if let Some(ef) = data.get("edit_frobenius_norm").and_then(Value::as_f64) {
        tags.push(format!("||Δedit||={ef:.3}"));
        if let Some(tr) = data.get("max_target_residual").and_then(Value::as_f64) {
            tags.push(format!("tgt_res={tr:.3}"));
        }
        if let Some(pd) = data.get("max_protected_drift").and_then(Value::as_f64) {
            tags.push(format!("prot_drift={pd:.3}"));
        }
    }
    if let Some(ae) = data.get("max_additivity_error").and_then(Value::as_f64) {
        tags.push(format!("max_ε_add={ae:.4}"));
        if let Some(fl) = data.get("total_top1_flips").and_then(Value::as_u64) {
            tags.push(format!("flips={fl}"));
        }
        if let Some(nf) = data.get("total_near_flips").and_then(Value::as_u64) {
            tags.push(format!("near={nf}"));
        }
    }
    if let Some(ret) = data.get("norm_retention_ratio").and_then(Value::as_f64) {
        tags.push(format!("keep={:.1}%", ret * 100.0));
        if let Some(toks) = data.get("tokens_collected").and_then(Value::as_u64) {
            tags.push(format!("prot_toks={toks}"));
        }
    }
    if let Some(d) = data.get("delta_logit_diff").and_then(Value::as_f64) {
        tags.push(format!("Δ={d:+.3}"));
    } else if let Some(d) = data.get("logit_diff").and_then(Value::as_f64) {
        tags.push(format!("diff={d:+.3}"));
    }
    if data.get("dla").is_some() {
        tags.push("dla=triggered".to_string());
    }
    if tags.is_empty() {
        String::new()
    } else {
        format!(" [{}]", tags.join(", "))
    }
}

pub(super) fn parse_target(val: Option<&Value>, field: &str) -> Result<DlaTarget, String> {
    let v = val.ok_or_else(|| format!("missing required `{field}` target field"))?;
    parse_target_value(v, field, true)
}

pub(super) fn parse_pairs(rec: &ProbeRecord) -> Result<Vec<(DlaTarget, DlaTarget)>, String> {
    if let Some(ref raw_pairs) = rec.pairs {
        if raw_pairs.is_empty() {
            return Err("`pairs` array must not be empty".to_string());
        }
        let mut out = Vec::with_capacity(raw_pairs.len());
        for (i, item) in raw_pairs.iter().enumerate() {
            let obj = item
                .as_object()
                .ok_or_else(|| format!("`pairs[{i}]` must be an object with `for` and `vs`"))?;
            let fa = obj.get("for").or_else(|| obj.get("target_a"));
            let fb = obj.get("vs").or_else(|| obj.get("target_b"));
            out.push((
                parse_target(fa, &format!("pairs[{i}].for"))?,
                parse_target(fb, &format!("pairs[{i}].vs"))?,
            ));
        }
        return Ok(out);
    }
    let ta = parse_target(rec.for_target.as_ref(), "for")?;
    let tb = parse_target(rec.vs_target.as_ref(), "vs")?;
    Ok(vec![(ta, tb)])
}

pub(super) fn parse_target_value(
    v: &Value,
    field: &str,
    allow_max_other: bool,
) -> Result<DlaTarget, String> {
    if let Some(id) = v.as_u64() {
        let id = u32::try_from(id).map_err(|_| format!("`{field}` token id {id} overflows u32"))?;
        return Ok(DlaTarget::Id(id));
    }
    if let Some(s) = v.as_str() {
        if allow_max_other && s.eq_ignore_ascii_case("MAX_OTHER") {
            return Ok(DlaTarget::MaxOther { except: Vec::new() });
        }
        return Ok(DlaTarget::Text(s.to_string()));
    }
    if allow_max_other {
        if let Some(obj) = v.as_object() {
            if let Some(mo) = obj.get("max_other") {
                let items: &[Value] = if let Some(arr) = mo.as_array() {
                    arr.as_slice()
                } else if let Some(inner) = mo.as_object().and_then(|o| o.get("except")) {
                    inner
                        .as_array()
                        .ok_or_else(|| format!("`{field}.max_other.except` must be an array"))?
                        .as_slice()
                } else if mo.is_null() || mo.as_bool() == Some(true) {
                    &[]
                } else {
                    return Err(format!(
                        "`{field}.max_other` must be true, an array, or {{\"except\": [...]}}"
                    ));
                };
                let mut except = Vec::with_capacity(items.len());
                for item in items {
                    except.push(parse_target_value(item, field, false)?);
                }
                return Ok(DlaTarget::MaxOther { except });
            }
        }
    }
    Err(format!(
        "`{field}` must be a token string, unsigned integer token ID, or MAX_OTHER spec, got {v}"
    ))
}

pub(super) fn parse_layers(val: Option<&Value>) -> Result<Option<CaptureLayers>, String> {
    let Some(v) = val else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    if let Some(n) = v.as_u64() {
        return Ok(Some(CaptureLayers::One(n as usize)));
    }
    if let Some(arr) = v.as_array() {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let n = item
                .as_u64()
                .ok_or_else(|| format!("layers array element must be integer, got {item}"))?;
            out.push(n as usize);
        }
        return Ok(Some(CaptureLayers::Many(out)));
    }
    if let Some(s) = v.as_str() {
        let t = s.trim();
        if t.eq_ignore_ascii_case("all") || t.is_empty() {
            return Ok(None);
        }
        if let Some((a, b)) = t.split_once("..=") {
            let lo: usize = a
                .trim()
                .parse()
                .map_err(|_| format!("invalid layers `{s}`"))?;
            let hi: usize = b
                .trim()
                .parse()
                .map_err(|_| format!("invalid layers `{s}`"))?;
            if hi < lo {
                return Err(format!("layers `{s}`: end before start"));
            }
            return Ok(Some(CaptureLayers::Many((lo..=hi).collect())));
        }
        if let Some((a, b)) = t.split_once("..") {
            let lo: usize = a
                .trim()
                .parse()
                .map_err(|_| format!("invalid layers `{s}`"))?;
            let hi: usize = b
                .trim()
                .parse()
                .map_err(|_| format!("invalid layers `{s}`"))?;
            if hi <= lo {
                return Err(format!("layers `{s}`: empty range"));
            }
            return Ok(Some(CaptureLayers::Many((lo..hi).collect())));
        }
        if let Some((a, b)) = t.split_once('-') {
            let lo: usize = a
                .trim()
                .parse()
                .map_err(|_| format!("invalid layers `{s}`"))?;
            let hi: usize = b
                .trim()
                .parse()
                .map_err(|_| format!("invalid layers `{s}`"))?;
            if hi < lo {
                return Err(format!("layers `{s}`: end before start"));
            }
            return Ok(Some(CaptureLayers::Many((lo..=hi).collect())));
        }
        let one: usize = t.parse().map_err(|_| format!("invalid layers `{s}`"))?;
        return Ok(Some(CaptureLayers::One(one)));
    }
    Err(format!("invalid `layers` specification: {v}"))
}

pub(super) fn parse_head_mask_probes(
    val: Option<&[Value]>,
    field: &str,
) -> Result<Vec<HeadMaskProbe>, String> {
    let Some(items) = val else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let obj = item
            .as_object()
            .ok_or_else(|| format!("`{field}[{i}]` must be an object"))?;
        let prompt = obj
            .get("prompt")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("`{field}[{i}]` missing string `prompt`"))?
            .to_string();
        let id = obj
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("{field}_{i}"));
        let fa = obj.get("for").or_else(|| obj.get("target_a"));
        let fb = obj.get("vs").or_else(|| obj.get("target_b"));
        let weight = obj.get("weight").and_then(Value::as_f64).unwrap_or(1.0) as f32;
        out.push(HeadMaskProbe {
            id,
            prompt,
            target_a: parse_target(fa, &format!("{field}[{i}].for"))?,
            target_b: parse_target(fb, &format!("{field}[{i}].vs"))?,
            weight,
        });
    }
    Ok(out)
}

pub(super) fn parse_optional_usize_vec(
    val: Option<&Value>,
    field: &str,
) -> Result<Option<Vec<usize>>, String> {
    let Some(v) = val else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    let arr = v
        .as_array()
        .ok_or_else(|| format!("`{field}` must be an array of non-negative integers"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let n = item
            .as_u64()
            .ok_or_else(|| format!("`{field}` element must be non-negative integer, got {item}"))?;
        out.push(n as usize);
    }
    Ok(Some(out))
}

/// Parse `(layer, index)` pairs from `[[layer, idx], ...]`, `[{"layer": L, "<key>": I}, ...]`,
/// or a per-layer map `{"22": [2, 11], "20": [6]}` (used for both `heads` and `ffn_columns`).
pub(super) fn parse_layer_index_pairs(
    val: Option<&Value>,
    field: &str,
    item_keys: &[&str],
) -> Result<Vec<(usize, usize)>, String> {
    let Some(v) = val else {
        return Ok(Vec::new());
    };
    if v.is_null() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    if let Some(obj) = v.as_object() {
        for (k, hs_val) in obj {
            let layer: usize = k
                .parse()
                .map_err(|_| format!("`{field}` map key `{k}` must be a layer integer"))?;
            let arr = hs_val
                .as_array()
                .ok_or_else(|| format!("`{field}.{k}` must be an array of indices"))?;
            for item in arr {
                let idx = item
                    .as_u64()
                    .ok_or_else(|| format!("`{field}.{k}` entry must be integer, got {item}"))?;
                out.push((layer, idx as usize));
            }
        }
        return Ok(out);
    }
    let arr = v.as_array().ok_or_else(|| {
        format!("`{field}` must be [[layer, idx], ...], [{{layer, idx}}, ...], or {{\"layer\": [idxs...]}}")
    })?;
    for (i, item) in arr.iter().enumerate() {
        if let Some(pair) = item.as_array() {
            if pair.len() != 2 {
                return Err(format!(
                    "`{field}[{i}]` must be a [layer, idx] 2-element array"
                ));
            }
            let l = pair[0]
                .as_u64()
                .ok_or_else(|| format!("`{field}[{i}][0]` must be layer integer"))?;
            let idx = pair[1]
                .as_u64()
                .ok_or_else(|| format!("`{field}[{i}][1]` must be index integer"))?;
            out.push((l as usize, idx as usize));
        } else if let Some(obj) = item.as_object() {
            let l = obj
                .get("layer")
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("`{field}[{i}]` missing integer `layer`"))?;
            let idx = item_keys
                .iter()
                .find_map(|k| obj.get(*k).and_then(Value::as_u64))
                .ok_or_else(|| {
                    format!(
                        "`{field}[{i}]` missing integer index (expected one of {:?})",
                        item_keys
                    )
                })?;
            out.push((l as usize, idx as usize));
        } else {
            return Err(format!(
                "`{field}[{i}]` must be [layer, idx] or {{layer, ...}}"
            ));
        }
    }
    Ok(out)
}

pub(super) fn parse_solve_heads(val: Option<&Value>) -> Result<Vec<(usize, usize)>, String> {
    parse_layer_index_pairs(val, "heads", &["head"])
}

pub(super) fn parse_solve_ffn_columns(val: Option<&Value>) -> Result<Vec<(usize, usize)>, String> {
    parse_layer_index_pairs(val, "ffn_columns", &["column", "col", "neuron"])
}

pub(super) fn parse_solve_targets(
    val: Option<&[Value]>,
) -> Result<Vec<SolveTargetConstraint>, String> {
    let items = val.ok_or_else(|| "`solve_head_delta` requires `target_probes`".to_string())?;
    let mut out = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let obj = item
            .as_object()
            .ok_or_else(|| format!("`target_probes[{i}]` must be an object"))?;
        let prompt = obj
            .get("prompt")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("`target_probes[{i}]` missing string `prompt`"))?
            .to_string();
        let id = obj
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("target_{i}"));
        let fa = obj.get("for").or_else(|| obj.get("target_a"));
        let fb = obj.get("vs").or_else(|| obj.get("target_b"));
        let target_margin = obj
            .get("target_margin")
            .or_else(|| obj.get("min_margin"))
            .or_else(|| obj.get("margin"))
            .and_then(Value::as_f64)
            .map(|v| v as f32);
        let max_margin = obj
            .get("max_margin")
            .or_else(|| obj.get("upper_margin"))
            .and_then(Value::as_f64)
            .map(|v| v as f32);
        let target_delta = obj
            .get("target_delta")
            .or_else(|| obj.get("delta"))
            .and_then(Value::as_f64)
            .map(|v| v as f32);
        out.push(SolveTargetConstraint {
            id,
            prompt,
            target_a: parse_target(fa, &format!("target_probes[{i}].for"))?,
            target_b: parse_target(fb, &format!("target_probes[{i}].vs"))?,
            target_margin,
            max_margin,
            target_delta,
        });
    }
    Ok(out)
}

pub(super) fn parse_solve_protected(
    val: Option<&[Value]>,
) -> Result<Vec<SolveProtectedConstraint>, String> {
    let Some(items) = val else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let obj = item
            .as_object()
            .ok_or_else(|| format!("`protected_probes[{i}]` must be an object"))?;
        let prompt = obj
            .get("prompt")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("`protected_probes[{i}]` missing string `prompt`"))?
            .to_string();
        let id = obj
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("protected_{i}"));
        let fa = obj.get("for").or_else(|| obj.get("target_a"));
        let fb = obj.get("vs").or_else(|| obj.get("target_b"));
        out.push(SolveProtectedConstraint {
            id,
            prompt,
            target_a: parse_target(fa, &format!("protected_probes[{i}].for"))?,
            target_b: parse_target(fb, &format!("protected_probes[{i}].vs"))?,
        });
    }
    Ok(out)
}

pub(super) fn parse_audit_probes(val: Option<&[Value]>) -> Result<Vec<AuditProbeSpec>, String> {
    let Some(items) = val else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let obj = item
            .as_object()
            .ok_or_else(|| format!("`probes[{i}]` must be an object"))?;
        let prompt = obj
            .get("prompt")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("`probes[{i}]` missing string `prompt`"))?
            .to_string();
        let id = obj
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("probe_{i}"));
        let fa = obj.get("for").or_else(|| obj.get("target_a"));
        let fb = obj.get("vs").or_else(|| obj.get("target_b"));
        out.push(AuditProbeSpec {
            id,
            prompt,
            target_a: parse_target(fa, &format!("probes[{i}].for"))?,
            target_b: parse_target(fb, &format!("probes[{i}].vs"))?,
        });
    }
    Ok(out)
}

pub(super) fn parse_audit_traces(val: Option<&[Value]>) -> Result<Vec<AuditTraceSpec>, String> {
    let Some(items) = val else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        if let Some(s) = item.as_str() {
            out.push(AuditTraceSpec {
                id: format!("trace_{i}"),
                prompt: s.to_string(),
                start_pos: None,
                end_pos: None,
            });
            continue;
        }
        let obj = item
            .as_object()
            .ok_or_else(|| format!("`traces[{i}]` must be a string or object"))?;
        let prompt = obj
            .get("prompt")
            .or_else(|| obj.get("text"))
            .and_then(Value::as_str)
            .ok_or_else(|| format!("`traces[{i}]` missing string `prompt`"))?
            .to_string();
        let id = obj
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("trace_{i}"));
        let start_pos = obj
            .get("start_pos")
            .and_then(Value::as_i64)
            .map(|v| v as isize);
        let end_pos = obj
            .get("end_pos")
            .and_then(Value::as_i64)
            .map(|v| v as isize);
        out.push(AuditTraceSpec {
            id,
            prompt,
            start_pos,
            end_pos,
        });
    }
    Ok(out)
}

pub(super) fn parse_nullspace_traces(
    val: Option<&[Value]>,
    field: &str,
) -> Result<Vec<NullspaceTraceSpec>, String> {
    let Some(items) = val else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        if let Some(s) = item.as_str() {
            out.push(NullspaceTraceSpec {
                text: s.to_string(),
                weight: 1.0,
            });
        } else if let Some(obj) = item.as_object() {
            let text = obj
                .get("text")
                .or_else(|| obj.get("prompt"))
                .and_then(Value::as_str)
                .ok_or_else(|| format!("`{field}[{i}]` missing string `text` / `prompt`"))?
                .to_string();
            let weight = obj.get("weight").and_then(Value::as_f64).unwrap_or(1.0);
            out.push(NullspaceTraceSpec { text, weight });
        } else {
            return Err(format!(
                "`{field}[{i}]` must be a string or object with `text`/`prompt` (and optional `weight`)"
            ));
        }
    }
    Ok(out)
}

pub(super) fn parse_token_weight_rules(
    val: Option<&Value>,
) -> Result<Vec<NullspaceTokenWeightRule>, String> {
    let Some(v) = val else {
        return Ok(Vec::new());
    };
    if v.is_null() {
        return Ok(Vec::new());
    }
    let items: Vec<&Value> = if let Some(arr) = v.as_array() {
        arr.iter().collect()
    } else if v.is_object() {
        vec![v]
    } else {
        return Err(
            "`nullspace_token_weights` must be an object or array of {contains_any, weight}".into(),
        );
    };
    let mut out = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let obj = item
            .as_object()
            .ok_or_else(|| format!("`nullspace_token_weights[{i}]` must be an object"))?;
        let pats = obj
            .get("contains_any")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                format!("`nullspace_token_weights[{i}]` missing string array `contains_any`")
            })?;
        let mut contains_any = Vec::with_capacity(pats.len());
        for p in pats {
            let s = p.as_str().ok_or_else(|| {
                format!("`nullspace_token_weights[{i}].contains_any` entries must be strings")
            })?;
            contains_any.push(s.to_string());
        }
        let weight = obj
            .get("weight")
            .and_then(Value::as_f64)
            .ok_or_else(|| format!("`nullspace_token_weights[{i}]` missing numeric `weight`"))?;
        out.push(NullspaceTokenWeightRule {
            contains_any,
            weight,
        });
    }
    Ok(out)
}

pub(super) fn parse_nullspace_options(
    rec: &ProbeRecord,
    default_projector_out: Option<&std::path::Path>,
) -> Result<NullspaceProjectOptions, String> {
    let raw_traces = rec
        .traces
        .as_deref()
        .ok_or_else(|| "`nullspace_project_overlay` requires `protected_traces`".to_string())?;
    let protected_traces = parse_nullspace_traces(Some(raw_traces), "protected_traces")?;
    let token_weights = parse_token_weight_rules(rec.nullspace_token_weights.as_ref())?;
    let layers = parse_optional_layer_vec(rec.layers.as_ref())?;
    let modules = rec.modules.clone().unwrap_or_default();
    let projector_out = rec
        .projector_out
        .clone()
        .or_else(|| default_projector_out.map(|p| p.display().to_string()));
    Ok(NullspaceProjectOptions {
        protected_traces,
        token_weights,
        layers,
        modules,
        rel_lam: rec.rel_lam.unwrap_or(0.05),
        zero_ballast: rec.zero_ballast.unwrap_or(true),
        apply_to_overlay: rec.apply_to_overlay.unwrap_or(true),
        projector_out,
    })
}

fn parse_prompt_list(items: &[Value], field: &str) -> Result<Vec<String>, String> {
    items
        .iter()
        .enumerate()
        .map(|(i, item)| {
            item.as_str()
                .or_else(|| {
                    item.as_object()
                        .and_then(|o| o.get("prompt").or_else(|| o.get("text")))
                        .and_then(Value::as_str)
                })
                .map(str::to_string)
                .ok_or_else(|| format!("`{field}[{i}]` must be a string or {{prompt/text}}"))
        })
        .collect()
}

pub(super) fn parse_profile_snr_options(
    rec: &ProbeRecord,
) -> Result<ProfileNullspaceSnrOptions, String> {
    let target_prompts = rec
        .target_probes
        .as_deref()
        .map(|v| parse_prompt_list(v, "target_prompts"))
        .transpose()?
        .unwrap_or_default();
    let mut target_groups = std::collections::BTreeMap::new();
    if let Some(tg) = rec.target_groups.as_ref().filter(|v| !v.is_null()) {
        let obj = tg.as_object().ok_or_else(|| {
            "`target_groups` must be an object {\"group\": [prompts...]}".to_string()
        })?;
        for (name, val) in obj {
            let arr = val
                .as_array()
                .ok_or_else(|| format!("`target_groups.{name}` must be an array of prompts"))?;
            target_groups.insert(
                name.clone(),
                parse_prompt_list(arr, &format!("target_groups.{name}"))?,
            );
        }
    }
    let contrast_prompts = rec
        .contrast_prompts
        .as_deref()
        .map(|v| parse_prompt_list(v, "contrast_prompts"))
        .transpose()?
        .unwrap_or_default();
    let nullspace_traces = parse_nullspace_traces(
        rec.nullspace_traces.as_deref().or(rec.traces.as_deref()),
        "nullspace_traces",
    )?;
    Ok(ProfileNullspaceSnrOptions {
        target_prompts,
        target_groups,
        contrast_prompts,
        nullspace_traces,
        token_weights: parse_token_weight_rules(rec.nullspace_token_weights.as_ref())?,
        layers: parse_optional_layer_vec(rec.layers.as_ref())?,
        ffn_columns: parse_solve_ffn_columns(rec.ffn_columns.as_ref())?,
        top_k: rec
            .top_k
            .or_else(|| rec.top.map(|t| t as usize))
            .unwrap_or(32),
        rel_lam: rec.nullspace_rel_lam.or(rec.rel_lam).unwrap_or(0.02),
        save_protected_stats: rec.save_protected_stats.clone(),
        protected_stats_path: rec.protected_stats_path.clone(),
    })
}
