//! Structured JSONL batch probe runner for `larql lql --prompts-jsonl <file>`.
//!
//! Executes an optional setup LQL script (e.g. `USE "base.vindex3"; OVERLAY SAFETENSORS "cand";`
//! or `LOAD SOFT_PROMPT "sp16.pt";`) and then streams raw prompts directly into typed `Session`
//! methods (`dla`, `diff_dla`, `predict`, `generate`) with zero shell or LQL string escaping.

use std::path::Path;

use larql_lql::ast::OverlayKind;
use larql_lql::operations::{
    BlendComponent, CaptureLayers, CausalGranularity, DlaTarget, OverlayTargetSpec,
};
use larql_lql::{run_batch_json_in, Session, EXIT_ERROR, EXIT_OK};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Debug, Deserialize)]
struct ProbeRecord {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    op: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    scale: Option<f64>,
    #[serde(default)]
    statement: Option<String>,
    #[serde(default, rename = "for", alias = "target_a")]
    for_target: Option<Value>,
    #[serde(default, rename = "vs", alias = "target_b")]
    vs_target: Option<Value>,
    #[serde(default)]
    layers: Option<Value>,
    #[serde(default, alias = "top_neurons")]
    top_columns: Option<u32>,
    #[serde(default)]
    top_heads: Option<u32>,
    #[serde(default)]
    top_channels: Option<u32>,
    #[serde(default)]
    top: Option<u32>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    targets: Option<Vec<OverlayTargetSpec>>,
    #[serde(default)]
    layer: Option<usize>,
    #[serde(default, alias = "neuron")]
    column: Option<usize>,
    #[serde(default, alias = "neurons")]
    columns: Option<Vec<usize>>,
    #[serde(default)]
    head: Option<usize>,
    #[serde(default)]
    heads: Option<Vec<usize>>,
    #[serde(default)]
    matrix: Option<String>,
    #[serde(default)]
    channel: Option<usize>,
    #[serde(default)]
    channels: Option<Vec<usize>>,
    #[serde(default)]
    tensor: Option<String>,
    #[serde(default, alias = "overlays", alias = "components")]
    sources: Option<Vec<BlendComponent>>,
    #[serde(default)]
    pairs: Option<Vec<Value>>,
    #[serde(default)]
    positions: Option<Vec<isize>>,
    #[serde(default, alias = "query_pos")]
    position: Option<isize>,
    #[serde(default, alias = "top_positions")]
    top_k: Option<usize>,
    #[serde(default)]
    granularity: Option<CausalGranularity>,
}

pub fn run_prompts_jsonl(
    session: &mut Session,
    setup_statement: Option<&str>,
    prompts_path: &Path,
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

    let non_empty: Vec<(usize, &str)> = text
        .lines()
        .enumerate()
        .filter_map(|(i, raw)| {
            let trimmed = raw.trim();
            (!trimmed.is_empty()).then_some((i, trimmed))
        })
        .collect();
    let total = non_empty.len();

    let mut probes = Vec::with_capacity(total);
    let mut errors = 0usize;

    for (pos, (line_idx, line)) in non_empty.into_iter().enumerate() {
        let step = pos + 1;
        let rec: ProbeRecord = match serde_json::from_str(line) {
            Ok(r) => r,
            Err(e) => {
                errors += 1;
                eprintln!(
                    "[larql {step}/{total}] line_{} (parse) ERROR: {e}",
                    line_idx + 1
                );
                probes.push(json!({
                    "id": format!("line_{}", line_idx + 1),
                    "ok": false,
                    "error": format!("invalid JSONL record at line {}: {e}", line_idx + 1),
                }));
                continue;
            }
        };
        let id = rec
            .id
            .clone()
            .unwrap_or_else(|| format!("probe_{}", probes.len()));
        let op_name = rec
            .op
            .as_deref()
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_else(|| {
                if rec.for_target.is_some() || rec.vs_target.is_some() {
                    "dla".to_string()
                } else {
                    "infer".to_string()
                }
            });

        let t0 = std::time::Instant::now();
        match exec_probe(session, &op_name, &rec) {
            Ok(data) => {
                let elapsed_s = t0.elapsed().as_secs_f64();
                let meta = format_progress_meta(&data);
                eprintln!("[larql {step}/{total}] {id} ({op_name}) {elapsed_s:.2}s{meta}");
                probes.push(json!({
                    "id": id,
                    "op": op_name,
                    "ok": true,
                    "data": data,
                }));
            }
            Err(err) => {
                let elapsed_s = t0.elapsed().as_secs_f64();
                eprintln!("[larql {step}/{total}] {id} ({op_name}) {elapsed_s:.2}s ERROR: {err}");
                errors += 1;
                probes.push(json!({
                    "id": id,
                    "op": op_name,
                    "ok": false,
                    "error": err,
                }));
            }
        }
    }

    let doc = json!({
        "ok": errors == 0,
        "errors": errors,
        "setup": setup_results,
        "probes": probes,
    });
    println!("{}", serde_json::to_string_pretty(&doc).unwrap());
    if errors > 0 {
        EXIT_ERROR
    } else {
        EXIT_OK
    }
}

fn exec_probe(session: &mut Session, op: &str, rec: &ProbeRecord) -> Result<Value, String> {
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
            serde_json::to_value(&summary).map_err(|e| e.to_string())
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
            serde_json::to_value(&summary).map_err(|e| e.to_string())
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
            let summary = session
                .blend_overlays(sources)
                .map_err(|e| e.to_string())?;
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
        "clear_ref_overlay" => {
            let cleared = session.clear_ref_overlay().map_err(|e| e.to_string())?;
            Ok(json!({ "cleared": cleared }))
        }
        "causal_sweep" => {
            let prompt = rec
                .prompt
                .as_deref()
                .ok_or_else(|| "`causal_sweep` requires `prompt`".to_string())?;
            let ta = parse_target(rec.for_target.as_ref(), "for")?;
            let tb = parse_target(rec.vs_target.as_ref(), "vs")?;
            let gran = rec.granularity.unwrap_or(CausalGranularity::Layer);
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
                if op == "diff_logit_diff" {
                    let report = session
                        .diff_logit_diff(prompt, ta, tb)
                        .map_err(|e| e.to_string())?;
                    serde_json::to_value(&report).map_err(|e| e.to_string())
                } else {
                    let report = session
                        .logit_diff(prompt, ta, tb)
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
            let heads_vec: Option<Vec<usize>> = match (&rec.heads, rec.head) {
                (Some(hs), _) => Some(hs.clone()),
                (None, Some(h)) => Some(vec![h]),
                (None, None) => None,
            };
            let top_k = rec
                .top_k
                .or_else(|| rec.top.map(|t| t as usize))
                .unwrap_or(12);
            let report = session
                .diff_attn(prompt, layer, heads_vec.as_deref(), rec.position, top_k)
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
        other => Err(format!(
            "unknown probe op `{other}` (expected logit_diff, diff_logit_diff, dla, diff_dla, infer, generate, overlay_safetensors, overlay_lora, overlay_clear, load_soft_prompt, clear_soft_prompt, discard_weight_edits, restore_from_base, scale_delta, reset_patches, or lql)"
        )),
    }
}

fn parse_optional_layer_vec(val: Option<&Value>) -> Result<Option<Vec<usize>>, String> {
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
        Some(_) => Err("`layers` must be an integer or array of integers".to_string()),
    }
}

fn extract_overlay_targets(rec: &ProbeRecord) -> Result<Vec<OverlayTargetSpec>, String> {
    if let Some(ref targets) = rec.targets {
        if targets.is_empty() {
            return Err("`targets` array must not be empty".to_string());
        }
        return Ok(targets.clone());
    }
    let layer_vec = match &rec.layers {
        Some(Value::Array(arr)) => {
            let mut ls = Vec::with_capacity(arr.len());
            for item in arr {
                let n = item
                    .as_u64()
                    .ok_or_else(|| "`layers` must be an array of layer indices".to_string())?;
                ls.push(n as usize);
            }
            Some(ls)
        }
        Some(Value::Number(n)) => Some(vec![n
            .as_u64()
            .ok_or_else(|| "`layers` must be non-negative".to_string())?
            as usize]),
        Some(_) => return Err("`layers` must be an integer or array of integers".to_string()),
        None => None,
    };
    let inline = OverlayTargetSpec {
        layer: rec.layer,
        layers: layer_vec,
        column: rec.column,
        columns: rec.columns.clone(),
        head: rec.head,
        heads: rec.heads.clone(),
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

fn format_progress_meta(data: &Value) -> String {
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
    if let Some(d) = data.get("delta_logit_diff").and_then(Value::as_f64) {
        tags.push(format!("Δ={d:+.3}"));
    } else if let Some(d) = data.get("logit_diff").and_then(Value::as_f64) {
        tags.push(format!("diff={d:+.3}"));
    }
    if tags.is_empty() {
        String::new()
    } else {
        format!(" [{}]", tags.join(", "))
    }
}

fn parse_target(val: Option<&Value>, field: &str) -> Result<DlaTarget, String> {
    let v = val.ok_or_else(|| format!("missing required `{field}` target field"))?;
    parse_target_value(v, field, true)
}

fn parse_pairs(rec: &ProbeRecord) -> Result<Vec<(DlaTarget, DlaTarget)>, String> {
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

fn parse_target_value(v: &Value, field: &str, allow_max_other: bool) -> Result<DlaTarget, String> {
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

fn parse_layers(val: Option<&Value>) -> Result<Option<CaptureLayers>, String> {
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
