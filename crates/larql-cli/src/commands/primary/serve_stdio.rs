//! Persistent stdin/stdout NDJSON / JSON-RPC 2.0 worker (`larql serve-stdio`).
//!
//! Keeps one bound VINDEX3 container and its resident Base operands, prefix-trie cache,
//! and `--base-cache`/`--ref-cache` handles hot in memory across unlimited probe/batch
//! requests — eliminating process startup and vindex mmap overhead for training loops and
//! hyperparameter sweeps.
//!
//! stdout is strictly reserved for one-JSON-object-per-line responses; all progress and
//! diagnostic messages go to stderr.
//!
//! Supported request shapes (newline-delimited JSON on stdin):
//! 1. JSON-RPC 2.0 (`{"jsonrpc":"2.0","id":1,"method":"<name>","params":...}`):
//!    - `"ping"` — liveness + current worker config
//!    - `"probe"` — execute one [`ProbeRecord`] (`params`)
//!    - `"batch"` — execute an array of [`ProbeRecord`]s (`params` or `params.probes`) with
//!      upfront contiguous-segment prefix-trie planning, returning results in input order
//!    - `"lql"` — execute raw LQL statement(s) (`params` string or `params.statement`)
//!    - `"config"` — update live session settings (`sim_bf16`, `base_cache`, `ref_cache`,
//!      `representation_source`)
//!    - `"shutdown"` / `"exit"` — acknowledge and terminate cleanly with exit code 0
//! 2. Direct shorthand [`ProbeRecord`] line (no `"method"` field, e.g.
//!    `{"id":"p1","op":"logit_diff",...}`) — executes identically to `--prompts-jsonl`.

use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

use larql_lql::{run_batch_structured_json_in as run_batch_json_in, Session};
use serde_json::{json, Value};

use super::lql_batch::exec_probe;
use super::lql_batch_plan::{
    execute_planned_items, resolve_op_name, ParsedBatchItem, MAX_BATCH_WORKERS,
};
use super::lql_batch_record::ProbeRecord;
use super::lql_session;

#[derive(clap::Args)]
pub struct ServeStdioArgs {
    /// Optional VINDEX3 container path (or cached model name) to bind immediately via `USE`
    /// before entering the stdin/stdout request loop.
    #[arg(value_name = "VINDEX")]
    pub vindex: Option<PathBuf>,

    /// Where a VINDEX3 container bound by `USE` may take its execution representation from
    /// (`stored`, `auto`, or `transient`). Falls back to `LARQL_LQL_REPRESENTATION_SOURCE`.
    #[arg(long)]
    pub representation_source: Option<String>,

    /// Optional persistent directory for caching immutable Base hidden states, Base DLA reports,
    /// dirty-prefix KV snapshots, and frozen-prefix layer checkpoints.
    #[arg(long, value_name = "DIR")]
    pub base_cache: Option<PathBuf>,

    /// Optional persistent directory for caching Reference-overlay states (`set_ref_overlay`).
    #[arg(long, value_name = "DIR")]
    pub ref_cache: Option<PathBuf>,

    /// Emulate GPU `bf16` residual rounding between every layer.
    #[arg(long)]
    pub sim_bf16: bool,

    /// Optional default JSON output path for `suggest_head_mask` ops.
    #[arg(long, value_name = "FILE")]
    pub head_mask_out: Option<PathBuf>,

    /// Optional default `.safetensors` output path for `nullspace_project_overlay` ops.
    #[arg(long, value_name = "FILE")]
    pub projector_out: Option<PathBuf>,

    /// Optional LQL setup statement(s) executed once at startup (after binding `vindex` if set).
    #[arg(long, value_name = "LQL")]
    pub setup: Option<String>,

    /// Default number of parallel worker threads for independent top-level prefix-trie subtrees
    /// during `batch` RPC calls (`1` = sequential, `2..=64` = concurrent subtrees; overridable
    /// per-request via `params.workers` or live via `config.batch_workers`).
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u16).range(1..=64))]
    pub batch_workers: u16,
}

fn escape_lql_str(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn write_json_line(out: &mut impl Write, val: &Value) -> io::Result<()> {
    serde_json::to_writer(&mut *out, val).map_err(io::Error::other)?;
    out.write_all(b"\n")?;
    out.flush()
}

fn rpc_ok(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

fn rpc_err(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message.into(),
        },
    })
}

pub fn run(args: ServeStdioArgs) -> Result<(), Box<dyn std::error::Error>> {
    let mut session = lql_session::session_with(args.representation_source.as_deref(), None)?;
    let mut current_rep = args
        .representation_source
        .clone()
        .or_else(|| std::env::var(lql_session::REPRESENTATION_SOURCE_ENV).ok())
        .unwrap_or_else(|| "stored".to_string());
    let mut current_sim_bf16 = args.sim_bf16;
    let mut current_batch_workers = usize::from(args.batch_workers).clamp(1, MAX_BATCH_WORKERS);

    if let Some(ref cache_dir) = args.base_cache {
        session.set_base_cache_dir(Some(cache_dir.clone()));
    }
    if let Some(ref ref_dir) = args.ref_cache {
        session.set_ref_cache_dir(Some(ref_dir.clone()));
    }
    if args.sim_bf16 {
        session.set_sim_bf16(true);
    }

    if let Some(ref vindex) = args.vindex {
        let stmt = format!(
            r#"USE "{}";"#,
            escape_lql_str(&vindex.display().to_string())
        );
        let outcome = run_batch_json_in(&mut session, &stmt);
        if outcome.errors > 0 || outcome.contract_violations > 0 {
            return Err(format!("serve-stdio startup USE failed: {:?}", outcome.results).into());
        }
    }
    if let Some(stmt) = args
        .setup
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let outcome = run_batch_json_in(&mut session, stmt);
        if outcome.errors > 0 || outcome.contract_violations > 0 {
            return Err(
                format!("serve-stdio startup --setup failed: {:?}", outcome.results).into(),
            );
        }
    }

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(e) => return Err(format!("serve-stdio stdin read error: {e}").into()),
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                write_json_line(
                    &mut out,
                    &rpc_err(Value::Null, -32700, format!("Parse error: {e}")),
                )?;
                continue;
            }
        };

        let Some(obj) = parsed.as_object() else {
            write_json_line(
                &mut out,
                &rpc_err(Value::Null, -32600, "Invalid Request: expected JSON object"),
            )?;
            continue;
        };

        if let Some(method_val) = obj.get("method") {
            let id = obj.get("id").cloned().unwrap_or(Value::Null);
            let Some(method) = method_val.as_str() else {
                write_json_line(
                    &mut out,
                    &rpc_err(id, -32600, "Invalid Request: `method` must be a string"),
                )?;
                continue;
            };
            let params = obj.get("params");
            let (resp, should_exit) = dispatch_rpc(
                &mut session,
                &mut current_rep,
                &mut current_sim_bf16,
                &mut current_batch_workers,
                id,
                method,
                params,
                args.head_mask_out.as_deref(),
                args.projector_out.as_deref(),
            );
            write_json_line(&mut out, &resp)?;
            if should_exit {
                break;
            }
        } else {
            // Shorthand ProbeRecord mode (100% compatible with `--prompts-jsonl` lines).
            let resp = dispatch_shorthand_probe(
                &mut session,
                parsed,
                args.head_mask_out.as_deref(),
                args.projector_out.as_deref(),
                current_batch_workers,
            );
            write_json_line(&mut out, &resp)?;
        }
    }

    out.flush()?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dispatch_rpc(
    session: &mut Session,
    current_rep: &mut String,
    current_sim_bf16: &mut bool,
    current_batch_workers: &mut usize,
    id: Value,
    method: &str,
    params: Option<&Value>,
    head_mask_out: Option<&Path>,
    projector_out: Option<&Path>,
) -> (Value, bool) {
    match method {
        "ping" => (
            rpc_ok(
                id,
                json!({
                    "ok": true,
                    "service": "larql serve-stdio",
                    "version": env!("CARGO_PKG_VERSION"),
                    "representation_source": current_rep.as_str(),
                    "sim_bf16": *current_sim_bf16,
                    "batch_workers": *current_batch_workers,
                }),
            ),
            false,
        ),
        "shutdown" | "exit" => (rpc_ok(id, json!({ "shutdown": true })), true),
        "config" => {
            let Some(obj) = params.and_then(Value::as_object) else {
                return (
                    rpc_err(id, -32602, "`config` requires a JSON object `params`"),
                    false,
                );
            };
            let next_sim_bf16 = match obj.get("sim_bf16") {
                None => None,
                Some(v) => match v.as_bool() {
                    Some(b) => Some(b),
                    None => {
                        return (
                            rpc_err(id, -32602, "`config.sim_bf16` must be a boolean"),
                            false,
                        );
                    }
                },
            };
            let next_base_cache = match obj.get("base_cache") {
                None => None,
                Some(v) if v.is_null() => Some(None),
                Some(v) => match v.as_str() {
                    Some(s) => Some(Some(PathBuf::from(s))),
                    None => {
                        return (
                            rpc_err(id, -32602, "`config.base_cache` must be a string or null"),
                            false,
                        );
                    }
                },
            };
            let next_ref_cache = match obj.get("ref_cache") {
                None => None,
                Some(v) if v.is_null() => Some(None),
                Some(v) => match v.as_str() {
                    Some(s) => Some(Some(PathBuf::from(s))),
                    None => {
                        return (
                            rpc_err(id, -32602, "`config.ref_cache` must be a string or null"),
                            false,
                        );
                    }
                },
            };
            let next_rep = match obj.get("representation_source") {
                None => None,
                Some(v) => {
                    let Some(s) = v.as_str() else {
                        return (
                            rpc_err(
                                id,
                                -32602,
                                "`config.representation_source` must be a string",
                            ),
                            false,
                        );
                    };
                    match lql_session::parse_representation_source(s) {
                        Ok(src) => Some((src, s.trim().to_string())),
                        Err(e) => return (rpc_err(id, -32602, e), false),
                    }
                }
            };
            let next_batch_workers = match obj.get("batch_workers") {
                None => None,
                Some(v) => match v.as_u64().and_then(|n| usize::try_from(n).ok()) {
                    Some(n) if (1..=MAX_BATCH_WORKERS).contains(&n) => Some(n),
                    _ => {
                        return (
                            rpc_err(
                                id,
                                -32602,
                                format!(
                                    "`config.batch_workers` must be an integer in 1..={MAX_BATCH_WORKERS}"
                                ),
                            ),
                            false,
                        );
                    }
                },
            };
            if let Some(b) = next_sim_bf16 {
                session.set_sim_bf16(b);
                *current_sim_bf16 = b;
            }
            if let Some(dir_opt) = next_base_cache {
                session.set_base_cache_dir(dir_opt);
            }
            if let Some(dir_opt) = next_ref_cache {
                session.set_ref_cache_dir(dir_opt);
            }
            if let Some((src, label)) = next_rep {
                session.set_representation_source(src);
                *current_rep = label;
            }
            if let Some(w) = next_batch_workers {
                *current_batch_workers = w;
            }
            (
                rpc_ok(
                    id,
                    json!({
                        "ok": true,
                        "representation_source": current_rep.as_str(),
                        "sim_bf16": *current_sim_bf16,
                        "batch_workers": *current_batch_workers,
                    }),
                ),
                false,
            )
        }
        "lql" => {
            let stmt = params.and_then(|p| {
                p.as_str()
                    .or_else(|| p.get("statement").and_then(Value::as_str))
            });
            let Some(stmt) = stmt else {
                return (
                    rpc_err(
                        id,
                        -32602,
                        "`lql` requires `params` string or `params.statement`",
                    ),
                    false,
                );
            };
            let t0 = std::time::Instant::now();
            let outcome = run_batch_json_in(session, stmt);
            let mut val = outcome.to_json_value();
            if let Some(obj) = val.as_object_mut() {
                obj.insert(
                    "elapsed_ms".to_string(),
                    json!(t0.elapsed().as_secs_f64() * 1000.0),
                );
            }
            (rpc_ok(id, val), false)
        }
        "probe" => {
            let Some(p) = params else {
                return (
                    rpc_err(id, -32602, "`probe` requires `params` object"),
                    false,
                );
            };
            let rec: ProbeRecord = match serde_json::from_value(p.clone()) {
                Ok(r) => r,
                Err(e) => {
                    return (
                        rpc_err(id, -32602, format!("invalid probe params: {e}")),
                        false,
                    );
                }
            };
            let op_name = resolve_op_name(&rec);
            let t0 = std::time::Instant::now();
            match exec_probe(
                session,
                &op_name,
                &rec,
                head_mask_out,
                projector_out,
                *current_batch_workers,
            ) {
                Ok(data) => (
                    rpc_ok(
                        id,
                        json!({
                            "op": op_name,
                            "data": data,
                            "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
                        }),
                    ),
                    false,
                ),
                Err(e) => (rpc_err(id, -32000, e), false),
            }
        }
        "batch" => {
            let batch_workers = match params.and_then(|p| p.get("workers")) {
                None => *current_batch_workers,
                Some(v) => match v.as_u64().and_then(|n| usize::try_from(n).ok()) {
                    Some(n) if (1..=MAX_BATCH_WORKERS).contains(&n) => n,
                    _ => {
                        return (
                            rpc_err(
                                id,
                                -32602,
                                format!(
                                    "`batch.workers` must be an integer in 1..={MAX_BATCH_WORKERS}"
                                ),
                            ),
                            false,
                        );
                    }
                },
            };
            let arr = params.and_then(|p| {
                p.as_array()
                    .or_else(|| p.get("probes").and_then(Value::as_array))
            });
            let Some(arr) = arr else {
                return (
                    rpc_err(
                        id,
                        -32602,
                        "`batch` requires `params` array or `params.probes` array",
                    ),
                    false,
                );
            };
            let t0 = std::time::Instant::now();
            let mut items = Vec::with_capacity(arr.len());
            for (i, raw) in arr.iter().enumerate() {
                match serde_json::from_value::<ProbeRecord>(raw.clone()) {
                    Ok(rec) => {
                        let item_id = rec.id.clone().unwrap_or_else(|| format!("probe_{i}"));
                        let op_name = resolve_op_name(&rec);
                        items.push(ParsedBatchItem::Valid {
                            orig_index: i,
                            id: item_id,
                            op_name,
                            rec,
                        });
                    }
                    Err(e) => {
                        items.push(ParsedBatchItem::ParseError {
                            orig_index: i,
                            line_num: i + 1,
                            err: e.to_string(),
                        });
                    }
                }
            }
            let (probes, errors) = execute_planned_items(
                session,
                items,
                head_mask_out,
                projector_out,
                false,
                batch_workers,
            );
            (
                rpc_ok(
                    id,
                    json!({
                        "ok": errors == 0,
                        "errors": errors,
                        "probes": probes,
                        "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
                    }),
                ),
                false,
            )
        }
        other => (
            rpc_err(id, -32601, format!("Method not found: `{other}`")),
            false,
        ),
    }
}

fn dispatch_shorthand_probe(
    session: &mut Session,
    raw: Value,
    head_mask_out: Option<&Path>,
    projector_out: Option<&Path>,
    default_workers: usize,
) -> Value {
    let raw_id = raw.get("id").cloned().unwrap_or(Value::Null);
    let rec: ProbeRecord = match serde_json::from_value(raw) {
        Ok(r) => r,
        Err(e) => {
            return json!({
                "id": raw_id,
                "ok": false,
                "error": format!("invalid probe record: {e}"),
            });
        }
    };
    let op_name = resolve_op_name(&rec);
    let t0 = std::time::Instant::now();
    match exec_probe(
        session,
        &op_name,
        &rec,
        head_mask_out,
        projector_out,
        default_workers,
    ) {
        Ok(data) => json!({
            "id": raw_id,
            "op": op_name,
            "ok": true,
            "data": data,
            "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
        }),
        Err(e) => json!({
            "id": raw_id,
            "op": op_name,
            "ok": false,
            "error": e,
            "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
        }),
    }
}
