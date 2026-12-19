//! Upfront batch prefix-trie segment planner and executor for `larql lql --prompts-jsonl`
//! and `larql serve-stdio` batch requests.
//!
//! Partitions a list of parsed probe records at every state-mutating barrier (`overlay_*`,
//! `set_ref_overlay`, `load_soft_prompt`, `lql`, weight edits, exports, parse errors),
//! pre-tokenizes each contiguous read-only prompt segment, sorts it lexicographically by
//! prefix trie, installs internal LCP split points on the `Session`, executes in trie order,
//! and restores original record ordering in the returned JSON results.

use std::io::Write;
use std::path::Path;

use larql_lql::Session;
use serde_json::{json, Value};

use super::lql_batch::exec_probe;
use super::lql_batch_parse::format_progress_meta;
use super::lql_batch_record::ProbeRecord;

pub(super) enum ParsedBatchItem {
    Valid {
        orig_index: usize,
        id: String,
        op_name: String,
        rec: ProbeRecord,
    },
    ParseError {
        orig_index: usize,
        line_num: usize,
        err: String,
    },
}

/// Pure read-only single-prompt ops whose execution order within a contiguous segment
/// cannot affect any other probe's numerical output and benefits from prefix-trie sharing.
fn is_reorderable_prompt_op(op_name: &str, rec: &ProbeRecord) -> bool {
    rec.prompt.is_some()
        && matches!(
            op_name,
            "logit_diff"
                | "diff_logit_diff"
                | "dla"
                | "diff_dla"
                | "infer"
                | "predict"
                | "generate"
                | "diff_attn"
                | "diff_seq_kl"
        )
}

/// Resolve the default operation name for a parsed [`ProbeRecord`].
pub(super) fn resolve_op_name(rec: &ProbeRecord) -> String {
    rec.op
        .as_deref()
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| {
            if rec.for_target.is_some() || rec.vs_target.is_some() {
                "dla".to_string()
            } else {
                "infer".to_string()
            }
        })
}

/// Parse non-empty JSONL lines into [`ParsedBatchItem`]s ready for trie-planned execution.
pub(super) fn parse_jsonl_items(text: &str) -> Vec<ParsedBatchItem> {
    let mut items = Vec::new();
    for (line_idx, raw) in text.lines().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let orig_index = items.len();
        match serde_json::from_str::<ProbeRecord>(trimmed) {
            Ok(rec) => {
                let id = rec
                    .id
                    .clone()
                    .unwrap_or_else(|| format!("probe_{orig_index}"));
                let op_name = resolve_op_name(&rec);
                items.push(ParsedBatchItem::Valid {
                    orig_index,
                    id,
                    op_name,
                    rec,
                });
            }
            Err(e) => {
                items.push(ParsedBatchItem::ParseError {
                    orig_index,
                    line_num: line_idx + 1,
                    err: e.to_string(),
                });
            }
        }
    }
    items
}

/// Execute parsed probe items with upfront contiguous-segment prefix-trie planning.
///
/// In non-streaming mode, returns `(probes_in_original_order, error_count)`.
/// In streaming mode (`stream_jsonl = true`), flushes each probe result line immediately
/// to stdout as it completes and returns `(Vec::new(), error_count)`.
pub(super) fn execute_planned_items(
    session: &mut Session,
    items: Vec<ParsedBatchItem>,
    default_head_mask_out: Option<&Path>,
    default_projector_out: Option<&Path>,
    stream_jsonl: bool,
) -> (Vec<Value>, usize) {
    let total = items.len();
    let mut slots: Vec<Option<Value>> = if stream_jsonl {
        Vec::new()
    } else {
        vec![None; total]
    };
    let mut errors = 0usize;
    let mut step = 0usize;

    // Partition into contiguous segments: either a batch of reorderable read-only prompt ops
    // or a single barrier/mutating/parse-error item.
    let mut idx = 0usize;
    while idx < items.len() {
        let reorderable = matches!(
            &items[idx],
            ParsedBatchItem::Valid { op_name, rec, .. } if is_reorderable_prompt_op(op_name, rec)
        );
        if !reorderable {
            step += 1;
            let val = run_single_item(
                session,
                &items[idx],
                step,
                total,
                default_head_mask_out,
                default_projector_out,
                &mut errors,
            );
            emit_result(val, idx, stream_jsonl, &mut slots);
            idx += 1;
            continue;
        }

        let seg_start = idx;
        while idx < items.len() {
            let ok = matches!(
                &items[idx],
                ParsedBatchItem::Valid { op_name, rec, .. } if is_reorderable_prompt_op(op_name, rec)
            );
            if !ok {
                break;
            }
            idx += 1;
        }
        let seg = &items[seg_start..idx];

        let order: Vec<usize> = if seg.len() >= 2 {
            let prompts: Vec<&str> = seg
                .iter()
                .map(|it| match it {
                    ParsedBatchItem::Valid { rec, .. } => rec.prompt.as_deref().unwrap_or(""),
                    ParsedBatchItem::ParseError { .. } => "",
                })
                .collect();
            match session.plan_batch_prefix_trie(&prompts) {
                Ok(plan) => {
                    if !plan.shared_prefixes.is_empty() {
                        eprintln!(
                            "[larql trie] planned {} probes -> {} shared LCP node(s), ~{} prompt tokens shared",
                            seg.len(),
                            plan.shared_prefixes.len(),
                            plan.estimated_tokens_saved
                        );
                        let splits: Vec<Vec<u32>> =
                            plan.shared_prefixes.into_iter().map(|(p, _)| p).collect();
                        session.set_planned_prefixes(splits);
                    }
                    plan.execution_order
                }
                Err(_) => (0..seg.len()).collect(),
            }
        } else {
            (0..seg.len()).collect()
        };

        for local_idx in order {
            step += 1;
            let item = &seg[local_idx];
            let orig_index = match item {
                ParsedBatchItem::Valid { orig_index, .. }
                | ParsedBatchItem::ParseError { orig_index, .. } => *orig_index,
            };
            let val = run_single_item(
                session,
                item,
                step,
                total,
                default_head_mask_out,
                default_projector_out,
                &mut errors,
            );
            emit_result(val, orig_index, stream_jsonl, &mut slots);
        }
        session.clear_planned_prefixes();
    }

    let probes = if stream_jsonl {
        Vec::new()
    } else {
        slots.into_iter().flatten().collect()
    };
    (probes, errors)
}

fn run_single_item(
    session: &mut Session,
    item: &ParsedBatchItem,
    step: usize,
    total: usize,
    default_head_mask_out: Option<&Path>,
    default_projector_out: Option<&Path>,
    errors: &mut usize,
) -> Value {
    match item {
        ParsedBatchItem::ParseError { line_num, err, .. } => {
            *errors += 1;
            eprintln!("[larql {step}/{total}] line_{line_num} (parse) ERROR: {err}");
            json!({
                "id": format!("line_{line_num}"),
                "ok": false,
                "error": format!("invalid JSONL record at line {line_num}: {err}"),
            })
        }
        ParsedBatchItem::Valid {
            id, op_name, rec, ..
        } => {
            let t0 = std::time::Instant::now();
            match exec_probe(
                session,
                op_name,
                rec,
                default_head_mask_out,
                default_projector_out,
            ) {
                Ok(data) => {
                    let elapsed_s = t0.elapsed().as_secs_f64();
                    let meta = format_progress_meta(&data);
                    eprintln!("[larql {step}/{total}] {id} ({op_name}) {elapsed_s:.2}s{meta}");
                    json!({
                        "id": id,
                        "op": op_name,
                        "ok": true,
                        "step": step,
                        "total": total,
                        "elapsed_ms": elapsed_s * 1000.0,
                        "data": data,
                    })
                }
                Err(err) => {
                    let elapsed_s = t0.elapsed().as_secs_f64();
                    eprintln!(
                        "[larql {step}/{total}] {id} ({op_name}) {elapsed_s:.2}s ERROR: {err}"
                    );
                    *errors += 1;
                    json!({
                        "id": id,
                        "op": op_name,
                        "ok": false,
                        "step": step,
                        "total": total,
                        "elapsed_ms": elapsed_s * 1000.0,
                        "error": err,
                    })
                }
            }
        }
    }
}

fn emit_result(val: Value, orig_index: usize, stream_jsonl: bool, slots: &mut [Option<Value>]) {
    if stream_jsonl {
        println!("{}", serde_json::to_string(&val).unwrap());
        let _ = std::io::stdout().flush();
    } else if let Some(slot) = slots.get_mut(orig_index) {
        *slot = Some(val);
    }
}
