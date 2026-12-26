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
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use larql_lql::operations::{SeqKlTeacher, V3ReadOnlyView};
use larql_lql::Session;
use serde_json::{json, Value};

use super::lql_batch::exec_probe;
use super::lql_batch_parse::{
    format_progress_meta, parse_layers, parse_optional_usize_vec, parse_pairs, parse_target,
};
use super::lql_batch_record::{
    parse_attn_probe_spec, parse_attn_spans, parse_compare_baseline, parse_conditional_dla,
    parse_resume_dla_spec, ProbeRecord,
};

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
                | "diff_resume_dla"
                | "infer"
                | "predict"
                | "generate"
                | "diff_attn"
                | "diff_seq_kl"
        )
}

/// Pure read-only single-prompt ops supported by [`V3ReadOnlyView`] for parallel
/// independent-subtree execution (`--batch-workers > 1`).
fn is_parallel_read_only_op(op_name: &str, rec: &ProbeRecord) -> bool {
    rec.prompt.is_some()
        && matches!(
            op_name,
            "logit_diff"
                | "diff_logit_diff"
                | "dla"
                | "diff_dla"
                | "diff_resume_dla"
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
/// Upper bound on concurrent subtree workers to prevent unbounded OS thread spawning.
pub(super) const MAX_BATCH_WORKERS: usize = 64;

pub(super) fn execute_planned_items(
    session: &mut Session,
    items: Vec<ParsedBatchItem>,
    default_head_mask_out: Option<&Path>,
    default_projector_out: Option<&Path>,
    stream_jsonl: bool,
    workers: usize,
) -> (Vec<Value>, usize) {
    let total = items.len();
    let eff_workers = workers.clamp(1, MAX_BATCH_WORKERS);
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
                eff_workers,
                &mut errors,
            );
            emit_result(val, idx, stream_jsonl, &mut slots);
            idx += 1;
            continue;
        }

        let seg_start = idx;
        let first_parallel = eff_workers > 1
            && matches!(
                &items[idx],
                ParsedBatchItem::Valid { op_name, rec, .. } if is_parallel_read_only_op(op_name, rec)
            );
        while idx < items.len() {
            let ok = matches!(
                &items[idx],
                ParsedBatchItem::Valid { op_name, rec, .. }
                    if is_reorderable_prompt_op(op_name, rec)
                        && (eff_workers <= 1
                            || is_parallel_read_only_op(op_name, rec) == first_parallel)
            );
            if !ok {
                break;
            }
            idx += 1;
        }
        let seg = &items[seg_start..idx];

        let (order, subtrees, shared_nodes, est_saved) = if seg.len() >= 2 {
            let prompts: Vec<&str> = seg
                .iter()
                .map(|it| match it {
                    ParsedBatchItem::Valid { rec, .. } => rec.prompt.as_deref().unwrap_or(""),
                    ParsedBatchItem::ParseError { .. } => "",
                })
                .collect();
            match session.plan_batch_prefix_trie(&prompts) {
                Ok(plan) => {
                    let shared_nodes = plan.shared_prefixes.len();
                    let est_saved = plan.estimated_tokens_saved;
                    if !plan.shared_prefixes.is_empty() {
                        let splits: Vec<Vec<u32>> =
                            plan.shared_prefixes.into_iter().map(|(p, _)| p).collect();
                        session.set_planned_prefixes(splits);
                    }
                    (plan.execution_order, plan.subtrees, shared_nodes, est_saved)
                }
                Err(_) => (
                    (0..seg.len()).collect(),
                    vec![(0..seg.len()).collect()],
                    0,
                    0,
                ),
            }
        } else {
            (
                (0..seg.len()).collect(),
                vec![(0..seg.len()).collect()],
                0,
                0,
            )
        };

        let all_parallel_ops = seg.iter().all(|it| {
            matches!(
                it,
                ParsedBatchItem::Valid { op_name, rec, .. } if is_parallel_read_only_op(op_name, rec)
            )
        });
        let can_parallel = eff_workers > 1 && subtrees.len() >= 2 && all_parallel_ops;
        let has_diff_op = seg.iter().any(|it| {
            matches!(
                it,
                ParsedBatchItem::Valid { op_name, rec, .. }
                    if op_name.starts_with("diff_")
                        || rec.attn_spans.is_some()
                        || rec.resume_dla_if.is_some()
            )
        });
        let parallel_view = if can_parallel {
            session.v3_read_only_view(has_diff_op).ok()
        } else {
            None
        };

        if shared_nodes > 0 || parallel_view.is_some() {
            let active_w = if parallel_view.is_some() {
                eff_workers.min(subtrees.len())
            } else {
                1
            };
            eprintln!(
                "[larql trie] planned {} probes -> {} shared LCP node(s), {} subtrees (workers={}), ~{} prompt tokens shared",
                seg.len(),
                shared_nodes,
                subtrees.len(),
                active_w,
                est_saved
            );
        }

        if let Some(view) = parallel_view {
            run_parallel_subtrees(
                view,
                seg,
                &subtrees,
                eff_workers,
                &mut step,
                total,
                stream_jsonl,
                &mut slots,
                &mut errors,
            );
        } else {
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
                    eff_workers,
                    &mut errors,
                );
                emit_result(val, orig_index, stream_jsonl, &mut slots);
            }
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

#[allow(clippy::too_many_arguments)]
fn run_parallel_subtrees(
    view: V3ReadOnlyView<'_>,
    seg: &[ParsedBatchItem],
    subtrees: &[Vec<usize>],
    workers: usize,
    step: &mut usize,
    total: usize,
    stream_jsonl: bool,
    slots: &mut [Option<Value>],
    errors: &mut usize,
) {
    let n_threads = workers.clamp(1, MAX_BATCH_WORKERS).min(subtrees.len());
    let next_subtree = AtomicUsize::new(0);
    let step_counter = AtomicUsize::new(*step);
    let err_counter = AtomicUsize::new(0);
    let stdout_lock = Mutex::new(());
    let collected: Mutex<Vec<(usize, Value)>> = Mutex::new(Vec::new());

    std::thread::scope(|scope| {
        for _ in 0..n_threads {
            let next_ref = &next_subtree;
            let step_ref = &step_counter;
            let err_ref = &err_counter;
            let out_lock = &stdout_lock;
            let col_ref = &collected;
            scope.spawn(move || {
                let mut local_out: Vec<(usize, Value)> = Vec::new();
                loop {
                    let st_idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if st_idx >= subtrees.len() {
                        break;
                    }
                    // Execute each subtree strictly sequentially so intra-subtree LCP
                    // snapshots are guaranteed to warm before sibling prompts arrive.
                    for &local_idx in &subtrees[st_idx] {
                        let ParsedBatchItem::Valid {
                            orig_index,
                            id,
                            op_name,
                            rec,
                        } = &seg[local_idx]
                        else {
                            continue;
                        };
                        let t0 = std::time::Instant::now();
                        let res = exec_read_only_probe(&view, op_name, rec);
                        let elapsed_s = t0.elapsed().as_secs_f64();
                        let cur_step = step_ref.fetch_add(1, Ordering::Relaxed) + 1;
                        let val = match res {
                            Ok(data) => {
                                let meta = format_progress_meta(&data);
                                eprintln!(
                                    "[larql {cur_step}/{total}] {id} ({op_name}) {elapsed_s:.2}s{meta}"
                                );
                                json!({
                                    "id": id,
                                    "op": op_name,
                                    "ok": true,
                                    "step": cur_step,
                                    "total": total,
                                    "elapsed_ms": elapsed_s * 1000.0,
                                    "data": data,
                                })
                            }
                            Err(err) => {
                                eprintln!(
                                    "[larql {cur_step}/{total}] {id} ({op_name}) {elapsed_s:.2}s ERROR: {err}"
                                );
                                err_ref.fetch_add(1, Ordering::Relaxed);
                                json!({
                                    "id": id,
                                    "op": op_name,
                                    "ok": false,
                                    "step": cur_step,
                                    "total": total,
                                    "elapsed_ms": elapsed_s * 1000.0,
                                    "error": err,
                                })
                            }
                        };
                        if stream_jsonl {
                            let line = serde_json::to_string(&val).unwrap();
                            let _guard = out_lock.lock().unwrap_or_else(|e| e.into_inner());
                            println!("{line}");
                            let _ = std::io::stdout().flush();
                        } else {
                            local_out.push((*orig_index, val));
                        }
                    }
                }
                if !local_out.is_empty() {
                    col_ref
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .extend(local_out);
                }
            });
        }
    });

    *step = step_counter.load(Ordering::Relaxed);
    *errors += err_counter.load(Ordering::Relaxed);
    if !stream_jsonl {
        for (orig_index, val) in collected.into_inner().unwrap_or_else(|e| e.into_inner()) {
            if let Some(slot) = slots.get_mut(orig_index) {
                *slot = Some(val);
            }
        }
    }
}

fn exec_read_only_probe(
    view: &V3ReadOnlyView<'_>,
    op: &str,
    rec: &ProbeRecord,
) -> Result<Value, String> {
    let prompt = rec
        .prompt
        .as_deref()
        .ok_or_else(|| format!("`{op}` requires `prompt`"))?;
    match op {
        "logit_diff" | "diff_logit_diff" => {
            if rec.pairs.is_some() || rec.positions.is_some() {
                if rec.dla_if.is_some() || rec.attn_spans.is_some() || rec.resume_dla_if.is_some() {
                    return Err(format!(
                        "`{op}` does not support `dla_if`/`attn_spans`/`resume_dla_if` together with multi-pair `pairs`/`positions`"
                    ));
                }
                let pairs = parse_pairs(rec)?;
                if op == "diff_logit_diff" {
                    let report = view
                        .diff_logit_diff_multi(prompt, &pairs, rec.positions.as_deref())
                        .map_err(|e| e.to_string())?;
                    serde_json::to_value(&report).map_err(|e| e.to_string())
                } else {
                    let report = view
                        .logit_diff_multi(prompt, &pairs, rec.positions.as_deref())
                        .map_err(|e| e.to_string())?;
                    serde_json::to_value(&report).map_err(|e| e.to_string())
                }
            } else {
                let ta = parse_target(rec.for_target.as_ref(), "for")?;
                let tb = parse_target(rec.vs_target.as_ref(), "vs")?;
                let cond = parse_conditional_dla(rec)?;
                let attn_probe = parse_attn_probe_spec(rec)?;
                let resume_dla = parse_resume_dla_spec(rec)?;
                if op == "diff_logit_diff" {
                    let report = view
                        .diff_logit_diff_with_resume_dla(
                            prompt,
                            ta,
                            tb,
                            cond.as_ref(),
                            attn_probe.as_ref(),
                            resume_dla.as_ref(),
                        )
                        .map_err(|e| e.to_string())?;
                    serde_json::to_value(&report).map_err(|e| e.to_string())
                } else {
                    let report = view
                        .logit_diff_with_resume_dla(
                            prompt,
                            ta,
                            tb,
                            cond.as_ref(),
                            attn_probe.as_ref(),
                            resume_dla.as_ref(),
                        )
                        .map_err(|e| e.to_string())?;
                    serde_json::to_value(&report).map_err(|e| e.to_string())
                }
            }
        }
        "diff_seq_kl" => {
            let teacher = rec.teacher.unwrap_or(SeqKlTeacher::Candidate);
            let top_k = rec
                .top_k
                .or_else(|| rec.top.map(|t| t as usize))
                .unwrap_or(15);
            let top_tokens = rec.top_tokens.unwrap_or(5);
            let buckets = rec.buckets.unwrap_or(8);
            let include_per_token = rec.include_per_token.unwrap_or(true);
            let compare_against = parse_compare_baseline(rec.compare_against.as_deref())?;
            let dla_top_k_flips = rec.dla_top_k_flips.unwrap_or(0);
            let dla_layers = parse_layers(rec.layers.as_ref())?;
            let report = view
                .diff_seq_kl_with_options(
                    prompt,
                    rec.start_pos,
                    rec.end_pos,
                    teacher,
                    top_k,
                    top_tokens,
                    buckets,
                    include_per_token,
                    compare_against,
                    dla_top_k_flips,
                    dla_layers.as_ref(),
                    rec.top_columns,
                    rec.top_heads,
                    rec.top_channels,
                )
                .map_err(|e| e.to_string())?;
            serde_json::to_value(&report).map_err(|e| e.to_string())
        }
        "dla" | "diff_dla" | "diff_resume_dla" => {
            let ta = parse_target(rec.for_target.as_ref(), "for")?;
            let tb = parse_target(rec.vs_target.as_ref(), "vs")?;
            let layers = parse_layers(rec.layers.as_ref())?;
            if op == "diff_resume_dla" {
                let report = view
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
                serde_json::to_value(&report).map_err(|e| e.to_string())
            } else if op == "diff_dla" {
                let report = view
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
                let report = view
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
            let report = view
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
        other => Err(format!("unsupported read-only parallel op `{other}`")),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_single_item(
    session: &mut Session,
    item: &ParsedBatchItem,
    step: usize,
    total: usize,
    default_head_mask_out: Option<&Path>,
    default_projector_out: Option<&Path>,
    default_workers: usize,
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
                default_workers,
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
