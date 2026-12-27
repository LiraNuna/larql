//! Automated paired `P->F` first-divergence `DIFF DLA` (`diff_trace_divergence`) and shared
//! corpus-level culprit aggregation across diverging items (`diff_trace_divergence`,
//! `diff_rollout` with `dla_at_first_divergence: true`, and `diff_seq_kl` with `dla_top_k_flips`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use serde::Serialize;

use super::dla_diff::{
    DlaChannelDelta, DlaColumnDelta, DlaDiffReport, DlaHeadDelta, DlaLayerDelta,
};
use super::prefix_plan::plan_prefix_trie_order;
use super::ref_overlay::{first_dirty_layer_between, resolve_diff_baseline, CompareBaseline};
use super::{encode_raw_prompt, prepared_operands_for_session};
use crate::ast::{CaptureLayers, DlaTarget};
use crate::error::LqlError;
use crate::executor::Session;

/// One paired `(prompt, ref_completion, cand_completion)` trace item for first-divergence DLA.
#[derive(Debug, Clone)]
pub struct TraceDivergenceItem {
    pub id: String,
    pub prompt: String,
    pub ref_completion: String,
    pub cand_completion: String,
}

/// Options controlling [`Session::diff_trace_divergence`].
#[derive(Debug, Clone)]
pub struct DiffTraceDivergenceOptions {
    pub items: Vec<TraceDivergenceItem>,
    pub compare_against: CompareBaseline,
    pub layers: Option<CaptureLayers>,
    pub top_columns: Option<u32>,
    pub top_heads: Option<u32>,
    pub top_channels: Option<u32>,
    pub top_culprits: usize,
    pub include_item_dla: bool,
    pub workers: usize,
}

impl Default for DiffTraceDivergenceOptions {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            compare_against: CompareBaseline::Ref,
            layers: None,
            top_columns: Some(16),
            top_heads: Some(16),
            top_channels: Some(8),
            top_culprits: 20,
            include_item_dla: false,
            workers: 1,
        }
    }
}

/// Aggregated layer-sublayer (`operator` or `ffn`) failure driver across a corpus of divergences.
#[derive(Debug, Clone, Serialize)]
pub struct CulpritLayerRow {
    pub layer: usize,
    pub component: &'static str,
    pub mixer: &'static str,
    pub items_seen: usize,
    pub positive_count: usize,
    pub sum_delta: f64,
    pub mean_delta: f64,
    pub sum_abs_delta: f64,
    pub max_delta: f32,
}

/// Aggregated attention head, FFN column, or ShortConv channel failure driver across divergences.
#[derive(Debug, Clone, Serialize)]
pub struct CulpritUnitRow {
    pub layer: usize,
    pub unit: usize,
    pub items_seen: usize,
    pub positive_count: usize,
    pub sum_delta: f64,
    pub mean_delta: f64,
    pub sum_weight_term: f64,
    pub sum_act_term: f64,
    pub sum_abs_delta: f64,
    pub max_delta: f32,
}

/// Corpus-level ranked culprit summary aggregated over one or more `FOR cand_tok VS ref_tok`
/// `DIFF DLA` reports (positive `delta` = pushes Candidate toward the failing/divergent token).
#[derive(Debug, Clone, Default, Serialize)]
pub struct DivergenceCulpritSummary {
    pub items_attributed: usize,
    pub mean_delta_logit_diff: f64,
    pub layers: Vec<CulpritLayerRow>,
    pub heads: Vec<CulpritUnitRow>,
    pub columns: Vec<CulpritUnitRow>,
    pub channels: Vec<CulpritUnitRow>,
}

/// Per-item outcome inside [`DiffTraceDivergenceReport`].
#[derive(Debug, Clone, Serialize)]
pub struct TraceDivergenceItemReport {
    pub id: String,
    pub status: &'static str,
    pub prompt_tokens: usize,
    pub ref_total_tokens: usize,
    pub cand_total_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_div_pos: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_div_offset: Option<isize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_token_id: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_token: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cand_token_id: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cand_token: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_logit_diff: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidate_logit_diff: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta_logit_diff: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resume_layer: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_layers: Vec<DlaLayerDelta>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_heads: Vec<DlaHeadDelta>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_columns: Vec<DlaColumnDelta>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_channels: Vec<DlaChannelDelta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dla: Option<DlaDiffReport>,
}

/// Structured output of [`Session::diff_trace_divergence`].
#[derive(Debug, Clone, Serialize)]
pub struct DiffTraceDivergenceReport {
    pub compare_against: CompareBaseline,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_source: Option<String>,
    pub workers_used: usize,
    pub items_total: usize,
    pub items_diverged: usize,
    pub items_identical: usize,
    pub items_attributed: usize,
    pub culprits: DivergenceCulpritSummary,
    pub items: Vec<TraceDivergenceItemReport>,
    pub elapsed_ms: f64,
}

/// Aggregate a corpus-level ranked culprit table over `DIFF DLA` reports (`FOR cand VS ref`).
pub(crate) fn aggregate_divergence_culprits(
    reports: &[&DlaDiffReport],
    top_k: usize,
) -> DivergenceCulpritSummary {
    let n = reports.len();
    if n == 0 {
        return DivergenceCulpritSummary::default();
    }
    let mean_delta_logit_diff = reports
        .iter()
        .map(|r| r.delta_logit_diff as f64)
        .sum::<f64>()
        / n as f64;

    struct LayerAcc {
        mixer: &'static str,
        items_seen: usize,
        positive_count: usize,
        sum_delta: f64,
        sum_abs_delta: f64,
        max_delta: f32,
    }
    struct UnitAcc {
        items_seen: usize,
        positive_count: usize,
        sum_delta: f64,
        sum_weight_term: f64,
        sum_act_term: f64,
        sum_abs_delta: f64,
        max_delta: f32,
    }

    let mut layer_map: BTreeMap<(usize, &'static str), LayerAcc> = BTreeMap::new();
    let mut head_map: BTreeMap<(usize, usize), UnitAcc> = BTreeMap::new();
    let mut col_map: BTreeMap<(usize, usize), UnitAcc> = BTreeMap::new();
    let mut chan_map: BTreeMap<(usize, usize), UnitAcc> = BTreeMap::new();

    let update_unit = |map: &mut BTreeMap<(usize, usize), UnitAcc>,
                       layer: usize,
                       unit: usize,
                       delta: f32,
                       wt: f32,
                       at: f32| {
        let e = map.entry((layer, unit)).or_insert(UnitAcc {
            items_seen: 0,
            positive_count: 0,
            sum_delta: 0.0,
            sum_weight_term: 0.0,
            sum_act_term: 0.0,
            sum_abs_delta: 0.0,
            max_delta: f32::NEG_INFINITY,
        });
        e.items_seen += 1;
        if delta > 0.0 {
            e.positive_count += 1;
        }
        e.sum_delta += delta as f64;
        e.sum_weight_term += wt as f64;
        e.sum_act_term += at as f64;
        e.sum_abs_delta += (delta as f64).abs();
        if delta > e.max_delta {
            e.max_delta = delta;
        }
    };

    for rep in reports {
        for ld in &rep.layer_deltas {
            for (comp, d) in [
                ("operator", ld.delta_operator_dla),
                ("ffn", ld.delta_ffn_dla),
            ] {
                let e = layer_map.entry((ld.layer, comp)).or_insert(LayerAcc {
                    mixer: ld.mixer,
                    items_seen: 0,
                    positive_count: 0,
                    sum_delta: 0.0,
                    sum_abs_delta: 0.0,
                    max_delta: f32::NEG_INFINITY,
                });
                e.items_seen += 1;
                if d > 0.0 {
                    e.positive_count += 1;
                }
                e.sum_delta += d as f64;
                e.sum_abs_delta += (d as f64).abs();
                if d > e.max_delta {
                    e.max_delta = d;
                }
            }
        }
        for hd in &rep.head_deltas {
            update_unit(
                &mut head_map,
                hd.layer,
                hd.head,
                hd.delta,
                hd.weight_term,
                hd.act_term,
            );
        }
        for cd in &rep.column_deltas {
            update_unit(
                &mut col_map,
                cd.layer,
                cd.column,
                cd.delta,
                cd.weight_term,
                cd.act_term,
            );
        }
        for ch in &rep.channel_deltas {
            update_unit(
                &mut chan_map,
                ch.layer,
                ch.channel,
                ch.delta,
                ch.weight_term,
                ch.act_term,
            );
        }
    }

    let mut layers: Vec<CulpritLayerRow> = layer_map
        .into_iter()
        .map(|((layer, component), acc)| CulpritLayerRow {
            layer,
            component,
            mixer: acc.mixer,
            items_seen: acc.items_seen,
            positive_count: acc.positive_count,
            sum_delta: acc.sum_delta,
            mean_delta: acc.sum_delta / n as f64,
            sum_abs_delta: acc.sum_abs_delta,
            max_delta: if acc.max_delta.is_finite() {
                acc.max_delta
            } else {
                0.0
            },
        })
        .collect();
    layers.sort_by(|a, b| {
        b.sum_delta
            .max(0.0)
            .total_cmp(&a.sum_delta.max(0.0))
            .then_with(|| b.sum_abs_delta.total_cmp(&a.sum_abs_delta))
            .then_with(|| a.layer.cmp(&b.layer))
    });

    let finish_units = |map: BTreeMap<(usize, usize), UnitAcc>| -> Vec<CulpritUnitRow> {
        let mut rows: Vec<CulpritUnitRow> = map
            .into_iter()
            .map(|((layer, unit), acc)| CulpritUnitRow {
                layer,
                unit,
                items_seen: acc.items_seen,
                positive_count: acc.positive_count,
                sum_delta: acc.sum_delta,
                mean_delta: acc.sum_delta / n as f64,
                sum_weight_term: acc.sum_weight_term,
                sum_act_term: acc.sum_act_term,
                sum_abs_delta: acc.sum_abs_delta,
                max_delta: if acc.max_delta.is_finite() {
                    acc.max_delta
                } else {
                    0.0
                },
            })
            .collect();
        rows.sort_by(|a, b| {
            b.sum_delta
                .max(0.0)
                .total_cmp(&a.sum_delta.max(0.0))
                .then_with(|| b.sum_abs_delta.total_cmp(&a.sum_abs_delta))
                .then_with(|| a.layer.cmp(&b.layer))
                .then_with(|| a.unit.cmp(&b.unit))
        });
        if top_k > 0 {
            rows.truncate(top_k);
        }
        rows
    };

    if top_k > 0 {
        layers.truncate(top_k);
    }

    DivergenceCulpritSummary {
        items_attributed: n,
        mean_delta_logit_diff,
        layers,
        heads: finish_units(head_map),
        columns: finish_units(col_map),
        channels: finish_units(chan_map),
    }
}

/// Find the exact first differing token index `t*` between `ref_ids` and `cand_ids`.
pub(crate) fn find_first_token_divergence(ref_ids: &[u32], cand_ids: &[u32]) -> Option<usize> {
    let min_len = ref_ids.len().min(cand_ids.len());
    for t in 0..min_len {
        if ref_ids[t] != cand_ids[t] {
            return Some(t);
        }
    }
    (ref_ids.len() != cand_ids.len()).then_some(min_len)
}

impl Session {
    /// Automatically locate the exact first token divergence `t*` across paired
    /// `(prompt, ref_completion, cand_completion)` traces, run `DIFF DLA (Cand - Ref)` for
    /// `cand_tok` vs `ref_tok` at `t*` (reusing prefix-trie KV snapshots & frozen-prefix layer
    /// checkpoints), and aggregate a corpus-level ranked culprit table of layers, heads, FFN
    /// columns, and ShortConv channels.
    pub fn diff_trace_divergence(
        &self,
        opts: &DiffTraceDivergenceOptions,
    ) -> Result<DiffTraceDivergenceReport, LqlError> {
        if opts.items.is_empty() {
            return Err(LqlError::Execution(
                "diff_trace_divergence requires at least one trace item".into(),
            ));
        }
        let start = std::time::Instant::now();
        let view = self.v3_read_only_raw("DIFF TRACE DIVERGENCE")?;
        let (runtime, tokenizer, overlay, bos_token, prepared_cache) = (
            view.runtime,
            view.tokenizer,
            view.overlay,
            view.bos_token,
            view.prepared_cache,
        );

        let ref_state = resolve_diff_baseline(runtime, prepared_cache, opts.compare_against)?;
        let (cand_ops, cand_overrides, cand_key) =
            prepared_operands_for_session(runtime, overlay, prepared_cache)?;

        // If comparing against `resume_ref` with no explicit `layers`, auto-select unlocked layers
        // `dirty_layer..num_layers` (matching `diff_dla_against_resume_ref`).
        let auto_layers: Option<CaptureLayers> = if opts.layers.is_none()
            && opts.compare_against == CompareBaseline::ResumeRef
        {
            let soft_prompt = prepared_cache.soft_prompt();
            let n_layers = runtime.plan().layers.len();
            if soft_prompt.is_some() || cand_key.is_none() {
                None
            } else if cand_key.as_ref() == Some(&ref_state.key) {
                (n_layers > 0).then(|| CaptureLayers::One(n_layers - 1))
            } else {
                match first_dirty_layer_between(
                    runtime,
                    &cand_ops,
                    cand_overrides.as_ref(),
                    cand_key.as_ref(),
                    &ref_state,
                ) {
                    Some(l) if l < n_layers => Some(CaptureLayers::Many((l..n_layers).collect())),
                    Some(_) if n_layers > 0 => Some(CaptureLayers::One(n_layers - 1)),
                    _ => None,
                }
            }
        } else {
            None
        };
        let eff_layers = opts.layers.as_ref().or(auto_layers.as_ref());

        struct PlannedItem {
            orig_idx: usize,
            prompt_tokens: usize,
            ref_total_tokens: usize,
            cand_total_tokens: usize,
            div_pos: usize,
            prefix_ids: Vec<u32>,
            ref_tok: u32,
            cand_tok: u32,
        }

        let n_items = opts.items.len();
        let mut results: Vec<Option<TraceDivergenceItemReport>> = vec![None; n_items];
        let mut planned: Vec<PlannedItem> = Vec::new();
        let mut items_diverged = 0usize;
        let mut items_identical = 0usize;

        for (i, item) in opts.items.iter().enumerate() {
            let prompt_ids = encode_raw_prompt(tokenizer, &item.prompt, bos_token)?;
            let ref_full_str = format!("{}{}", item.prompt, item.ref_completion);
            let cand_full_str = format!("{}{}", item.prompt, item.cand_completion);
            let ref_ids = encode_raw_prompt(tokenizer, &ref_full_str, bos_token)?;
            let cand_ids = encode_raw_prompt(tokenizer, &cand_full_str, bos_token)?;

            match find_first_token_divergence(&ref_ids, &cand_ids) {
                None => {
                    items_identical += 1;
                    results[i] = Some(TraceDivergenceItemReport {
                        id: item.id.clone(),
                        status: "identical",
                        prompt_tokens: prompt_ids.len(),
                        ref_total_tokens: ref_ids.len(),
                        cand_total_tokens: cand_ids.len(),
                        first_div_pos: None,
                        completion_div_offset: None,
                        ref_token_id: None,
                        ref_token: None,
                        cand_token_id: None,
                        cand_token: None,
                        base_logit_diff: None,
                        candidate_logit_diff: None,
                        delta_logit_diff: None,
                        resume_layer: None,
                        top_layers: Vec::new(),
                        top_heads: Vec::new(),
                        top_columns: Vec::new(),
                        top_channels: Vec::new(),
                        dla: None,
                    });
                }
                Some(0) => {
                    items_diverged += 1;
                    results[i] = Some(TraceDivergenceItemReport {
                        id: item.id.clone(),
                        status: "prompt_diverged_at_0",
                        prompt_tokens: prompt_ids.len(),
                        ref_total_tokens: ref_ids.len(),
                        cand_total_tokens: cand_ids.len(),
                        first_div_pos: Some(0),
                        completion_div_offset: Some(-(prompt_ids.len() as isize)),
                        ref_token_id: ref_ids.first().copied(),
                        ref_token: ref_ids
                            .first()
                            .and_then(|&t| tokenizer.decode(&[t], false).ok()),
                        cand_token_id: cand_ids.first().copied(),
                        cand_token: cand_ids
                            .first()
                            .and_then(|&t| tokenizer.decode(&[t], false).ok()),
                        base_logit_diff: None,
                        candidate_logit_diff: None,
                        delta_logit_diff: None,
                        resume_layer: None,
                        top_layers: Vec::new(),
                        top_heads: Vec::new(),
                        top_columns: Vec::new(),
                        top_channels: Vec::new(),
                        dla: None,
                    });
                }
                Some(t_star) => {
                    items_diverged += 1;
                    if let (Some(&rtok), Some(&ctok)) = (ref_ids.get(t_star), cand_ids.get(t_star))
                    {
                        planned.push(PlannedItem {
                            orig_idx: i,
                            prompt_tokens: prompt_ids.len(),
                            ref_total_tokens: ref_ids.len(),
                            cand_total_tokens: cand_ids.len(),
                            div_pos: t_star,
                            prefix_ids: ref_ids[..t_star].to_vec(),
                            ref_tok: rtok,
                            cand_tok: ctok,
                        });
                    } else {
                        results[i] = Some(TraceDivergenceItemReport {
                            id: item.id.clone(),
                            status: "length_mismatch_only",
                            prompt_tokens: prompt_ids.len(),
                            ref_total_tokens: ref_ids.len(),
                            cand_total_tokens: cand_ids.len(),
                            first_div_pos: Some(t_star),
                            completion_div_offset: Some(
                                t_star as isize - prompt_ids.len() as isize,
                            ),
                            ref_token_id: ref_ids.get(t_star).copied(),
                            ref_token: ref_ids
                                .get(t_star)
                                .and_then(|&t| tokenizer.decode(&[t], false).ok()),
                            cand_token_id: cand_ids.get(t_star).copied(),
                            cand_token: cand_ids
                                .get(t_star)
                                .and_then(|&t| tokenizer.decode(&[t], false).ok()),
                            base_logit_diff: None,
                            candidate_logit_diff: None,
                            delta_logit_diff: None,
                            resume_layer: None,
                            top_layers: Vec::new(),
                            top_heads: Vec::new(),
                            top_columns: Vec::new(),
                            top_channels: Vec::new(),
                            dla: None,
                        });
                    }
                }
            }
        }

        let mut attributed_dlas: Vec<Option<DlaDiffReport>> = vec![None; planned.len()];
        let mut workers_used = 1usize;

        if !planned.is_empty() {
            let prefix_seqs: Vec<Vec<u32>> = planned.iter().map(|p| p.prefix_ids.clone()).collect();
            let trie = plan_prefix_trie_order(&prefix_seqs);
            let splits: Vec<Vec<u32>> = trie.shared_prefixes.into_iter().map(|(p, _)| p).collect();
            let _splits_guard = (!splits.is_empty())
                .then(|| prepared_cache.prefix().set_planned_splits_guard(splits));
            let subtrees = trie.subtrees;
            workers_used = opts.workers.clamp(1, subtrees.len().clamp(1, 16));

            let run_one = |pi: usize| -> Result<DlaDiffReport, LqlError> {
                let p = &planned[pi];
                view.diff_dla_against_ref_state_ids(
                    &ref_state,
                    p.prefix_ids.clone(),
                    DlaTarget::Id(p.cand_tok),
                    DlaTarget::Id(p.ref_tok),
                    eff_layers,
                    opts.top_columns,
                    opts.top_heads,
                    opts.top_channels,
                    None,
                )
            };

            let exec_res: Result<(), LqlError> = if workers_used <= 1 || subtrees.len() <= 1 {
                let mut err = None;
                for pi in trie.execution_order {
                    match run_one(pi) {
                        Ok(rep) => attributed_dlas[pi] = Some(rep),
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    }
                }
                match err {
                    Some(e) => Err(e),
                    None => Ok(()),
                }
            } else {
                let next_st = AtomicUsize::new(0);
                let slots: Vec<Mutex<Option<Result<DlaDiffReport, LqlError>>>> =
                    (0..planned.len()).map(|_| Mutex::new(None)).collect();
                std::thread::scope(|scope| {
                    for _ in 0..workers_used {
                        let next_ref = &next_st;
                        let st_ref = &subtrees;
                        let slots_ref = &slots;
                        let run_ref = &run_one;
                        scope.spawn(move || loop {
                            let si = next_ref.fetch_add(1, Ordering::Relaxed);
                            if si >= st_ref.len() {
                                break;
                            }
                            for &pi in &st_ref[si] {
                                let res = run_ref(pi);
                                *slots_ref[pi].lock().unwrap_or_else(|e| e.into_inner()) =
                                    Some(res);
                            }
                        });
                    }
                });
                let mut first_err: Option<LqlError> = None;
                for (pi, slot) in slots.into_iter().enumerate() {
                    match slot.into_inner().unwrap_or_else(|e| e.into_inner()) {
                        Some(Ok(rep)) => attributed_dlas[pi] = Some(rep),
                        Some(Err(e)) => {
                            if first_err.is_none() {
                                first_err = Some(e);
                            }
                        }
                        None => {
                            if first_err.is_none() {
                                first_err = Some(LqlError::Execution(
                                    "diff_trace_divergence missing worker result".into(),
                                ));
                            }
                        }
                    }
                }
                match first_err {
                    Some(e) => Err(e),
                    None => Ok(()),
                }
            };
            drop(_splits_guard);
            exec_res?;
        }

        let dla_refs: Vec<&DlaDiffReport> = attributed_dlas.iter().flatten().collect();
        let culprits = aggregate_divergence_culprits(&dla_refs, opts.top_culprits);
        let items_attributed = dla_refs.len();

        for (p, dla_opt) in planned.into_iter().zip(attributed_dlas) {
            let dla = dla_opt.expect("populated DLA report");
            let mut top_layers = dla.layer_deltas.clone();
            top_layers.sort_by(|a, b| {
                b.delta_layer_dla
                    .abs()
                    .total_cmp(&a.delta_layer_dla.abs())
                    .then_with(|| a.layer.cmp(&b.layer))
            });
            top_layers.truncate(5);
            let top_heads = dla.head_deltas.iter().take(5).cloned().collect();
            let top_columns = dla.column_deltas.iter().take(5).cloned().collect();
            let top_channels = dla.channel_deltas.iter().take(5).cloned().collect();

            results[p.orig_idx] = Some(TraceDivergenceItemReport {
                id: opts.items[p.orig_idx].id.clone(),
                status: "attributed",
                prompt_tokens: p.prompt_tokens,
                ref_total_tokens: p.ref_total_tokens,
                cand_total_tokens: p.cand_total_tokens,
                first_div_pos: Some(p.div_pos),
                completion_div_offset: Some(p.div_pos as isize - p.prompt_tokens as isize),
                ref_token_id: Some(p.ref_tok),
                ref_token: Some(dla.target_b.clone()),
                cand_token_id: Some(p.cand_tok),
                cand_token: Some(dla.target_a.clone()),
                base_logit_diff: Some(dla.base_logit_diff),
                candidate_logit_diff: Some(dla.candidate_logit_diff),
                delta_logit_diff: Some(dla.delta_logit_diff),
                resume_layer: dla.resume_layer,
                top_layers,
                top_heads,
                top_columns,
                top_channels,
                dla: opts.include_item_dla.then_some(dla),
            });
        }

        Ok(DiffTraceDivergenceReport {
            compare_against: opts.compare_against,
            ref_source: ref_state.ref_source,
            workers_used,
            items_total: n_items,
            items_diverged,
            items_identical,
            items_attributed,
            culprits,
            items: results
                .into_iter()
                .map(|r| r.expect("populated divergence item"))
                .collect(),
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_first_token_divergence_handles_match_mismatch_and_prefix() {
        assert_eq!(find_first_token_divergence(&[1, 2, 3], &[1, 2, 3]), None);
        assert_eq!(find_first_token_divergence(&[1, 2, 3], &[1, 9, 3]), Some(1));
        assert_eq!(find_first_token_divergence(&[1, 2], &[1, 2, 3]), Some(2));
        assert_eq!(find_first_token_divergence(&[5, 2], &[1, 2]), Some(0));
    }

    #[test]
    fn aggregate_divergence_culprits_ranks_positive_failure_drivers_first() {
        let mk = |h12_delta: f32, h04_delta: f32, col_delta: f32| DlaDiffReport {
            prompt_ids: vec![1, 2],
            target_a: "bad".into(),
            token_id_a: 10,
            target_b: "good".into(),
            token_id_b: 20,
            base_logit_diff: -1.0,
            candidate_logit_diff: 0.5,
            delta_logit_diff: 1.5,
            base_embedding_dla: 0.0,
            candidate_embedding_dla: 0.0,
            delta_embedding_dla: 0.0,
            candidate_has_weight_edits: true,
            candidate_has_soft_prompt: false,
            base_cached: false,
            candidate_cached: false,
            ref_source: None,
            resume_layer: None,
            layer_deltas: vec![DlaLayerDelta {
                layer: 22,
                mixer: "softmax",
                base_operator_dla: 0.0,
                candidate_operator_dla: h12_delta,
                delta_operator_dla: h12_delta,
                base_ffn_dla: 0.0,
                candidate_ffn_dla: col_delta,
                delta_ffn_dla: col_delta,
                base_layer_dla: 0.0,
                candidate_layer_dla: h12_delta + col_delta,
                delta_layer_dla: h12_delta + col_delta,
            }],
            head_deltas: vec![
                DlaHeadDelta {
                    layer: 22,
                    head: 12,
                    base: 0.0,
                    candidate: h12_delta,
                    delta: h12_delta,
                    weight_term: h12_delta * 0.6,
                    act_term: h12_delta * 0.4,
                },
                DlaHeadDelta {
                    layer: 22,
                    head: 4,
                    base: 0.0,
                    candidate: h04_delta,
                    delta: h04_delta,
                    weight_term: h04_delta,
                    act_term: 0.0,
                },
            ],
            column_deltas: vec![DlaColumnDelta {
                layer: 22,
                column: 101,
                base: 0.0,
                candidate: col_delta,
                delta: col_delta,
                weight_term: 0.0,
                act_term: col_delta,
            }],
            channel_deltas: Vec::new(),
            elapsed_ms: 1.0,
        };
        let r1 = mk(1.2, -2.0, 0.4);
        let r2 = mk(0.8, -1.0, 0.6);
        let summary = aggregate_divergence_culprits(&[&r1, &r2], 10);
        assert_eq!(summary.items_attributed, 2);
        // H12 (+2.0 total pushing toward failure) ranks ahead of H04 (-3.0 resisting failure).
        assert_eq!(summary.heads[0].unit, 12);
        assert_eq!(summary.heads[0].positive_count, 2);
        assert!((summary.heads[0].sum_delta - 2.0).abs() < 1e-5);
        assert!((summary.heads[0].sum_weight_term - 1.2).abs() < 1e-5);
        assert_eq!(summary.heads[1].unit, 4);
        assert_eq!(summary.heads[1].positive_count, 0);
        assert_eq!(summary.columns[0].unit, 101);
        assert!((summary.columns[0].sum_delta - 1.0).abs() < 1e-5);
    }
}
