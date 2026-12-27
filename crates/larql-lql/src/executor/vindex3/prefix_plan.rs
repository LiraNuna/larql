//! Upfront batch prefix-trie planner for `--prompts-jsonl` and batch callers.
//!
//! Pre-tokenizes a contiguous read-only batch of prompts, sorts them lexicographically
//! so shared-prefix families execute contiguously, and computes every internal trie
//! longest-common-prefix (LCP) split node (`len >= MIN_SHARED_PREFIX_TOKENS`) so that
//! Prompt #1 of a pair snapshots the exact branch point before Prompt #2 arrives.

use std::collections::HashMap;

use larql_kv::PrefixContinuation;
use larql_vindex::format::vindex3::opplan::exec::continuation::plan_continuation_geometry;
use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared_hidden_resumed, prefill_prepared_observed_resumed,
    prefill_prepared_observed_with_taps, BatchTapOutput, BatchTapRequest, Plane, ResumePoint,
};

use super::prefix_cache::{PrefixAcquireOut, PrefixStateCache, MIN_SHARED_PREFIX_TOKENS};
use super::{encode_raw_prompt, PrefixCacheKey, PreparedCache, V3Runtime};
use crate::error::LqlError;
use crate::executor::Session;

/// Planned execution permutation, independent parallelizable subtrees, and internal LCP split
/// nodes for a batch of prompts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixTriePlan {
    /// Permutation of input indices `0..n` sorted lexicographically by token IDs so every
    /// shared-prefix cluster executes contiguously.
    pub execution_order: Vec<usize>,
    /// Partition of `execution_order` into independent top-level shared-prefix subtrees, sorted
    /// descending by estimated effective token cost (LPT scheduling) so parallel workers balance
    /// cleanly while preserving exact intra-subtree LCP reuse.
    pub subtrees: Vec<Vec<usize>>,
    /// Distinct internal trie branch prefixes (`len >= MIN_SHARED_PREFIX_TOKENS`) shared by
    /// `>= 2` prompts in the batch, paired with how many prompts start with each prefix.
    pub shared_prefixes: Vec<(Vec<u32>, usize)>,
    /// Exact total prompt tokens saved across the batch when every internal LCP node is
    /// snapshotted once (sum of adjacent LCPs `>= MIN_SHARED_PREFIX_TOKENS`).
    pub estimated_tokens_saved: usize,
}

/// Minimum shared-prefix length to group two long prompts into the same serial subtree (avoids
/// serializing unrelated prompts that only share a 3–8 token chat template header).
const SUBTREE_CLUSTER_MIN_LCP: usize = 16;

/// Compute a lexicographic prefix-trie execution order, independent top-level subtrees, and
/// all internal LCP split nodes (`len >= MIN_SHARED_PREFIX_TOKENS`) for `token_seqs`.
pub fn plan_prefix_trie_order(token_seqs: &[Vec<u32>]) -> PrefixTriePlan {
    let n = token_seqs.len();
    if n <= 1 {
        let subtrees = if n == 1 { vec![vec![0]] } else { Vec::new() };
        return PrefixTriePlan {
            execution_order: (0..n).collect(),
            subtrees,
            shared_prefixes: Vec::new(),
            estimated_tokens_saved: 0,
        };
    }

    let mut execution_order: Vec<usize> = (0..n).collect();
    execution_order.sort_by(|&a, &b| token_seqs[a].cmp(&token_seqs[b]).then_with(|| a.cmp(&b)));

    let mut lcp = vec![0usize; n - 1];
    let mut estimated_tokens_saved = 0usize;
    for k in 0..n - 1 {
        let a = &token_seqs[execution_order[k]];
        let b = &token_seqs[execution_order[k + 1]];
        let c = a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count();
        lcp[k] = c;
        if c >= MIN_SHARED_PREFIX_TOKENS {
            let effective = if c == a.len() && c == b.len() {
                c.saturating_sub(1)
            } else {
                c
            };
            estimated_tokens_saved += effective;
        }
    }

    // Partition `execution_order` into independent top-level subtrees wherever adjacent prompts
    // do not share a substantial prefix, then sort clusters descending by effective token work.
    let mut raw_subtrees: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut cur_cluster = vec![execution_order[0]];
    let mut cur_work = token_seqs[execution_order[0]].len();
    for k in 0..n - 1 {
        let a_len = token_seqs[execution_order[k]].len();
        let b_len = token_seqs[execution_order[k + 1]].len();
        let c = lcp[k];
        let same_subtree = c >= MIN_SHARED_PREFIX_TOKENS
            && (c >= SUBTREE_CLUSTER_MIN_LCP || c.saturating_mul(2) >= a_len.min(b_len));
        if same_subtree {
            cur_cluster.push(execution_order[k + 1]);
            cur_work += b_len.saturating_sub(c);
        } else {
            raw_subtrees.push((cur_work, std::mem::take(&mut cur_cluster)));
            cur_cluster.push(execution_order[k + 1]);
            cur_work = b_len;
        }
    }
    if !cur_cluster.is_empty() {
        raw_subtrees.push((cur_work, cur_cluster));
    }
    raw_subtrees.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1[0].cmp(&b.1[0])));
    let subtrees: Vec<Vec<usize>> = raw_subtrees.into_iter().map(|(_, c)| c).collect();

    // Collect every distinct strict internal branch prefix shared by >= 2 prompts.
    let mut prefix_counts: HashMap<Vec<u32>, usize> = HashMap::new();
    for (k, &len) in lcp.iter().enumerate() {
        if len < MIN_SHARED_PREFIX_TOKENS {
            continue;
        }
        let seq = &token_seqs[execution_order[k]];
        // Only snapshot strict prefixes (the full prompt is already snapshotted by leaf caching,
        // and we must leave at least 1 suffix token for evaluation).
        let split_len = if len == seq.len() {
            len.saturating_sub(1)
        } else {
            len
        };
        if split_len < MIN_SHARED_PREFIX_TOKENS {
            continue;
        }
        let prefix = &seq[..split_len];
        if prefix_counts.contains_key(prefix) {
            continue;
        }
        // In lexicographic order, every prompt sharing `prefix` forms a contiguous range around k.
        let mut lo = k;
        while lo > 0 && lcp[lo - 1] >= split_len {
            lo -= 1;
        }
        let mut hi = k + 1;
        while hi + 1 < n && lcp[hi] >= split_len {
            hi += 1;
        }
        let count = hi - lo + 1;
        if count >= 2 {
            prefix_counts.insert(prefix.to_vec(), count);
        }
    }

    let mut shared_prefixes: Vec<(Vec<u32>, usize)> = prefix_counts.into_iter().collect();
    shared_prefixes.sort_by(|a, b| a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(&b.0)));

    PrefixTriePlan {
        execution_order,
        subtrees,
        shared_prefixes,
        estimated_tokens_saved,
    }
}

impl Session {
    /// Pre-tokenize `prompts` with the bound VINDEX3 container's exact raw-prompt encoder and
    /// compute a prefix-trie execution order + internal LCP split nodes.
    pub fn plan_batch_prefix_trie(&self, prompts: &[&str]) -> Result<PrefixTriePlan, LqlError> {
        let (_, tokenizer, _, bos_token, _) = self.v3_text_program("PREFIX TRIE PLAN")?;
        let mut token_seqs = Vec::with_capacity(prompts.len());
        for &p in prompts {
            token_seqs.push(encode_raw_prompt(tokenizer, p, bos_token)?);
        }
        Ok(plan_prefix_trie_order(&token_seqs))
    }

    /// Install planned internal LCP split prefixes on the active VINDEX3 session so the very
    /// first prompt of each shared-prefix group snapshots every internal branch point upfront.
    pub fn set_planned_prefixes(&self, prefixes: Vec<Vec<u32>>) {
        if let crate::executor::Backend::Vindex3 { prepared_cache, .. } = &self.backend {
            prepared_cache.prefix().set_planned_splits(prefixes);
        }
    }

    /// Clear any active batch prefix-trie split plan from the session.
    pub fn clear_planned_prefixes(&self) {
        if let crate::executor::Backend::Vindex3 { prepared_cache, .. } = &self.backend {
            prepared_cache.prefix().clear_planned_splits();
        }
    }
}

impl PreparedCache {
    /// Look up a frozen `0..dirty_layer` `(PrefixContinuation, layer_input_rows)` snapshot from
    /// RAM first, falling back to `--base-cache` / `--ref-cache` on disk and warming RAM on hit.
    pub(crate) fn get_dirty_prefix_kv(
        &self,
        plan: &larql_vindex::format::vindex3::opplan::ComponentOpPlan,
        prefix_fp: &str,
        layer: usize,
        sim_bf16: bool,
        tokens: &[u32],
    ) -> Option<(PrefixContinuation, Vec<Vec<f32>>)> {
        if let Some(hit) = self
            .prefix()
            .get_dirty_prefix_kv(prefix_fp, layer, sim_bf16, tokens)
        {
            return Some(hit);
        }
        let geom = plan_continuation_geometry(plan).ok()?;
        let (kv, rows) = self.disk_cache().lock().ok().and_then(|g| {
            g.as_ref()?
                .get_dirty_prefix_kv(prefix_fp, layer, sim_bf16, tokens, &geom)
        })?;
        if rows.len() != tokens.len() {
            return None;
        }
        self.prefix().put_dirty_prefix_kv(
            prefix_fp,
            layer,
            sim_bf16,
            tokens.to_vec(),
            kv.clone(),
            rows.clone(),
        );
        Some((kv, rows))
    }

    /// Persist a frozen `0..dirty_layer` `(PrefixContinuation, layer_input_rows)` snapshot into
    /// both session RAM and persistent `--base-cache` / `--ref-cache` on disk.
    pub(crate) fn put_dirty_prefix_kv(
        &self,
        prefix_fp: &str,
        layer: usize,
        sim_bf16: bool,
        tokens: Vec<u32>,
        kv: PrefixContinuation,
        layer_input_rows: Vec<Vec<f32>>,
    ) {
        if let Ok(guard) = self.disk_cache().lock() {
            if let Some(dc) = guard.as_ref() {
                dc.put_dirty_prefix_kv(prefix_fp, layer, sim_bf16, &tokens, &kv, &layer_input_rows);
            }
        }
        self.prefix()
            .put_dirty_prefix_kv(prefix_fp, layer, sim_bf16, tokens, kv, layer_input_rows);
    }
}

/// Prefill `prompt_ids` into a `PrefixContinuation` while sharing frozen `0..dirty_layer`
/// continuation state + residual inputs across checkpoints with identical `prefix_fp`
/// (backed by both RAM and persistent `--base-cache` / `--ref-cache` on disk).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill_with_dirty_layer_cache(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    prepared_cache: &PreparedCache,
    prefix_fp: &str,
    dirty_layer: usize,
    sim_bf16: bool,
    prompt_ids: &[u32],
) -> Result<(PrefixContinuation, Vec<f32>, bool), LqlError> {
    if let Some((mut kv, rows)) = prepared_cache.get_dirty_prefix_kv(
        runtime.plan(),
        prefix_fp,
        dirty_layer,
        sim_bf16,
        prompt_ids,
    ) {
        kv.reset_layers_from(dirty_layer);
        let out = prefill_prepared_observed_resumed(
            runtime.plan(),
            ops,
            prompt_ids,
            runtime.backend(),
            &mut kv,
            Some(ResumePoint {
                next_layer: dirty_layer,
                hidden: Plane::Rows(rows),
            }),
            &mut |_| Ok(()),
            None,
        )
        .map_err(|e| LqlError::exec("v3 dirty-layer resumed prefill failed", e))?;
        let logits = out
            .logits
            .ok_or_else(|| LqlError::Execution("the component carries no output head".into()))?;
        return Ok((kv, logits, true));
    }

    let mut kv = PrefixContinuation::new();
    let req = BatchTapRequest {
        layer_inputs: std::collections::BTreeSet::from([dirty_layer]),
        ..Default::default()
    };
    let mut taps = BatchTapOutput::default();
    let out = prefill_prepared_observed_with_taps(
        runtime.plan(),
        ops,
        prompt_ids,
        runtime.backend(),
        &mut kv,
        &mut |_| Ok(()),
        Some((&req, &mut taps)),
    )
    .map_err(|e| LqlError::exec("v3 dirty-layer capture prefill failed", e))?;
    let logits = out
        .logits
        .ok_or_else(|| LqlError::Execution("the component carries no output head".into()))?;
    if let Some(rows) = taps.layer_inputs.remove(&dirty_layer) {
        if rows.len() == prompt_ids.len() {
            prepared_cache.put_dirty_prefix_kv(
                prefix_fp,
                dirty_layer,
                sim_bf16,
                prompt_ids.to_vec(),
                kv.clone(),
                rows,
            );
        }
    }
    Ok((kv, logits, false))
}

/// Acquire a resumed-layer (`start_layer > 0`) `PrefixContinuation` at the deepest cached or
/// planned LCP prefix along `prompt_ids`, so warm-disk `layer_L` resume stacks with batch
/// prefix-trie sharing across `start_layer..num_layers` — AND optionally captures/stitches
/// `layer_inputs[cap_l]` along internal LCP split points so cold `--ref-cache` upgrades
/// (`L12 -> L16` / `L12 -> L23`) also share prefix-trie KV snapshots.
#[allow(clippy::too_many_arguments)]
pub(crate) fn acquire_resumed_prefix_state(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    cache: &PrefixStateCache,
    key: &PrefixCacheKey,
    start_layer: usize,
    prompt_ids: &[u32],
    layer_rows: &[Vec<f32>],
    max_prefix_len: usize,
    capture_layer: Option<(&PreparedCache, usize, &str)>,
) -> Result<PrefixAcquireOut, LqlError> {
    let limit = max_prefix_len.min(prompt_ids.len().saturating_sub(1));
    let (mut cur_len, mut kv) =
        match cache.find_longest_resumed_prefix(key, start_layer, prompt_ids, limit) {
            Some((p, st)) => (p, st),
            None => (0, PrefixContinuation::new()),
        };
    let mut prefix_rows: Option<Vec<Vec<f32>>> = if cur_len > 0 {
        capture_layer.and_then(|(pc, cap_l, cap_fp)| {
            pc.get_state_layer_prefix(cap_fp, &prompt_ids[..cur_len], cap_l)
        })
    } else {
        None
    };

    let splits = cache.planned_split_lengths(prompt_ids, cur_len, limit);
    for split_len in splits {
        if split_len <= cur_len {
            continue;
        }
        let existing_split_rows = capture_layer.and_then(|(pc, cap_l, cap_fp)| {
            pc.get_state_layer_prefix(cap_fp, &prompt_ids[..split_len], cap_l)
        });
        let need_tap = capture_layer.filter(|_| {
            existing_split_rows.is_none()
                && (cur_len == 0 || prefix_rows.as_ref().is_some_and(|r| r.len() == cur_len))
        });
        let resume = ResumePoint {
            next_layer: start_layer,
            hidden: Plane::Rows(layer_rows[cur_len..split_len].to_vec()),
        };
        if let Some((pc, cap_l, cap_fp)) = need_tap {
            let mut tap_req = BatchTapRequest::default();
            tap_req.layer_inputs.insert(cap_l);
            let mut tap_out = BatchTapOutput::default();
            let _ = prefill_prepared_hidden_resumed(
                runtime.plan(),
                ops,
                &prompt_ids[cur_len..split_len],
                runtime.backend(),
                &mut kv,
                Some(resume),
                &mut |_| Ok(()),
                Some((&tap_req, &mut tap_out)),
            )
            .map_err(|e| LqlError::exec("v3 resumed prefix tap prefill failed", e))?;
            if let Some(new_rows) = tap_out.layer_inputs.remove(&cap_l) {
                let stitched = if cur_len == 0 && new_rows.len() == split_len {
                    Some(new_rows.clone())
                } else if cur_len > 0 && new_rows.len() == split_len - cur_len {
                    prefix_rows.take().map(|mut full| {
                        full.extend(new_rows.iter().cloned());
                        full
                    })
                } else {
                    None
                };
                if let Some(full) = stitched {
                    pc.record_state_layer_prefix_ram(
                        cap_fp,
                        &prompt_ids[..split_len],
                        cap_l,
                        0,
                        full.clone(),
                    );
                    prefix_rows = Some(full);
                }
            }
        } else {
            let _ = prefill_prepared_hidden_resumed(
                runtime.plan(),
                ops,
                &prompt_ids[cur_len..split_len],
                runtime.backend(),
                &mut kv,
                Some(resume),
                &mut |_| Ok(()),
                None,
            )
            .map_err(|e| LqlError::exec("v3 resumed prefix prefill failed", e))?;
            prefix_rows = existing_split_rows;
        }
        cache.record_resumed_prefix(
            key,
            start_layer,
            prompt_ids[..split_len].to_vec(),
            kv.clone(),
        );
        cur_len = split_len;
    }
    Ok((kv, cur_len, prefix_rows))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_three_way_trie_plans_exact_lcp_nodes_and_contiguous_order() {
        // Interleaved input:
        //   0: [1,2,3,4,5,  10,11,12,  99]
        //   1: [7,8,9,10,11]
        //   2: [1,2,3,4,5,  20,21]
        //   3: [1,2,3,4,5,  10,11,12,  88]
        let seqs = vec![
            vec![1, 2, 3, 4, 5, 10, 11, 12, 99],
            vec![7, 8, 9, 10, 11],
            vec![1, 2, 3, 4, 5, 20, 21],
            vec![1, 2, 3, 4, 5, 10, 11, 12, 88],
        ];
        let plan = plan_prefix_trie_order(&seqs);
        // Lexicographic order groups 3, 0, 2 together and puts 1 at the end.
        assert_eq!(plan.execution_order, vec![3, 0, 2, 1]);
        // Internal LCP nodes: [1,2,3,4,5] (shared by 3) and [1,2,3,4,5,10,11,12] (shared by 2).
        assert_eq!(
            plan.shared_prefixes,
            vec![
                (vec![1, 2, 3, 4, 5], 3),
                (vec![1, 2, 3, 4, 5, 10, 11, 12], 2),
            ]
        );
        // Saved tokens: 8 (between 3 and 0) + 5 (between 0 and 2) = 13.
        assert_eq!(plan.estimated_tokens_saved, 13);
    }

    #[test]
    fn short_prefixes_below_threshold_are_ignored() {
        let seqs = vec![vec![1, 2, 3, 10], vec![1, 2, 3, 20]];
        let plan = plan_prefix_trie_order(&seqs);
        assert!(plan.shared_prefixes.is_empty());
        assert_eq!(plan.estimated_tokens_saved, 0);
    }

    #[test]
    fn identical_prompts_emit_len_minus_one_strict_prefix() {
        let seqs = vec![vec![1, 2, 3, 4, 5, 6], vec![1, 2, 3, 4, 5, 6]];
        let plan = plan_prefix_trie_order(&seqs);
        assert_eq!(plan.shared_prefixes, vec![(vec![1, 2, 3, 4, 5], 2)]);
        assert_eq!(plan.estimated_tokens_saved, 5);
    }

    #[test]
    fn subtrees_partition_independent_branches_and_sort_descending_by_work() {
        // Subtree A (indices 0, 2): 20-token shared prefix + 5t / 6t suffixes -> effective work 25 + 6 = 31
        // Subtree B (index 1): unrelated 40-token prompt -> effective work 40 (largest -> first!)
        // Subtree C (index 3): unrelated 10-token prompt -> effective work 10 (smallest -> last!)
        let mut a1: Vec<u32> = (100..120).collect();
        a1.extend([1, 2, 3, 4, 5]);
        let mut a2: Vec<u32> = (100..120).collect();
        a2.extend([9, 8, 7, 6, 5, 4]);
        let b: Vec<u32> = (200..240).collect();
        let c: Vec<u32> = (300..310).collect();
        let plan = plan_prefix_trie_order(&[a1, b, a2, c]);
        assert_eq!(plan.subtrees.len(), 3);
        assert_eq!(plan.subtrees[0], vec![1]);
        assert_eq!(plan.subtrees[1], vec![0, 2]);
        assert_eq!(plan.subtrees[2], vec![3]);
    }
}
