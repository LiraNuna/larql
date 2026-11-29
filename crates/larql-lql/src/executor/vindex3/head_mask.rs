//! Automatic targeted-head freeze mask generator (`suggest_head_mask`).
//!
//! Scores every softmax attention `(layer, head)` on `(target_DLA_sensitivity, protected_DLA_sensitivity)`
//! across user-supplied target and protected probe sets (using `diff_dla` when an overlay or soft
//! prompt is mounted, or `dla` in absolute mode), outputting an exact per-layer `train_heads` /
//! `freeze_heads` / `train_kv_groups` mask for low-collision Tier-2 training.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Serialize;

use super::dla_math::resolve_dla_layers;
use super::ref_overlay::resolve_diff_ref;
use crate::ast::{CaptureLayers, DlaTarget};
use crate::error::LqlError;
use crate::executor::Session;

/// One contrastive probe fed to [`Session::suggest_head_mask`].
#[derive(Debug, Clone)]
pub struct HeadMaskProbe {
    pub id: String,
    pub prompt: String,
    pub target_a: DlaTarget,
    pub target_b: DlaTarget,
    pub weight: f32,
}

/// Sensitivity and freeze/train recommendation for one `(layer, head)`.
#[derive(Debug, Clone, Serialize)]
pub struct HeadMaskEntry {
    pub layer: usize,
    pub head: usize,
    pub kv_group: usize,
    pub target_sensitivity: f32,
    pub protected_sensitivity: f32,
    pub specificity: f32,
    pub net_score: f32,
    /// `"train"`, `"caution"` (high target AND high protected collision), or `"freeze"`.
    pub recommendation: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_target_probe: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_protected_probe: Option<String>,
}

/// Structured output of [`Session::suggest_head_mask`].
#[derive(Debug, Clone, Serialize)]
pub struct SuggestHeadMaskReport {
    /// `"delta"` (from `diff_dla` vs Base/Ref) or `"absolute"` (from `dla`).
    pub mode: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_source: Option<String>,
    pub layers_scanned: Vec<usize>,
    pub total_heads_scanned: usize,
    pub target_probes_count: usize,
    pub protected_probes_count: usize,
    pub collision_penalty: f32,
    pub max_heads: usize,
    /// Recommended trainable query heads per softmax layer.
    pub train_heads: BTreeMap<usize, Vec<usize>>,
    /// Recommended frozen query heads per softmax layer.
    pub freeze_heads: BTreeMap<usize, Vec<usize>>,
    /// GQA KV groups touched by `train_heads` per softmax layer.
    pub train_kv_groups: BTreeMap<usize, Vec<usize>>,
    /// Direct PyTorch-ready binary float mask per softmax layer (`[num_q_heads]`: `1.0` train, `0.0` freeze).
    pub head_weights: BTreeMap<usize, Vec<f32>>,
    /// Direct PyTorch-ready continuous dampening weights per softmax layer (`[num_q_heads]` in `[0.0, 1.0]`).
    pub head_weights_continuous: BTreeMap<usize, Vec<f32>>,
    /// All scanned heads ranked by `net_score` descending.
    pub head_scores: Vec<HeadMaskEntry>,
    pub elapsed_ms: f64,
}

impl SuggestHeadMaskReport {
    /// Export a ready-to-load PyTorch JSON head-dampening mask (`{layer: [num_q_heads floats]}`)
    /// to `path`, creating parent directories as needed.
    pub fn write_pytorch_mask_json(&self, path: &Path, continuous: bool) -> Result<(), LqlError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    LqlError::exec(format!("create mask dir {}", parent.display()), e)
                })?;
            }
        }
        let weights = if continuous {
            &self.head_weights_continuous
        } else {
            &self.head_weights
        };
        let doc = serde_json::json!({
            "schema": "larql-head-mask/v1",
            "mode": self.mode,
            "ref_source": self.ref_source,
            "weight_mode": if continuous { "continuous" } else { "binary" },
            "weights": weights,
            "binary": &self.head_weights,
            "continuous": &self.head_weights_continuous,
            "train_heads": &self.train_heads,
            "freeze_heads": &self.freeze_heads,
            "train_kv_groups": &self.train_kv_groups,
        });
        let text = serde_json::to_string_pretty(&doc)
            .map_err(|e| LqlError::exec("serialize head mask JSON", e))?;
        std::fs::write(path, text)
            .map_err(|e| LqlError::exec(format!("write head mask {}", path.display()), e))
    }
}

impl Session {
    /// Compute `(target_sensitivity, protected_sensitivity)` per `(layer, head)` across
    /// `target_probes` and `protected_probes`, emitting a ready-to-use per-layer freeze mask.
    #[allow(clippy::too_many_arguments)]
    pub fn suggest_head_mask(
        &self,
        target_probes: &[HeadMaskProbe],
        protected_probes: &[HeadMaskProbe],
        layers: Option<&CaptureLayers>,
        max_heads: usize,
        collision_penalty: f32,
        min_target_score: f32,
        use_absolute: Option<bool>,
    ) -> Result<SuggestHeadMaskReport, LqlError> {
        if target_probes.is_empty() {
            return Err(LqlError::Execution(
                "suggest_head_mask requires at least one target probe".into(),
            ));
        }
        if !collision_penalty.is_finite() || collision_penalty < 0.0 {
            return Err(LqlError::Execution(format!(
                "suggest_head_mask collision_penalty must be finite and >= 0, got {collision_penalty}"
            )));
        }
        if !min_target_score.is_finite() || min_target_score < 0.0 {
            return Err(LqlError::Execution(format!(
                "suggest_head_mask min_target_score must be finite and >= 0, got {min_target_score}"
            )));
        }
        let max_heads = max_heads.max(1);

        let start = std::time::Instant::now();
        let (softmax_layers, head_geom, use_delta, ref_source) = {
            let (runtime, _, overlay, _, prepared_cache) =
                self.v3_text_program("SUGGEST HEAD MASK")?;
            let plan = runtime.plan();
            let req_layers = resolve_dla_layers(layers, plan.layers.len())?;
            let mut sm_layers = Vec::new();
            let mut geom: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
            for l in req_layers {
                if let Some(attn) = plan.layers[l].attention.softmax() {
                    sm_layers.push(l);
                    geom.insert(l, (attn.num_q_heads, attn.num_kv_heads));
                }
            }
            if sm_layers.is_empty() {
                return Err(LqlError::Execution(
                    "suggest_head_mask: no softmax attention layers found in requested layer range"
                        .into(),
                ));
            }
            let has_candidate = overlay.external_overlay().is_some()
                || overlay.has_weight_ops()
                || prepared_cache.soft_prompt().is_some();
            let use_delta = match use_absolute {
                Some(true) => false,
                Some(false) => true,
                None => has_candidate,
            };
            let ref_src = if use_delta {
                resolve_diff_ref(runtime, prepared_cache)?.ref_source
            } else {
                None
            };
            (sm_layers, geom, use_delta, ref_src)
        };

        let capture_layers = CaptureLayers::Many(softmax_layers.clone());

        // Accumulators per (layer, head): (weighted_sum, max_single_val, max_probe_id)
        let mut target_acc: BTreeMap<(usize, usize), (f64, f32, Option<String>)> = BTreeMap::new();
        let mut prot_acc: BTreeMap<(usize, usize), (f64, f32, Option<String>)> = BTreeMap::new();
        for (&l, &(nq, _)) in &head_geom {
            for h in 0..nq {
                target_acc.insert((l, h), (0.0, 0.0, None));
                prot_acc.insert((l, h), (0.0, 0.0, None));
            }
        }

        let mut total_t_weight = 0.0f64;
        for probe in target_probes {
            let w = probe.weight.max(0.0) as f64;
            if w == 0.0 {
                continue;
            }
            total_t_weight += w;
            let scores = self.eval_probe_heads(probe, &capture_layers, use_delta)?;
            for (l, h, mag) in scores {
                if let Some(entry) = target_acc.get_mut(&(l, h)) {
                    entry.0 += w * (mag as f64);
                    if mag > entry.1 {
                        entry.1 = mag;
                        entry.2 = Some(probe.id.clone());
                    }
                }
            }
        }
        let t_denom = total_t_weight.max(1e-9);

        let mut total_p_weight = 0.0f64;
        for probe in protected_probes {
            let w = probe.weight.max(0.0) as f64;
            if w == 0.0 {
                continue;
            }
            total_p_weight += w;
            let scores = self.eval_probe_heads(probe, &capture_layers, use_delta)?;
            for (l, h, mag) in scores {
                if let Some(entry) = prot_acc.get_mut(&(l, h)) {
                    entry.0 += w * (mag as f64);
                    if mag > entry.1 {
                        entry.1 = mag;
                        entry.2 = Some(probe.id.clone());
                    }
                }
            }
        }
        let p_denom = total_p_weight.max(1e-9);

        // Compute raw averages and max scales for normalized net_score.
        struct RawHeadSens {
            layer: usize,
            head: usize,
            t_sens: f32,
            p_sens: f32,
            tid: Option<String>,
            pid: Option<String>,
        }
        let mut max_t = 0.0f32;
        let mut max_p = 0.0f32;
        let mut raw_rows: Vec<RawHeadSens> = Vec::with_capacity(target_acc.len());
        for (&(l, h), (tsum, _, tid)) in &target_acc {
            let (psum, _, pid) = prot_acc.get(&(l, h)).cloned().unwrap_or((0.0, 0.0, None));
            let t_sens = (*tsum / t_denom) as f32;
            let p_sens = if protected_probes.is_empty() {
                0.0
            } else {
                (psum / p_denom) as f32
            };
            max_t = max_t.max(t_sens);
            max_p = max_p.max(p_sens);
            raw_rows.push(RawHeadSens {
                layer: l,
                head: h,
                t_sens,
                p_sens,
                tid: tid.clone(),
                pid,
            });
        }

        let mut entries: Vec<HeadMaskEntry> = raw_rows
            .into_iter()
            .map(|r| {
                let (nq, nkv) = head_geom[&r.layer];
                let kv_group = (r.head * nkv).checked_div(nq).unwrap_or(0);
                let t_norm = if max_t > 1e-8 { r.t_sens / max_t } else { 0.0 };
                let p_norm = if max_p > 1e-8 { r.p_sens / max_p } else { 0.0 };
                let specificity = r.t_sens / (r.p_sens + 1e-4);
                let net_score = t_norm - collision_penalty * p_norm;
                HeadMaskEntry {
                    layer: r.layer,
                    head: r.head,
                    kv_group,
                    target_sensitivity: r.t_sens,
                    protected_sensitivity: r.p_sens,
                    specificity,
                    net_score,
                    recommendation: "freeze",
                    top_target_probe: r.tid,
                    top_protected_probe: r.pid,
                }
            })
            .collect();

        entries.sort_by(|a, b| {
            b.net_score
                .total_cmp(&a.net_score)
                .then_with(|| b.target_sensitivity.total_cmp(&a.target_sensitivity))
                .then_with(|| a.layer.cmp(&b.layer))
                .then_with(|| a.head.cmp(&b.head))
        });

        let mut selected = 0usize;
        for entry in &mut entries {
            if entry.target_sensitivity >= min_target_score {
                if entry.net_score > 0.0 && selected < max_heads {
                    entry.recommendation = "train";
                    selected += 1;
                } else if entry.net_score <= 0.0 {
                    entry.recommendation = "caution";
                }
            }
        }

        let mut train_heads: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut freeze_heads: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut train_kv_groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut head_weights: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
        let mut head_weights_continuous: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
        for &l in &softmax_layers {
            let nq = head_geom[&l].0;
            train_heads.insert(l, Vec::new());
            freeze_heads.insert(l, Vec::new());
            train_kv_groups.insert(l, Vec::new());
            head_weights.insert(l, vec![0.0f32; nq]);
            head_weights_continuous.insert(l, vec![0.0f32; nq]);
        }
        let max_pos_net = entries
            .iter()
            .filter(|e| e.recommendation == "train" && e.net_score > 0.0)
            .map(|e| e.net_score)
            .fold(0.0f32, f32::max);
        for e in &entries {
            if e.recommendation == "train" {
                train_heads.entry(e.layer).or_default().push(e.head);
                let kvg = train_kv_groups.entry(e.layer).or_default();
                if !kvg.contains(&e.kv_group) {
                    kvg.push(e.kv_group);
                }
                if let Some(w) = head_weights
                    .get_mut(&e.layer)
                    .and_then(|v| v.get_mut(e.head))
                {
                    *w = 1.0;
                }
                if let Some(cw) = head_weights_continuous
                    .get_mut(&e.layer)
                    .and_then(|v| v.get_mut(e.head))
                {
                    *cw = if max_pos_net > 1e-8 {
                        (e.net_score / max_pos_net).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                }
            } else {
                freeze_heads.entry(e.layer).or_default().push(e.head);
            }
        }
        for v in train_heads.values_mut() {
            v.sort_unstable();
        }
        for v in freeze_heads.values_mut() {
            v.sort_unstable();
        }
        for v in train_kv_groups.values_mut() {
            v.sort_unstable();
        }

        let total_heads_scanned = entries.len();
        Ok(SuggestHeadMaskReport {
            mode: if use_delta { "delta" } else { "absolute" },
            ref_source,
            layers_scanned: softmax_layers,
            total_heads_scanned,
            target_probes_count: target_probes.len(),
            protected_probes_count: protected_probes.len(),
            collision_penalty,
            max_heads,
            train_heads,
            freeze_heads,
            train_kv_groups,
            head_weights,
            head_weights_continuous,
            head_scores: entries,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }

    fn eval_probe_heads(
        &self,
        probe: &HeadMaskProbe,
        layers: &CaptureLayers,
        use_delta: bool,
    ) -> Result<Vec<(usize, usize, f32)>, LqlError> {
        if use_delta {
            let rep = self.diff_dla(
                &probe.prompt,
                probe.target_a.clone(),
                probe.target_b.clone(),
                Some(layers),
                None,
                Some(u32::MAX),
                None,
            )?;
            Ok(rep
                .head_deltas
                .into_iter()
                .map(|h| (h.layer, h.head, h.delta.abs()))
                .collect())
        } else {
            let rep = self.dla(
                &probe.prompt,
                probe.target_a.clone(),
                probe.target_b.clone(),
                Some(layers),
                None,
                Some(u32::MAX),
                None,
            )?;
            Ok(rep
                .top_heads
                .into_iter()
                .map(|h| (h.layer, h.head, h.contribution.abs()))
                .collect())
        }
    }
}
