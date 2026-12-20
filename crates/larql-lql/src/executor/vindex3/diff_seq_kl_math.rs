//! Pure math & aggregation helpers for `diff_seq_kl` (KL/JSD, top-1 flips, borderline flips,
//! margin erosion, and positional bucket summaries).

use serde::Serialize;

use super::diff_seq_kl::{SeqKlPosition, SeqKlTeacher};
use crate::error::LqlError;

/// One competing vocabulary token at a high-divergence position.
#[derive(Debug, Clone, Serialize)]
pub struct CompetingToken {
    pub token_id: u32,
    pub token: String,
    pub teacher_prob: f32,
    pub student_prob: f32,
    pub logit_diff: f32,
}

/// Segment-level divergence summary across a contiguous span of sequence positions.
#[derive(Debug, Clone, Serialize)]
pub struct SeqKlBucket {
    pub bucket: usize,
    pub start_pos: usize,
    pub end_pos: usize,
    pub count: usize,
    pub mean_kl: f64,
    pub max_kl: f64,
    pub mean_jsd: f64,
}

/// Compact, human-readable top-K token shift entry (`ref_top1_str -> cand_top1_str`).
#[derive(Debug, Clone, Serialize)]
pub struct TopTokenDiff {
    pub pos: usize,
    pub token_str: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_token_str: Option<String>,
    pub kl: f64,
    pub ref_top1_str: String,
    pub ref_top1_prob: f32,
    pub cand_top1_str: String,
    pub cand_top1_prob: f32,
    pub ref_margin: f32,
    pub cand_margin: f32,
    pub margin_erosion: f32,
    pub transition: String,
}

/// Default logit margin below which a Reference top-1 prediction is considered borderline
/// (butterfly-chaos sensitive to `bf16` ULP nudges).
pub(crate) const DEFAULT_BORDERLINE_MARGIN: f32 = 0.3;

/// Default `bf16` logit-delta ULP threshold (`1 / 32 = 0.03125`, 1 `bf16` ULP at `|z| ~ 4.0`)
/// above which per-position logit drift flags `<think>`-body butterfly-divergence risk.
pub(crate) const DEFAULT_BF16_ULP_THRESHOLD: f32 = 0.03125;

/// Per-position margin-erosion record highlighting where Candidate shrank Reference's greedy
/// `top1 - top2` margin (e.g. Go function headers, JS closing `}`, or `</think>` closures).
#[derive(Debug, Clone, Serialize)]
pub struct MarginErosionEntry {
    pub pos: usize,
    pub token_str: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_token_str: Option<String>,
    pub ref_top1_str: String,
    pub cand_top1_str: String,
    pub ref_margin: f32,
    pub cand_margin: f32,
    pub margin_erosion: f32,
    pub flipped: bool,
    pub kl: f64,
}

pub(super) struct RawPosStats {
    pub pos: usize,
    pub kl: f64,
    pub reverse_kl: f64,
    pub jsd: f64,
    pub max_abs_logit_diff: f32,
    pub teacher_top1_id: u32,
    pub teacher_top1_prob: f32,
    pub student_top1_id: u32,
    pub student_top1_prob: f32,
    pub teacher_prob_of_student_top1: f32,
    pub student_prob_of_teacher_top1: f32,
    pub ref_top1_id: u32,
    pub cand_top1_id: u32,
    /// `ref_logit[ref_top1] - ref_logit[ref_top2]` (>= 0).
    pub ref_margin: f32,
    /// Signed margin of Reference's top-1 token under Candidate:
    /// `cand_logit[ref_top1] - max_{j != ref_top1} cand_logit[j]` (negative iff argmax flipped).
    pub cand_margin: f32,
    /// `ref_margin - cand_margin` (positive when Candidate eroded Reference's greedy margin).
    pub margin_erosion: f32,
    pub competing: Vec<(u32, f32, f32, f32)>,
}

pub(super) fn compute_pos_divergence(
    pos: usize,
    ref_logits: &[f32],
    cand_logits: &[f32],
    teacher_side: SeqKlTeacher,
    top_tokens: usize,
) -> RawPosStats {
    let (t_logits, s_logits) = match teacher_side {
        SeqKlTeacher::Candidate => (cand_logits, ref_logits),
        SeqKlTeacher::Reference => (ref_logits, cand_logits),
    };
    let vocab = ref_logits.len().min(cand_logits.len());

    // Pass 1: find Reference top-1 & top-2, Candidate top-1, and max |Δlogit|.
    let (mut r_max1, mut r_max2) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut r_top1 = 0usize;
    let mut c_max1 = f64::NEG_INFINITY;
    let mut c_top1 = 0usize;
    let mut max_abs_diff = 0.0f32;
    for i in 0..vocab {
        let rl = ref_logits[i] as f64;
        let cl = cand_logits[i] as f64;
        if rl > r_max1 {
            r_max2 = r_max1;
            r_max1 = rl;
            r_top1 = i;
        } else if rl > r_max2 {
            r_max2 = rl;
        }
        if cl > c_max1 {
            c_max1 = cl;
            c_top1 = i;
        }
        let d = (ref_logits[i] - cand_logits[i]).abs();
        if d > max_abs_diff {
            max_abs_diff = d;
        }
    }

    // Compute Candidate's max rival logit excluding `r_top1` for exact signed margin.
    let mut c_rival = f64::NEG_INFINITY;
    for (i, &cl) in cand_logits.iter().enumerate().take(vocab) {
        if i != r_top1 && (cl as f64) > c_rival {
            c_rival = cl as f64;
        }
    }
    let ref_margin = if r_max2.is_finite() {
        (r_max1 - r_max2) as f32
    } else {
        0.0
    };
    let cand_margin = if c_rival.is_finite() {
        (cand_logits[r_top1] as f64 - c_rival) as f32
    } else {
        0.0
    };
    let margin_erosion = ref_margin - cand_margin;

    let (t_max, t_top_id, s_max, s_top_id) = match teacher_side {
        SeqKlTeacher::Candidate => (c_max1, c_top1, r_max1, r_top1),
        SeqKlTeacher::Reference => (r_max1, r_top1, c_max1, c_top1),
    };

    let mut t_sum = 0.0f64;
    let mut s_sum = 0.0f64;
    for i in 0..vocab {
        t_sum += (t_logits[i] as f64 - t_max).exp();
        s_sum += (s_logits[i] as f64 - s_max).exp();
    }
    let t_lse = t_max + t_sum.ln();
    let s_lse = s_max + s_sum.ln();

    let mut kl = 0.0f64;
    let mut rev_kl = 0.0f64;
    let mut jsd = 0.0f64;
    let mut top_comp: Vec<(f64, u32, f32, f32, f32)> = Vec::with_capacity(top_tokens + 1);
    for i in 0..vocab {
        let log_pt = t_logits[i] as f64 - t_lse;
        let log_ps = s_logits[i] as f64 - s_lse;
        let pt = log_pt.exp();
        let ps = log_ps.exp();
        if pt > 1e-30 {
            kl += pt * (log_pt - log_ps);
        }
        if ps > 1e-30 {
            rev_kl += ps * (log_ps - log_pt);
        }
        let m = 0.5 * (pt + ps);
        if m > 1e-30 {
            let log_m = m.ln();
            if pt > 1e-30 {
                jsd += 0.5 * pt * (log_pt - log_m);
            }
            if ps > 1e-30 {
                jsd += 0.5 * ps * (log_ps - log_m);
            }
        }
        let contrib = pt.max(ps) * (log_pt - log_ps).abs();
        if top_comp.len() < top_tokens || contrib > top_comp.last().map_or(-1.0, |e| e.0) {
            let idx = top_comp.partition_point(|e| e.0 >= contrib);
            if idx < top_tokens {
                top_comp.insert(
                    idx,
                    (
                        contrib,
                        i as u32,
                        pt as f32,
                        ps as f32,
                        t_logits[i] - s_logits[i],
                    ),
                );
                top_comp.truncate(top_tokens);
            }
        }
    }

    let t_top1_p = (t_logits[t_top_id] as f64 - t_lse).exp() as f32;
    let s_top1_p = (s_logits[s_top_id] as f64 - s_lse).exp() as f32;
    let t_p_of_s1 = (t_logits[s_top_id] as f64 - t_lse).exp() as f32;
    let s_p_of_t1 = (s_logits[t_top_id] as f64 - s_lse).exp() as f32;

    RawPosStats {
        pos,
        kl: kl.max(0.0),
        reverse_kl: rev_kl.max(0.0),
        jsd: jsd.max(0.0),
        max_abs_logit_diff: max_abs_diff,
        teacher_top1_id: t_top_id as u32,
        teacher_top1_prob: t_top1_p,
        student_top1_id: s_top_id as u32,
        student_top1_prob: s_top1_p,
        teacher_prob_of_student_top1: t_p_of_s1,
        student_prob_of_teacher_top1: s_p_of_t1,
        ref_top1_id: r_top1 as u32,
        cand_top1_id: c_top1 as u32,
        ref_margin,
        cand_margin,
        margin_erosion,
        competing: top_comp
            .into_iter()
            .map(|(_, id, tp, sp, ld)| (id, tp, sp, ld))
            .collect(),
    }
}

pub(super) fn build_buckets(positions: &[SeqKlPosition], num_buckets: usize) -> Vec<SeqKlBucket> {
    let n = positions.len();
    let nb = num_buckets.min(n).max(1);
    let mut out = Vec::with_capacity(nb);
    for b in 0..nb {
        let lo = (b * n) / nb;
        let hi = ((b + 1) * n) / nb;
        if hi <= lo {
            continue;
        }
        let slice = &positions[lo..hi];
        let mut kl_sum = 0.0f64;
        let mut jsd_sum = 0.0f64;
        let mut max_kl = 0.0f64;
        for p in slice {
            kl_sum += p.kl;
            jsd_sum += p.jsd;
            if p.kl > max_kl {
                max_kl = p.kl;
            }
        }
        out.push(SeqKlBucket {
            bucket: b,
            start_pos: slice[0].pos,
            end_pos: slice[slice.len() - 1].pos + 1,
            count: slice.len(),
            mean_kl: kl_sum / slice.len() as f64,
            max_kl,
            mean_jsd: jsd_sum / slice.len() as f64,
        });
    }
    out
}

pub(super) fn decode_competing(
    raw: Vec<(u32, f32, f32, f32)>,
    decode_tok: &impl Fn(u32) -> String,
) -> Vec<CompetingToken> {
    raw.into_iter()
        .map(|(tid, tp, sp, ld)| CompetingToken {
            token_id: tid,
            token: decode_tok(tid),
            teacher_prob: tp,
            student_prob: sp,
            logit_diff: ld,
        })
        .collect()
}

pub(super) fn resolve_bound(
    raw: isize,
    seq_len: usize,
    allow_end: bool,
) -> Result<usize, LqlError> {
    let resolved = if raw < 0 { seq_len as isize + raw } else { raw };
    let max_val = if allow_end {
        seq_len
    } else {
        seq_len.saturating_sub(1)
    };
    if resolved < 0 || (resolved as usize) > max_val {
        return Err(LqlError::Execution(format!(
            "diff_seq_kl: bound {raw} out of range for prompt length {seq_len}"
        )));
    }
    Ok(resolved as usize)
}
