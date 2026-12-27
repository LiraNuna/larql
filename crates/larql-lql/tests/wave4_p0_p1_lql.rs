//! End-to-end integration tests for LARQL Wave 4 P0 + P1 upgrades:
//! 1. Parallel `warm_resume_layer_with_workers` + `set_resume_overlay_from_snapshot` zero-disk 2-stage sweep
//! 2. Relative `ASSERT FROZEN` (`against: ResumeRef | Ref | Base`) + `relative_resume_overlay_stats`
//! 3. Parallel prefix-trie `diff_seq_kl_batch` + `compare_against: ResumeRef | Base` + `V3ReadOnlyView` parallel `diff_seq_kl` & `logit_diff_multi`
//! 4. Automated `P->F` first-divergence `diff_trace_divergence` + `diff_rollout` (`dla_at_first_divergence`) + `diff_seq_kl` (`dla_top_k_flips`)
//! 5. Parent-relative `overlay_interference_with_base` + `gate_proj` + 6-iter spectral norm / effective rank
//! 6. Gen-4 `quiet6`-aware `scan_ffn_slots` (`rank_by: MaxAbsThenRms` + `max_abs_dz`, `rms_dz`, `bf16_ulp_count`)

use std::path::Path;

use larql_lql::ast::OverlayKind;
use larql_lql::operations::{
    CompareBaseline, DiffRolloutOptions, DiffSeqKlBatchOptions, DiffTraceDivergenceOptions,
    DlaTarget, FfnSlotPatch, FrozenCompareAgainst, FrozenSpec, GreedyPromptSpec,
    NullspaceTraceSpec, ScanFfnRankBy, ScanFfnSlotsOptions, SeqKlBatchItem, SeqKlTeacher,
    SlerpMode, SlerpSpec, TraceDivergenceItem,
};
use larql_lql::{parse, Session};
use larql_vindex::format::vindex3::encode::checkpoint::encode_checkpoint;
use larql_vindex::format::vindex3::fixtures::{lcg_values, norm_values, ShardBuilder};

const HIDDEN: usize = 16;
const INTERMEDIATE: usize = 24;
const VOCAB: usize = 32;
const Q_HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 4;
const CONV_L_CACHE: usize = 3;

fn q(path: &Path) -> String {
    path.display().to_string().replace('\\', "\\\\")
}

fn push_bf16(shard: &mut ShardBuilder, name: &str, shape: &[usize], values: &[f32]) {
    let bytes = larql_models::quant::half::encode_bf16(values);
    shard.push_bytes(name, "BF16", shape, &bytes);
}

fn fixture_l3_w2() -> Vec<f32> {
    let mut w2 = lcg_values(HIDDEN * INTERMEDIATE, 413);
    for j in 0..HIDDEN {
        w2[j * INTERMEDIATE + 5] = 0.0;
        w2[j * INTERMEDIATE + 6] *= 0.05;
    }
    w2
}

fn build_fixture() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let ckpt = dir.path().join("ckpt");
    std::fs::create_dir_all(&ckpt).unwrap();

    let config = serde_json::json!({
        "architectures": ["Lfm3ForCausalLM"],
        "model_type": "lfm3",
        "torch_dtype": "bfloat16",
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": 4,
        "num_attention_heads": Q_HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "vocab_size": VOCAB,
        "max_position_embeddings": 64,
        "norm_eps": 1e-5,
        "conv_L_cache": CONV_L_CACHE,
        "conv_bias": false,
        "use_sandwich_norm": true,
        "sliding_window": 4,
        "tie_word_embeddings": true,
        "layer_types": ["conv", "sliding_attention", "conv", "full_attention"],
        "rope_parameters": {
            "full_attention": { "rope_type": "default", "rope_theta": 1000000.0, "partial_rotary_factor": 0.5 },
            "sliding_attention": { "rope_type": "default", "rope_theta": 10000.0 }
        }
    });
    std::fs::write(ckpt.join("config.json"), config.to_string()).unwrap();

    let mut shard = ShardBuilder::new();
    push_bf16(
        &mut shard,
        "model.embed_tokens.weight",
        &[VOCAB, HIDDEN],
        &lcg_values(VOCAB * HIDDEN, 11),
    );
    push_bf16(
        &mut shard,
        "model.embedding_norm.weight",
        &[HIDDEN],
        &norm_values(HIDDEN, 13),
    );

    for l in 0..4 {
        let p = format!("model.layers.{l}");
        let s = (l as u64 + 1) * 100;
        let mut post_op_norm = vec![1.0f32; HIDDEN];
        let mut post_ffn_norm = vec![1.0f32; HIDDEN];
        post_op_norm[0] = 0.02;
        post_ffn_norm[0] = 0.02;
        post_ffn_norm[5] = 0.05;

        push_bf16(
            &mut shard,
            &format!("{p}.operator_norm.weight"),
            &[HIDDEN],
            &norm_values(HIDDEN, s + 1),
        );
        push_bf16(
            &mut shard,
            &format!("{p}.post_operator_norm.weight"),
            &[HIDDEN],
            &post_op_norm,
        );
        push_bf16(
            &mut shard,
            &format!("{p}.ffn_norm.weight"),
            &[HIDDEN],
            &norm_values(HIDDEN, s + 3),
        );
        push_bf16(
            &mut shard,
            &format!("{p}.post_ffn_norm.weight"),
            &[HIDDEN],
            &post_ffn_norm,
        );
        if l % 2 == 0 {
            push_bf16(
                &mut shard,
                &format!("{p}.conv.in_proj.weight"),
                &[3 * HIDDEN, HIDDEN],
                &lcg_values(3 * HIDDEN * HIDDEN, s + 5),
            );
            push_bf16(
                &mut shard,
                &format!("{p}.conv.conv.weight"),
                &[HIDDEN, 1, CONV_L_CACHE],
                &lcg_values(HIDDEN * CONV_L_CACHE, s + 6),
            );
            push_bf16(
                &mut shard,
                &format!("{p}.conv.out_proj.weight"),
                &[HIDDEN, HIDDEN],
                &lcg_values(HIDDEN * HIDDEN, s + 7),
            );
        } else {
            push_bf16(
                &mut shard,
                &format!("{p}.self_attn.q_proj.weight"),
                &[Q_HEADS * HEAD_DIM, HIDDEN],
                &lcg_values(Q_HEADS * HEAD_DIM * HIDDEN, s + 5),
            );
            push_bf16(
                &mut shard,
                &format!("{p}.self_attn.k_proj.weight"),
                &[KV_HEADS * HEAD_DIM, HIDDEN],
                &lcg_values(KV_HEADS * HEAD_DIM * HIDDEN, s + 6),
            );
            push_bf16(
                &mut shard,
                &format!("{p}.self_attn.v_proj.weight"),
                &[KV_HEADS * HEAD_DIM, HIDDEN],
                &lcg_values(KV_HEADS * HEAD_DIM * HIDDEN, s + 7),
            );
            push_bf16(
                &mut shard,
                &format!("{p}.self_attn.o_proj.weight"),
                &[HIDDEN, Q_HEADS * HEAD_DIM],
                &lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, s + 8),
            );
            push_bf16(
                &mut shard,
                &format!("{p}.self_attn.gate_proj.weight"),
                &[Q_HEADS, HIDDEN],
                &lcg_values(Q_HEADS * HIDDEN, s + 14),
            );
            push_bf16(
                &mut shard,
                &format!("{p}.self_attn.q_norm.weight"),
                &[HEAD_DIM],
                &norm_values(HEAD_DIM, s + 9),
            );
            push_bf16(
                &mut shard,
                &format!("{p}.self_attn.k_norm.weight"),
                &[HEAD_DIM],
                &norm_values(HEAD_DIM, s + 10),
            );
        }
        let mut w1 = lcg_values(INTERMEDIATE * HIDDEN, s + 11);
        let mut w3 = lcg_values(INTERMEDIATE * HIDDEN, s + 12);
        let mut w2 = lcg_values(HIDDEN * INTERMEDIATE, s + 13);
        if l == 3 {
            // Make slot 5 completely dormant and slot 6 near-dormant for quiet6 testing!
            for j in 0..HIDDEN {
                w1[5 * HIDDEN + j] = 0.0;
                w3[5 * HIDDEN + j] = 0.0;
                w2[j * INTERMEDIATE + 5] = 0.0;
                w1[6 * HIDDEN + j] *= 0.002;
                w3[6 * HIDDEN + j] *= 0.002;
                w2[j * INTERMEDIATE + 6] *= 0.05;
            }
        }
        push_bf16(
            &mut shard,
            &format!("{p}.feed_forward.w1.weight"),
            &[INTERMEDIATE, HIDDEN],
            &w1,
        );
        push_bf16(
            &mut shard,
            &format!("{p}.feed_forward.w3.weight"),
            &[INTERMEDIATE, HIDDEN],
            &w3,
        );
        push_bf16(
            &mut shard,
            &format!("{p}.feed_forward.w2.weight"),
            &[HIDDEN, INTERMEDIATE],
            &w2,
        );
    }
    shard.write(&ckpt);

    let mut vocab = serde_json::Map::new();
    for id in 0..VOCAB {
        vocab.insert(
            if id == 0 {
                "<bos>".into()
            } else {
                format!("t{id}")
            },
            serde_json::json!(id),
        );
    }
    let tokenizer = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null, "decoder": null,
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<bos>" }
    });
    std::fs::write(ckpt.join("tokenizer.json"), tokenizer.to_string()).unwrap();

    let vindex = dir.path().join("base.vindex3");
    encode_checkpoint(&ckpt, &vindex).unwrap();
    (dir, vindex)
}

fn open_session(vindex: &Path, cache_dir: Option<std::path::PathBuf>) -> Session {
    let mut s = Session::new();
    if let Some(cd) = cache_dir {
        s.set_base_cache_dir(Some(cd.clone()));
        s.set_ref_cache_dir(Some(cd));
    }
    s.execute(&parse(&format!(r#"USE "{}";"#, q(vindex))).unwrap())
        .unwrap();
    s
}

#[test]
fn parallel_warm_resume_and_snapshot_resume_enable_zero_disk_two_stage_sweep() {
    let (dir, vindex) = build_fixture();
    let ov_a = dir.path().join("ov_a");
    let ov_b = dir.path().join("ov_b");
    std::fs::create_dir_all(&ov_a).unwrap();
    std::fs::create_dir_all(&ov_b).unwrap();

    let base_l1_q = lcg_values(Q_HEADS * HEAD_DIM * HIDDEN, 205);
    let mut sa = ShardBuilder::new();
    let mut sb = ShardBuilder::new();
    let va: Vec<f32> = base_l1_q.iter().map(|&v| v + 0.08).collect();
    let vb: Vec<f32> = base_l1_q.iter().map(|&v| v - 0.04).collect();
    push_bf16(
        &mut sa,
        "model.layers.1.self_attn.q_proj.weight",
        &[Q_HEADS * HEAD_DIM, HIDDEN],
        &va,
    );
    push_bf16(
        &mut sb,
        "model.layers.1.self_attn.q_proj.weight",
        &[Q_HEADS * HEAD_DIM, HIDDEN],
        &vb,
    );
    sa.write(&ov_a);
    sb.write(&ov_b);

    let prompts = vec![
        "t1 t2 t3 t4 t5 t6 t7 t8".to_string(),
        "t1 t2 t3 t4 t5 t6 t9 t10".to_string(),
        "t11 t12 t13 t14 t15 t16".to_string(),
        "t20 t21 t22 t23 t24 t25".to_string(),
    ];

    let cache_dir = dir.path().join("cache");
    let mut s = open_session(&vindex, Some(cache_dir));

    // Stage 1: in-RAM SLERP -> snapshot -> mount snapshot directly as resume_overlay!
    let spec = SlerpSpec {
        default_mode: SlerpMode::Lerp,
        default_t: 0.5,
        ..Default::default()
    };
    s.slerp_overlays(ov_a.to_str().unwrap(), Some(ov_b.to_str().unwrap()), &spec)
        .unwrap();
    let snap = s.snapshot_overlay("slerp_parent").unwrap();
    assert!(snap.is_some());

    let res_sum = s.set_resume_overlay_from_snapshot("slerp_parent").unwrap();
    assert!(res_sum.is_some());

    // Parallel warm at L3 across independent top-level trie subtrees!
    let warm = s
        .warm_resume_layer_with_workers(&prompts, Some(3), 4)
        .unwrap();
    assert_eq!(warm.target_layer, 3);
    assert_eq!(warm.warmed, 4);
    assert!(warm.workers_used >= 2);
    assert_eq!(warm.source, "snapshot:slerp_parent");

    // Second warm must hit 100% cache!
    let warm2 = s
        .warm_resume_layer_with_workers(&prompts, Some(3), 4)
        .unwrap();
    assert_eq!(warm2.already_cached, 4);
    assert_eq!(warm2.warmed, 0);

    // Stage 2: mount L3 FFN slot directly on top of `resume_ref` (zero disk writes) and verify L3 resume!
    let patch = FfnSlotPatch {
        slot: 5,
        w1_row: Some(vec![0.25; HIDDEN]),
        w3_row: Some(vec![0.25; HIDDEN]),
        w2_col: Some(vec![0.15; HIDDEN]),
        w1_bf16_u16: None,
        w3_bf16_u16: None,
        w2_bf16_u16: None,
        scale: 1.0,
        w1_scale: 1.0,
        w3_scale: 1.0,
        zero: false,
    };
    s.mount_ffn_slots(
        Some("resume_ref"),
        Some(3),
        &[patch],
        true,
        1e-3,
        Some(0.10),
    )
    .unwrap();
    let ld = s
        .logit_diff(&prompts[0], DlaTarget::Id(1), DlaTarget::Id(2))
        .unwrap();
    assert_eq!(
        ld.resume_layer,
        Some(3),
        "Stage-2 L3 slot sweep on in-RAM snapshot resume parent must resume directly at L3"
    );
}

#[test]
fn relative_assert_frozen_against_resume_ref_closes_gen4_head_blindspot() {
    let (dir, vindex) = build_fixture();
    let parent_dir = dir.path().join("gen4_parent");
    let child_ok_dir = dir.path().join("child_ok");
    let child_leak_dir = dir.path().join("child_leak");
    std::fs::create_dir_all(&parent_dir).unwrap();
    std::fs::create_dir_all(&child_ok_dir).unwrap();
    std::fs::create_dir_all(&child_leak_dir).unwrap();

    // Gen-4 parent modifies L0.w2 AND has a 1-ULP pre-existing delta on L1.H02 (o_proj cols 8..12).
    let base_l0_w2 = lcg_values(HIDDEN * INTERMEDIATE, 113);
    let base_l1_o = lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, 208);
    let base_l3_w2 = fixture_l3_w2();

    let mut parent_l0_w2 = base_l0_w2.clone();
    parent_l0_w2[3 * INTERMEDIATE + 1] += 0.25;

    let mut parent_l1_o = base_l1_o.clone();
    // Touch head 2 (columns 8..12) on non-ballast row 2
    parent_l1_o[2 * (Q_HEADS * HEAD_DIM) + 8] += 0.05;

    let mut sp = ShardBuilder::new();
    push_bf16(
        &mut sp,
        "model.layers.0.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &parent_l0_w2,
    );
    push_bf16(
        &mut sp,
        "model.layers.1.self_attn.o_proj.weight",
        &[HIDDEN, Q_HEADS * HEAD_DIM],
        &parent_l1_o,
    );
    sp.write(&parent_dir);

    // Child OK keeps L0 and L1.H02 bit-identical to parent, modifies only L3.w2 (non-ballast row 2)!
    let mut child_ok_l3_w2 = base_l3_w2.clone();
    child_ok_l3_w2[2 * INTERMEDIATE + 4] += 0.30;
    let mut sc_ok = ShardBuilder::new();
    push_bf16(
        &mut sc_ok,
        "model.layers.0.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &parent_l0_w2,
    );
    push_bf16(
        &mut sc_ok,
        "model.layers.1.self_attn.o_proj.weight",
        &[HIDDEN, Q_HEADS * HEAD_DIM],
        &parent_l1_o,
    );
    push_bf16(
        &mut sc_ok,
        "model.layers.3.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &child_ok_l3_w2,
    );
    sc_ok.write(&child_ok_dir);

    // Child LEAK additionally perturbs L1.H02 by 0.02!
    let mut leak_l1_o = parent_l1_o.clone();
    leak_l1_o[2 * (Q_HEADS * HEAD_DIM) + 9] += 0.02;
    let mut sc_leak = ShardBuilder::new();
    push_bf16(
        &mut sc_leak,
        "model.layers.0.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &parent_l0_w2,
    );
    push_bf16(
        &mut sc_leak,
        "model.layers.1.self_attn.o_proj.weight",
        &[HIDDEN, Q_HEADS * HEAD_DIM],
        &leak_l1_o,
    );
    push_bf16(
        &mut sc_leak,
        "model.layers.3.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &child_ok_l3_w2,
    );
    sc_leak.write(&child_leak_dir);

    let mut s = open_session(&vindex, None);
    s.set_resume_overlay(parent_dir.to_str().unwrap()).unwrap();
    s.apply_external_overlay(&OverlayKind::Safetensors {
        path: child_ok_dir.to_str().unwrap().to_string(),
    })
    .unwrap();

    // Against Base: fails on L0 and L1.H02 (the Gen-4 noise problem!).
    let base_spec = FrozenSpec {
        layers: vec![0],
        heads: vec![(1, 2)],
        ballast: true,
        against: FrozenCompareAgainst::Base,
        ..Default::default()
    };
    let base_rep = s.assert_frozen(&base_spec).unwrap();
    assert!(!base_rep.ok);

    // Against ResumeRef: PASSES with 0 violations on L0 and L1.H02!
    let rel_spec = FrozenSpec {
        layers: vec![0],
        heads: vec![(1, 2)],
        ballast: true,
        against: FrozenCompareAgainst::ResumeRef,
        ..Default::default()
    };
    let (rel_rep, rel_stats_opt) = s.assert_frozen_with_relative_stats(&rel_spec).unwrap();
    assert!(
        rel_rep.ok,
        "unexpected violations: {:?}",
        rel_rep.violations
    );
    let (_, rel_stats) = rel_stats_opt.expect("relative stats returned");
    assert!(rel_stats.per_layer_ffn_frob.contains_key(&3));
    assert!(!rel_stats.per_layer_ffn_frob.contains_key(&0));

    // Mount Child LEAK: `against: ResumeRef` catches L1.H02 leak immediately!
    s.apply_external_overlay(&OverlayKind::Safetensors {
        path: child_leak_dir.to_str().unwrap().to_string(),
    })
    .unwrap();
    let leak_rep = s.assert_frozen(&rel_spec).unwrap();
    assert!(!leak_rep.ok);
    assert!(
        leak_rep
            .violations
            .iter()
            .any(|v| v.category == "head" && v.target == "L01.H02"),
        "expected L01.H02 violation, got {:?}",
        leak_rep.violations
    );
}

#[test]
fn parallel_kl_trie_compare_against_resume_ref_and_readonly_multi_pos_match_serial() {
    let (dir, vindex) = build_fixture();
    let parent_dir = dir.path().join("kl_parent");
    let cand_dir = dir.path().join("kl_cand");
    std::fs::create_dir_all(&parent_dir).unwrap();
    std::fs::create_dir_all(&cand_dir).unwrap();

    let base_l2_w2 = lcg_values(HIDDEN * INTERMEDIATE, 313);
    let base_l3_w2 = lcg_values(HIDDEN * INTERMEDIATE, 413);
    let mut p_l2 = base_l2_w2.clone();
    p_l2[2 * INTERMEDIATE + 1] += 0.25;
    let mut c_l3 = base_l3_w2.clone();
    c_l3[3 * INTERMEDIATE + 2] += 0.35;

    let mut sp = ShardBuilder::new();
    push_bf16(
        &mut sp,
        "model.layers.2.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &p_l2,
    );
    sp.write(&parent_dir);

    let mut sc = ShardBuilder::new();
    push_bf16(
        &mut sc,
        "model.layers.2.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &p_l2,
    );
    push_bf16(
        &mut sc,
        "model.layers.3.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &c_l3,
    );
    sc.write(&cand_dir);

    // 4 items forming 2 shared-prefix subtrees (long 6t shared prefixes + distinct suffixes).
    let items = vec![
        SeqKlBatchItem {
            id: "a1".into(),
            prompt: "t1 t2 t3 t4 t5 t6 t7 t8 t9 t10".into(),
            start_pos: Some(6),
            end_pos: None,
        },
        SeqKlBatchItem {
            id: "b1".into(),
            prompt: "t20 t21 t22 t23 t24 t25 t26 t27 t28".into(),
            start_pos: Some(5),
            end_pos: None,
        },
        SeqKlBatchItem {
            id: "a2".into(),
            prompt: "t1 t2 t3 t4 t5 t6 t11 t12 t13 t14".into(),
            start_pos: Some(6),
            end_pos: None,
        },
        SeqKlBatchItem {
            id: "b2".into(),
            prompt: "t20 t21 t22 t23 t24 t25 t29 t30 t31".into(),
            start_pos: Some(5),
            end_pos: None,
        },
    ];

    let mut s = open_session(&vindex, None);
    s.set_resume_overlay(parent_dir.to_str().unwrap()).unwrap();
    s.apply_external_overlay(&OverlayKind::Safetensors {
        path: cand_dir.to_str().unwrap().to_string(),
    })
    .unwrap();

    // Serial vs Parallel trie KL batch vs Base must be bit-exact!
    let rep_serial = s
        .diff_seq_kl_batch(&DiffSeqKlBatchOptions {
            items: items.clone(),
            teacher_side: SeqKlTeacher::Reference,
            workers: 1,
            compare_against: CompareBaseline::Base,
            ..Default::default()
        })
        .unwrap();
    let rep_par = s
        .diff_seq_kl_batch(&DiffSeqKlBatchOptions {
            items: items.clone(),
            teacher_side: SeqKlTeacher::Reference,
            workers: 4,
            compare_against: CompareBaseline::Base,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(rep_par.workers_used, 2);
    assert!((rep_serial.mean_kl_weighted - rep_par.mean_kl_weighted).abs() < 1e-6);

    // Compare against `resume_ref`: strictly different from Base KL (isolates L3 delta only!).
    let rep_resume = s
        .diff_seq_kl_batch(&DiffSeqKlBatchOptions {
            items: items.clone(),
            teacher_side: SeqKlTeacher::Reference,
            workers: 4,
            compare_against: CompareBaseline::ResumeRef,
            ..Default::default()
        })
        .unwrap();
    assert!(rep_resume.mean_kl_weighted > 0.0);
    assert_ne!(
        (rep_resume.mean_kl_weighted * 1e6).round() as i64,
        (rep_serial.mean_kl_weighted * 1e6).round() as i64
    );

    // V3ReadOnlyView supports multi-position logit_diff_multi & diff_seq_kl concurrently!
    let view = s.v3_read_only_view(true).unwrap();
    let multi = view
        .diff_logit_diff_multi(
            &items[0].prompt,
            &[(DlaTarget::Id(1), DlaTarget::Id(2))],
            Some(&[5, -1]),
        )
        .unwrap();
    assert_eq!(multi.entries.len(), 2);
    let kl_view = view
        .diff_seq_kl_with_baseline(
            &items[0].prompt,
            Some(6),
            None,
            SeqKlTeacher::Reference,
            3,
            3,
            2,
            false,
            CompareBaseline::ResumeRef,
        )
        .unwrap();
    assert!((kl_view.mean_kl - rep_resume.results[0].report.mean_kl).abs() < 1e-6);
}

#[test]
fn diff_trace_divergence_and_rollout_first_divergence_dla_attribute_exact_flip() {
    let (dir, vindex) = build_fixture();
    let cand_dir = dir.path().join("pf_cand");
    std::fs::create_dir_all(&cand_dir).unwrap();

    // Large perturbation on L3.w2 so rollout and paired completions diverge cleanly at L3.
    let base_l3_w2 = lcg_values(HIDDEN * INTERMEDIATE, 413);
    let mut cand_l3_w2 = base_l3_w2.clone();
    for r in 1..HIDDEN {
        if r == 5 {
            continue;
        }
        cand_l3_w2[r * INTERMEDIATE + 3] += 0.8;
    }
    let mut sc = ShardBuilder::new();
    push_bf16(
        &mut sc,
        "model.layers.3.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &cand_l3_w2,
    );
    sc.write(&cand_dir);

    let mut s = open_session(&vindex, None);
    s.apply_external_overlay(&OverlayKind::Safetensors {
        path: cand_dir.to_str().unwrap().to_string(),
    })
    .unwrap();

    // 1. Automated paired P->F first-divergence DLA (`diff_trace_divergence`)
    let div = s
        .diff_trace_divergence(&DiffTraceDivergenceOptions {
            items: vec![
                TraceDivergenceItem {
                    id: "pf1".into(),
                    prompt: "t1 t2 t3 t4".into(),
                    ref_completion: " t5 t6 t7".into(),
                    cand_completion: " t5 t9 t10".into(),
                },
                TraceDivergenceItem {
                    id: "pf2".into(),
                    prompt: "t1 t2 t3 t4".into(),
                    ref_completion: " t8 t11".into(),
                    cand_completion: " t12 t11".into(),
                },
                TraceDivergenceItem {
                    id: "same".into(),
                    prompt: "t1 t2".into(),
                    ref_completion: " t3".into(),
                    cand_completion: " t3".into(),
                },
            ],
            workers: 2,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(div.items_total, 3);
    assert_eq!(div.items_identical, 1);
    assert_eq!(div.items_attributed, 2);
    assert_eq!(div.items[0].status, "attributed");
    assert_eq!(div.items[0].ref_token.as_deref(), Some("t6"));
    assert_eq!(div.items[0].cand_token.as_deref(), Some("t9"));
    assert_eq!(div.items[2].status, "identical");
    assert_eq!(div.culprits.items_attributed, 2);
    assert!(!div.culprits.layers.is_empty());
    assert!(!div.culprits.columns.is_empty());
    // L3 ffn must be the top culprit layer (L0..L2 are untouched!).
    assert_eq!(div.culprits.layers[0].layer, 3);

    // 2. `diff_rollout` with `dla_at_first_divergence: true`
    let ro = s
        .diff_rollout(&DiffRolloutOptions {
            prompts: vec![GreedyPromptSpec {
                id: "r0".into(),
                prompt: "t1 t2 t3 t4 t5".into(),
            }],
            max_new_tokens: 6,
            dla_at_first_divergence: true,
            ..Default::default()
        })
        .unwrap();
    if ro.flipped_count > 0 {
        assert!(ro.items[0].first_flip_dla.is_some());
        assert!(ro.culprits.is_some());
    }

    // 3. `diff_seq_kl` with `dla_top_k_flips: 2`
    let kl = s
        .diff_seq_kl_with_options(
            "t1 t2 t3 t4 t5 t6 t7 t8",
            Some(2),
            None,
            SeqKlTeacher::Reference,
            5,
            3,
            2,
            false,
            CompareBaseline::Base,
            2,
            None,
            Some(8),
            Some(8),
            Some(4),
        )
        .unwrap();
    if kl.exact_top1_flip_count > 0 {
        assert!(!kl.flip_dlas.is_empty());
        assert!(kl.flip_dlas.len() <= 2);
        assert!(kl.flip_culprits.is_some());
    }
}

#[test]
fn parent_relative_overlay_interference_covers_gate_proj_and_spectral_norm() {
    let (dir, vindex) = build_fixture();
    let parent_dir = dir.path().join("int_parent");
    let branch_a = dir.path().join("int_branch_a");
    let branch_b = dir.path().join("int_branch_b");
    std::fs::create_dir_all(&parent_dir).unwrap();
    std::fs::create_dir_all(&branch_a).unwrap();
    std::fs::create_dir_all(&branch_b).unwrap();

    // Shared parent has a large delta on L1.gate_proj and L3.w2.
    let base_g = lcg_values(Q_HEADS * HIDDEN, 214);
    let base_w2 = lcg_values(HIDDEN * INTERMEDIATE, 413);
    let parent_g: Vec<f32> = base_g.iter().map(|&v| v + 0.40).collect();
    let parent_w2: Vec<f32> = base_w2.iter().map(|&v| v + 0.30).collect();

    // Branch A adds incremental delta ONLY on head 0 of L1.gate_proj + row 2 of L3.w2.
    let mut a_g = parent_g.clone();
    for v in a_g.iter_mut().take(HIDDEN) {
        *v += 0.15;
    }
    let mut a_w2 = parent_w2.clone();
    for c in 0..INTERMEDIATE {
        a_w2[2 * INTERMEDIATE + c] += 0.20;
    }

    // Branch B adds orthogonal incremental delta ONLY on head 1 of L1.gate_proj + row 3 of L3.w2.
    let mut b_g = parent_g.clone();
    for j in 0..HIDDEN {
        b_g[HIDDEN + j] += 0.15;
    }
    let mut b_w2 = parent_w2.clone();
    for c in 0..INTERMEDIATE {
        b_w2[3 * INTERMEDIATE + c] += 0.20;
    }

    for (d, g, w2) in [
        (&parent_dir, &parent_g, &parent_w2),
        (&branch_a, &a_g, &a_w2),
        (&branch_b, &b_g, &b_w2),
    ] {
        let mut sh = ShardBuilder::new();
        push_bf16(
            &mut sh,
            "model.layers.1.self_attn.gate_proj.weight",
            &[Q_HEADS, HIDDEN],
            g,
        );
        push_bf16(
            &mut sh,
            "model.layers.3.feed_forward.w2.weight",
            &[HIDDEN, INTERMEDIATE],
            w2,
        );
        sh.write(d);
    }

    let mut s = open_session(&vindex, None);

    // Without parent: inflated positive cosine (> 0.7) due to shared parent delta!
    let abs_rep = s
        .overlay_interference(branch_a.to_str().unwrap(), branch_b.to_str().unwrap(), 32)
        .unwrap();
    assert!(
        abs_rep.global_cosine > 0.70,
        "expected inflated Base-relative cosine, got {}",
        abs_rep.global_cosine
    );

    // With `base_overlay = parent`: incremental deltas are strictly orthogonal (cosine ~ 0.0)!
    let rel_rep = s
        .overlay_interference_with_base(
            branch_a.to_str().unwrap(),
            branch_b.to_str().unwrap(),
            Some(parent_dir.to_str().unwrap()),
            32,
        )
        .unwrap();
    assert!(
        rel_rep.global_cosine.abs() < 0.05,
        "expected near-zero parent-relative cosine, got {}",
        rel_rep.global_cosine
    );
    assert!(rel_rep.base_overlay.is_some());
    // gate_proj head slices must be present in head_interference!
    assert!(
        rel_rep
            .head_interference
            .iter()
            .any(|h| h.layer == 1 && h.matrix == "gate_proj"),
        "expected gate_proj in head_interference: {:?}",
        rel_rep.head_interference
    );
    // Rank-1 single-row incremental delta on L3.w2 must have spectral_ratio ~ 1.0 and effective_rank ~ 1.0!
    let w2_row = rel_rep
        .tensor_interference
        .iter()
        .find(|t| t.layer == Some(3) && t.role == "ffn_down")
        .expect("L3 w2 tensor row");
    assert!(
        w2_row.spectral_ratio_a > 0.95,
        "rank-1 row delta must have spectral_ratio ~ 1.0, got {}",
        w2_row.spectral_ratio_a
    );
    assert!(
        (w2_row.effective_rank_a - 1.0).abs() < 0.1,
        "rank-1 row delta must have effective_rank ~ 1.0, got {}",
        w2_row.effective_rank_a
    );
    assert!(rel_rep.per_layer_summary.contains_key(&3));
    assert!(rel_rep.per_layer_summary[&3].slerp_omega_deg.unwrap() > 80.0);
}

#[test]
fn quiet6_scan_ffn_slots_ranks_by_max_abs_then_rms_and_emits_dz_telemetry() {
    let (_dir, vindex) = build_fixture();
    let s = open_session(&vindex, None);
    let traces = vec![
        NullspaceTraceSpec {
            text: "t1 t2 t3 t4 t5 t6 t7 t8".into(),
            weight: 1.0,
        },
        NullspaceTraceSpec {
            text: "t9 t10 t11 t12 t13 t14 t15".into(),
            weight: 1.0,
        },
    ];
    let rep = s
        .scan_ffn_slots(&ScanFfnSlotsOptions {
            layer: Some(3),
            traces,
            top_k: 6,
            eval_ablation_top_n: 8,
            include_slots: vec![5, 6, 0],
            rank_by: ScanFfnRankBy::MaxAbsThenRms,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(rep.rank_by, ScanFfnRankBy::MaxAbsThenRms);
    assert_eq!(rep.top_slots[0].slot, 5);
    assert_eq!(rep.top_slots[1].slot, 6);
    for e in &rep.requested_slots {
        assert!(e.max_abs_dz.is_some());
        assert!(e.rms_dz.is_some());
        assert!(e.bf16_ulp_count.is_some());
    }
    let s5 = &rep.requested_slots[0];
    let s6 = &rep.requested_slots[1];
    let s0 = &rep.requested_slots[2];
    assert_eq!(s5.max_abs_dz.unwrap(), 0.0);
    assert_eq!(s5.bf16_ulp_count.unwrap(), 0);
    assert!(s6.max_abs_dz.unwrap() < s0.max_abs_dz.unwrap());
}

#[test]
fn warmed_intermediate_layer_hits_for_deeper_child_and_rollout_bf16_dla_never_poisons_f32_cache() {
    let (dir, vindex) = build_fixture();
    let cache_dir = dir.path().join("cache_audit");
    let parent_dir = dir.path().join("parent_l1_l2");
    let child_dir = dir.path().join("child_l3");
    std::fs::create_dir_all(&parent_dir).unwrap();
    std::fs::create_dir_all(&child_dir).unwrap();

    // Parent modifies L1.q_proj AND L2.w2; Child keeps L1 & L2 identical to Parent and edits L3.w2.
    // Warming Parent at L2 must STILL be hit when Child has cand_dirty_layer = 3 > 2!
    let mut p_l1_q = lcg_values(Q_HEADS * HEAD_DIM * HIDDEN, 205);
    p_l1_q[0] += 0.25;
    let mut p_l2_w2 = lcg_values(HIDDEN * INTERMEDIATE, 313);
    p_l2_w2[2 * INTERMEDIATE + 3] += 0.25;
    let mut c_l3_w2 = fixture_l3_w2();
    c_l3_w2[2 * INTERMEDIATE + 4] += 0.90;

    let mut sp = ShardBuilder::new();
    push_bf16(
        &mut sp,
        "model.layers.1.self_attn.q_proj.weight",
        &[Q_HEADS * HEAD_DIM, HIDDEN],
        &p_l1_q,
    );
    push_bf16(
        &mut sp,
        "model.layers.2.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &p_l2_w2,
    );
    sp.write(&parent_dir);

    let mut sc = ShardBuilder::new();
    push_bf16(
        &mut sc,
        "model.layers.1.self_attn.q_proj.weight",
        &[Q_HEADS * HEAD_DIM, HIDDEN],
        &p_l1_q,
    );
    push_bf16(
        &mut sc,
        "model.layers.2.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &p_l2_w2,
    );
    push_bf16(
        &mut sc,
        "model.layers.3.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &c_l3_w2,
    );
    sc.write(&child_dir);

    let mut s = open_session(&vindex, Some(cache_dir));
    s.set_resume_overlay(parent_dir.to_str().unwrap()).unwrap();
    let warm = s
        .warm_resume_layer_with_workers(&["t1 t2 t3 t4 t5".to_string()], Some(2), 1)
        .unwrap();
    assert_eq!(warm.warmed, 1);

    s.apply_external_overlay(&OverlayKind::Safetensors {
        path: child_dir.to_str().unwrap().to_string(),
    })
    .unwrap();
    // Child modifies L3 (cand_dirty_layer=3 > L_warm=2): MUST hit warmed L2 checkpoint!
    let ld_before = s
        .logit_diff("t1 t2 t3 t4 t5", DlaTarget::Id(7), DlaTarget::Id(8))
        .unwrap();
    assert_eq!(
        ld_before.resume_layer,
        Some(2),
        "expected hit on warmed intermediate L2 checkpoint, got {:?}",
        ld_before.resume_layer
    );

    // Run `diff_rollout` with asymmetric `sim_bf16=Some(true), sim_bf16_ref=false` and
    // `dla_at_first_divergence=true` on this f32 session — must NOT poison subsequent f32 caches!
    let f32_ref_before = s
        .diff_dla(
            "t1 t2 t3 t4",
            DlaTarget::Id(7),
            DlaTarget::Id(8),
            None,
            Some(4),
            Some(4),
            Some(2),
        )
        .unwrap();

    let ro = s
        .diff_rollout(&DiffRolloutOptions {
            prompts: vec![GreedyPromptSpec {
                id: "bf16_iso".into(),
                prompt: "t1 t2 t3 t4".into(),
            }],
            max_new_tokens: 4,
            sim_bf16: Some(true),
            sim_bf16_ref: false,
            compare_against: CompareBaseline::Base,
            dla_at_first_divergence: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(ro.prompts_evaluated, 1);

    // Fresh f32 session sharing the same disk cache must reproduce f32_ref_before bit-for-bit!
    let mut s2 = open_session(&vindex, Some(dir.path().join("cache_audit")));
    s2.apply_external_overlay(&OverlayKind::Safetensors {
        path: child_dir.to_str().unwrap().to_string(),
    })
    .unwrap();
    let f32_ref_after = s2
        .diff_dla(
            "t1 t2 t3 t4",
            DlaTarget::Id(7),
            DlaTarget::Id(8),
            None,
            Some(4),
            Some(4),
            Some(2),
        )
        .unwrap();
    assert_eq!(
        f32_ref_before.base_logit_diff,
        f32_ref_after.base_logit_diff
    );
    assert_eq!(
        f32_ref_before.candidate_logit_diff,
        f32_ref_after.candidate_logit_diff
    );
}
