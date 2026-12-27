//! Integration tests for `diff_seq_kl` margin erosion & persistent Ref disk cache,
//! `diff_rollout` butterfly-chaos canary, `layer_chaos_profile` downstream amplification,
//! `scan_ffn_slots` empirical FFN slot scanner, and `fit_swiglu_neuron` native gate synthesis.

use std::path::{Path, PathBuf};

use larql_lql::ast::OverlayKind;
use larql_lql::operations::{
    DiffRolloutOptions, DiffSeqKlBatchOptions, DlaTarget, FitSwigluNeuronOptions,
    FitSwigluNeuronsOptions, FitSwigluTokenDelta, GreedyPromptSpec, LayerChaosOptions,
    NullspaceTraceSpec, RolloutStartSpec, ScaleOverlayOptions, ScanFfnSlotsOptions, SeqKlBatchItem,
    SeqKlTeacher, SwigluNeuronSpec,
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

struct HybridFixture {
    _dir: tempfile::TempDir,
    ckpt: PathBuf,
    container: PathBuf,
    ref_ckpt: PathBuf,
    cand_ckpt: PathBuf,
}

fn build_hybrid_fixture() -> HybridFixture {
    let dir = tempfile::tempdir().unwrap();
    let ckpt = dir.path().join("base_ckpt");
    let ref_ckpt = dir.path().join("ref_ckpt");
    let cand_ckpt = dir.path().join("cand_ckpt");
    std::fs::create_dir_all(&ckpt).unwrap();
    std::fs::create_dir_all(&ref_ckpt).unwrap();
    std::fs::create_dir_all(&cand_ckpt).unwrap();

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
            "full_attention": {
                "rope_type": "default",
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.5
            },
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": 10000.0
            }
        }
    });
    for d in [&ckpt, &ref_ckpt, &cand_ckpt] {
        std::fs::write(d.join("config.json"), config.to_string()).unwrap();
    }

    let mut base_shard = ShardBuilder::new();
    let mut ref_shard = ShardBuilder::new();
    let mut cand_shard = ShardBuilder::new();

    let emb = lcg_values(VOCAB * HIDDEN, 1);
    let emb_norm = norm_values(HIDDEN, 2);
    for sh in [&mut base_shard, &mut ref_shard, &mut cand_shard] {
        push_bf16(sh, "model.embed_tokens.weight", &[VOCAB, HIDDEN], &emb);
        push_bf16(sh, "model.embedding_norm.weight", &[HIDDEN], &emb_norm);
    }

    let layer_kinds = ["conv", "sliding_attention", "conv", "full_attention"];
    for (layer, &kind) in layer_kinds.iter().enumerate() {
        let seed = 100 + layer as u64 * 30;
        let p = format!("model.layers.{layer}");
        let op_norm = norm_values(HIDDEN, seed);
        let post_op_norm = norm_values(HIDDEN, seed + 1);
        let mut post_ffn_norm = norm_values(HIDDEN, seed + 2);
        // Zero two ballast dimensions at L3 to verify strict zero-ballast invariants.
        if layer == 3 {
            post_ffn_norm[0] = 0.0;
            post_ffn_norm[HIDDEN - 1] = 0.0;
        }
        let ffn_norm = norm_values(HIDDEN, seed + 3);
        for sh in [&mut base_shard, &mut ref_shard, &mut cand_shard] {
            push_bf16(
                sh,
                &format!("{p}.operator_norm.weight"),
                &[HIDDEN],
                &op_norm,
            );
            push_bf16(
                sh,
                &format!("{p}.post_operator_norm.weight"),
                &[HIDDEN],
                &post_op_norm,
            );
            push_bf16(
                sh,
                &format!("{p}.post_ffn_norm.weight"),
                &[HIDDEN],
                &post_ffn_norm,
            );
            push_bf16(sh, &format!("{p}.ffn_norm.weight"), &[HIDDEN], &ffn_norm);
        }

        if kind == "conv" {
            let in_p = lcg_values(3 * HIDDEN * HIDDEN, seed + 4);
            let conv_w = lcg_values(HIDDEN * CONV_L_CACHE, seed + 5);
            let out_p = lcg_values(HIDDEN * HIDDEN, seed + 6);
            for sh in [&mut base_shard, &mut ref_shard, &mut cand_shard] {
                push_bf16(
                    sh,
                    &format!("{p}.conv.in_proj.weight"),
                    &[3 * HIDDEN, HIDDEN],
                    &in_p,
                );
                push_bf16(
                    sh,
                    &format!("{p}.conv.conv.weight"),
                    &[HIDDEN, 1, CONV_L_CACHE],
                    &conv_w,
                );
                push_bf16(
                    sh,
                    &format!("{p}.conv.out_proj.weight"),
                    &[HIDDEN, HIDDEN],
                    &out_p,
                );
            }
        } else {
            let qp = lcg_values(Q_HEADS * HEAD_DIM * HIDDEN, seed + 4);
            let kp = lcg_values(KV_HEADS * HEAD_DIM * HIDDEN, seed + 5);
            let vp = lcg_values(KV_HEADS * HEAD_DIM * HIDDEN, seed + 6);
            let op = lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, seed + 7);
            let qn = norm_values(HEAD_DIM, seed + 8);
            let kn = norm_values(HEAD_DIM, seed + 9);
            let gp = lcg_values(Q_HEADS * HIDDEN, seed + 10);

            // Ref shifts L1 o_proj slightly; Cand shifts L1 o_proj strongly to induce flips +
            // downstream L2 ShortConv chaos!
            let mut op_ref = op.clone();
            let mut op_cand = op.clone();
            if layer == 1 {
                for (i, v) in op_ref.iter_mut().enumerate() {
                    *v += if i % 2 == 0 { 0.03 } else { -0.02 };
                }
                for (i, v) in op_cand.iter_mut().enumerate() {
                    *v += if i % 2 == 0 { 0.45 } else { -0.35 };
                }
            }
            for (sh, o_mat) in [
                (&mut base_shard, &op),
                (&mut ref_shard, &op_ref),
                (&mut cand_shard, &op_cand),
            ] {
                push_bf16(
                    sh,
                    &format!("{p}.self_attn.q_proj.weight"),
                    &[Q_HEADS * HEAD_DIM, HIDDEN],
                    &qp,
                );
                push_bf16(
                    sh,
                    &format!("{p}.self_attn.k_proj.weight"),
                    &[KV_HEADS * HEAD_DIM, HIDDEN],
                    &kp,
                );
                push_bf16(
                    sh,
                    &format!("{p}.self_attn.v_proj.weight"),
                    &[KV_HEADS * HEAD_DIM, HIDDEN],
                    &vp,
                );
                push_bf16(
                    sh,
                    &format!("{p}.self_attn.o_proj.weight"),
                    &[HIDDEN, Q_HEADS * HEAD_DIM],
                    o_mat,
                );
                push_bf16(
                    sh,
                    &format!("{p}.self_attn.q_norm.weight"),
                    &[HEAD_DIM],
                    &qn,
                );
                push_bf16(
                    sh,
                    &format!("{p}.self_attn.k_norm.weight"),
                    &[HEAD_DIM],
                    &kn,
                );
                push_bf16(
                    sh,
                    &format!("{p}.self_attn.gate_proj.weight"),
                    &[Q_HEADS, HIDDEN],
                    &gp,
                );
            }
        }

        let mut w1 = lcg_values(INTERMEDIATE * HIDDEN, seed + 11);
        let mut w2 = lcg_values(HIDDEN * INTERMEDIATE, seed + 12);
        let mut w3 = lcg_values(INTERMEDIATE * HIDDEN, seed + 13);
        // Make slots 5 (0.01x) and 6 (0.02x) at L3 dormant so `scan_ffn_slots` picks slot 5
        // first and multi-neuron `fit_swiglu_neurons` has two clean dormant slots.
        if layer == 3 {
            for j in 0..HIDDEN {
                w1[5 * HIDDEN + j] *= 0.01;
                w3[5 * HIDDEN + j] *= 0.01;
                w2[j * INTERMEDIATE + 5] *= 0.01;
                w1[6 * HIDDEN + j] *= 0.02;
                w3[6 * HIDDEN + j] *= 0.02;
                w2[j * INTERMEDIATE + 6] *= 0.02;
            }
        }
        for sh in [&mut base_shard, &mut ref_shard, &mut cand_shard] {
            push_bf16(
                sh,
                &format!("{p}.feed_forward.w1.weight"),
                &[INTERMEDIATE, HIDDEN],
                &w1,
            );
            push_bf16(
                sh,
                &format!("{p}.feed_forward.w2.weight"),
                &[HIDDEN, INTERMEDIATE],
                &w2,
            );
            push_bf16(
                sh,
                &format!("{p}.feed_forward.w3.weight"),
                &[INTERMEDIATE, HIDDEN],
                &w3,
            );
        }
    }
    base_shard.write(&ckpt);
    ref_shard.write(&ref_ckpt);
    cand_shard.write(&cand_ckpt);

    let container = dir.path().join("hybrid.vindex3");
    encode_checkpoint(&ckpt, &container).expect("encode hybrid fixture");

    let mut vocab = serde_json::Map::new();
    for i in 0..VOCAB {
        let tok = match i {
            28 => "</think>".to_string(),
            29 => "<|im_end|>".to_string(),
            _ => format!("[{i}]"),
        };
        vocab.insert(tok, i.into());
    }
    let tokenizer = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "WhitespaceSplit"}, "post_processor": null,
        "decoder": null,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[0]"}
    });
    std::fs::write(container.join("tokenizer.json"), tokenizer.to_string()).unwrap();

    HybridFixture {
        _dir: dir,
        ckpt,
        container,
        ref_ckpt,
        cand_ckpt,
    }
}

fn open_session(container: &Path, ref_cache: Option<&Path>) -> Session {
    let mut s = Session::new();
    if let Some(rc) = ref_cache {
        s.set_ref_cache_dir(Some(rc.to_path_buf()));
    }
    s.execute(&parse(&format!("USE \"{}\";", q(container))).unwrap())
        .unwrap();
    s
}

#[test]
fn diff_seq_kl_persists_ref_cache_on_disk_and_reports_margin_erosion() {
    let fx = build_hybrid_fixture();
    let cache_dir = fx._dir.path().join("ref_cache");
    let prompt = "[1] [2] [3] [4] [5] [6] [7] [8]";

    // Session 1: cold Ref miss -> warms disk Ref normed cache & RAM Ref logits.
    let mut s1 = open_session(&fx.container, Some(&cache_dir));
    s1.set_ref_overlay(fx.ref_ckpt.to_str().unwrap()).unwrap();
    s1.apply_external_overlay(&OverlayKind::Safetensors {
        path: fx.cand_ckpt.to_str().unwrap().to_string(),
    })
    .unwrap();

    let cold = s1
        .diff_seq_kl(
            prompt,
            Some(2),
            None,
            SeqKlTeacher::Reference,
            4,
            3,
            2,
            true,
        )
        .unwrap();
    assert!(!cold.ref_cached);
    assert_eq!(cold.ref_cache_tier, "miss");
    assert_eq!(cold.positions_scored, 6);
    assert!(cold.mean_kl > 1e-6);
    assert_eq!(
        cold.exact_top1_flip_count,
        cold.per_token
            .iter()
            .filter(|p| p.teacher_top1_id != p.student_top1_id)
            .count()
    );
    assert!(!cold.worst_margin_erosions.is_empty());
    assert!((cold.worst_margin_erosions[0].margin_erosion - cold.max_margin_erosion).abs() < 1e-6);

    // Same session repeat hits RAM tier.
    let ram_hit = s1
        .diff_seq_kl(
            prompt,
            Some(2),
            None,
            SeqKlTeacher::Reference,
            4,
            3,
            2,
            false,
        )
        .unwrap();
    assert!(ram_hit.ref_cached);
    assert_eq!(ram_hit.ref_cache_tier, "ram");
    assert!((ram_hit.mean_kl - cold.mean_kl).abs() < 1e-9);

    // Fresh Session 2 with the same `--ref-cache` hits DISK tier (0 Ref transformer layers!)
    // and matches Session 1 bit-for-bit.
    let mut s2 = open_session(&fx.container, Some(&cache_dir));
    s2.set_ref_overlay(fx.ref_ckpt.to_str().unwrap()).unwrap();
    s2.apply_external_overlay(&OverlayKind::Safetensors {
        path: fx.cand_ckpt.to_str().unwrap().to_string(),
    })
    .unwrap();
    let disk_hit = s2
        .diff_seq_kl(
            prompt,
            Some(2),
            None,
            SeqKlTeacher::Reference,
            4,
            3,
            2,
            false,
        )
        .unwrap();
    assert!(disk_hit.ref_cached);
    assert_eq!(disk_hit.ref_cache_tier, "disk");
    assert_eq!(disk_hit.resume_layer, Some(1));
    assert!((disk_hit.mean_kl - cold.mean_kl).abs() < 1e-9);
    assert_eq!(disk_hit.exact_top1_flip_count, cold.exact_top1_flip_count);
    assert!((disk_hit.max_margin_erosion - cold.max_margin_erosion).abs() < 1e-6);

    // Interleaved multi-entry prefix cache parity: A1, B1, A2, B2 in one session vs fresh.
    let a1 = "[1] [2] [3] [4] [5] [10] [11]";
    let b1 = "[20] [21] [22] [23] [24] [10] [11]";
    let a2 = "[1] [2] [3] [4] [5] [12] [13]";
    let b2 = "[20] [21] [22] [23] [24] [14] [15]";
    let _ = s2.predict(a1, 3).unwrap();
    let _ = s2.predict(b1, 3).unwrap();
    let p_a2 = s2.predict(a2, 3).unwrap();
    let p_b2 = s2.predict(b2, 3).unwrap();

    for (pr, got) in [(a2, p_a2), (b2, p_b2)] {
        let mut fresh = open_session(&fx.container, None);
        fresh
            .apply_external_overlay(&OverlayKind::Safetensors {
                path: fx.cand_ckpt.to_str().unwrap().to_string(),
            })
            .unwrap();
        let exp = fresh.predict(pr, 3).unwrap();
        assert_eq!(got.top[0].token_id, exp.top[0].token_id);
        assert!((got.top[0].probability - exp.top[0].probability).abs() < 1e-5);
    }
    let _ = fx.ckpt;
}

#[test]
fn diff_rollout_detects_first_flip_closure_drift_and_persists_ref_cache() {
    let fx = build_hybrid_fixture();
    let cache_dir = fx._dir.path().join("rollout_cache");
    let prompts = vec![
        GreedyPromptSpec {
            id: "p0".into(),
            prompt: "[1] [2] [3] [4]".into(),
        },
        GreedyPromptSpec {
            id: "p1".into(),
            prompt: "[1] [2] [3] [4] [9] [10]".into(),
        },
    ];
    let opts = DiffRolloutOptions {
        prompts,
        max_new_tokens: 12,
        stop_tokens: Vec::new(),
        borderline_margin: 0.3,
        closure_token: Some("</think>".into()),
        include_text: true,
        ..DiffRolloutOptions::default()
    };

    // 1. Identical Ref == Cand must report 100% exact_match and 0.0 closure drift.
    let mut s1 = open_session(&fx.container, Some(&cache_dir));
    s1.set_ref_overlay(fx.ref_ckpt.to_str().unwrap()).unwrap();
    s1.apply_external_overlay(&OverlayKind::Safetensors {
        path: fx.ref_ckpt.to_str().unwrap().to_string(),
    })
    .unwrap();
    let id_rep = s1.diff_rollout(&opts).unwrap();
    assert_eq!(id_rep.exact_match_count, 2);
    assert!((id_rep.exact_match_rate - 1.0).abs() < 1e-6);
    assert_eq!(id_rep.flipped_count, 0);
    assert_eq!(id_rep.ref_cached_count, 0);
    assert!(id_rep.max_abs_closure_drift.unwrap_or(1.0) < 1e-5);

    // 2. Switching to shifted Cand in a FRESH session hits disk Ref rollout cache (2/2 cached)
    //    and detects first_flip_pos + non-zero closure logit drift!
    let mut s2 = open_session(&fx.container, Some(&cache_dir));
    s2.set_ref_overlay(fx.ref_ckpt.to_str().unwrap()).unwrap();
    s2.apply_external_overlay(&OverlayKind::Safetensors {
        path: fx.cand_ckpt.to_str().unwrap().to_string(),
    })
    .unwrap();
    let diff_rep = s2.diff_rollout(&opts).unwrap();
    assert_eq!(diff_rep.ref_cached_count, 2);
    assert_eq!(diff_rep.prompts_evaluated, 2);
    assert!(
        diff_rep.flipped_count > 0 || diff_rep.max_abs_closure_drift.unwrap_or(0.0) > 1e-4,
        "expected shifted overlay to cause flip or closure drift: {diff_rep:?}"
    );
    for it in &diff_rep.items {
        if !it.exact_match {
            assert!(it.first_flip_pos.is_some());
            assert!(it.first_flip_ref_token.is_some());
            assert!(it.first_flip_cand_token.is_some());
            assert!(it.first_flip_ref_margin.is_some());
        }
        assert!(it.mean_closure_drift.is_some());
    }
}

#[test]
fn layer_chaos_profile_tracks_downstream_shortconv_amplification_and_logit_kl() {
    let fx = build_hybrid_fixture();
    let mut s = open_session(&fx.container, None);
    s.set_ref_overlay(fx.ref_ckpt.to_str().unwrap()).unwrap();
    s.apply_external_overlay(&OverlayKind::Safetensors {
        path: fx.cand_ckpt.to_str().unwrap().to_string(),
    })
    .unwrap();

    // Edit is on L1 (`sliding_attention`), followed by L2 (`conv` / ShortConv) and L3 (`full_attention`).
    let rep = s
        .layer_chaos_profile(&LayerChaosOptions {
            prompt: "[1] [2] [3] [4] [5] [6] [7] [8]".into(),
            start_layer: Some(0),
            end_layer: Some(3),
            start_pos: None,
            end_pos: None,
            include_logit_kl: true,
            max_logit_positions: 8,
            ..LayerChaosOptions::default()
        })
        .unwrap();

    assert_eq!(rep.first_dirty_layer, Some(1));
    assert_eq!(rep.edited_layers, vec![1]);
    assert_eq!(rep.downstream_recurrent_layers_crossed, 1); // L2 is ShortConv!
    assert_eq!(rep.layers.len(), 4);
    assert!(rep.layers[0].rel_hidden_delta_mean < 1e-12); // L0 identical
    assert_eq!(rep.first_nonzero_delta_layer, Some(1));
    assert!(rep.layers[1].is_edited && rep.layers[1].rel_hidden_delta_mean > 0.0);
    assert!(rep.layers[2].is_recurrent && rep.layers[2].layer_type == "conv");
    assert!(rep.layers[2].amplification_ratio.is_some());
    assert!(rep.layers[3].logit_kl_mean.unwrap_or(0.0) > 1e-6);
    assert!(rep.final_logit_kl_mean.unwrap_or(0.0) > 1e-6);
}

#[test]
fn scan_ffn_slots_finds_dormant_slot_with_exact_ballast_masked_ablation_kl() {
    let fx = build_hybrid_fixture();
    let s = open_session(&fx.container, None);
    let traces = vec![
        NullspaceTraceSpec {
            text: "[1] [2] [3] [4] [5] [6] [7] [8]".into(),
            weight: 1.0,
        },
        NullspaceTraceSpec {
            text: "[9] [10] [11] [12] [13] [14]".into(),
            weight: 1.0,
        },
    ];
    let opts = ScanFfnSlotsOptions {
        layer: Some(3),
        traces,
        top_k: 5,
        eval_ablation_top_n: 8,
        include_slots: vec![5, 0],
        exclude_slots: vec![],
        protect_modified_slots: true,
        zero_ballast: true,
        max_ablation_tokens: 0,
        ..Default::default()
    };

    // First scan warms L3 layer checkpoint; second scan resumes directly from L3!
    let r1 = s.scan_ffn_slots(&opts).unwrap();
    assert_eq!(r1.layer, 3);
    assert_eq!(r1.total_slots, INTERMEDIATE);
    assert_eq!(r1.ballast_dims_zeroed, 2); // L3 post_ffn_norm has dims 0 and 15 zeroed!
    assert_eq!(r1.ablation_mode, "exact_last_layer_jacobian");
    assert_eq!(r1.resumed_traces, 0);
    // Dormant slot 5 must rank #1 quietest with strictly smaller ablation KL than active slot 0!
    assert_eq!(r1.top_slots[0].slot, 5);
    let slot5 = &r1.requested_slots[0];
    let slot0 = &r1.requested_slots[1];
    assert_eq!(slot5.slot, 5);
    assert_eq!(slot0.slot, 0);
    assert!(slot5.rms_impact < slot0.rms_impact * 0.01);
    assert!(slot5.ablation_mean_kl.unwrap() < slot0.ablation_mean_kl.unwrap() * 0.01);

    let r2 = s.scan_ffn_slots(&opts).unwrap();
    assert_eq!(r2.resumed_traces, 2);
    assert!(
        (r2.top_slots[0].ablation_mean_kl.unwrap() - r1.top_slots[0].ablation_mean_kl.unwrap())
            .abs()
            < 1e-12
    );
}

#[test]
fn fit_swiglu_neuron_synthesizes_gate_hits_token_deltas_and_preserves_ballast_and_neg_kl() {
    let fx = build_hybrid_fixture();
    let mut s = open_session(&fx.container, None);

    // Target positive prompts end with distinct token context `[25] [26]`; negative traces use
    // disjoint tokens `[1..14]`.
    let pos_prompts = vec![
        "[18] [19] [25] [26]".to_string(),
        "[20] [21] [25] [26]".to_string(),
        "[22] [23] [25] [26]".to_string(),
    ];
    let neg_traces = vec![
        NullspaceTraceSpec {
            text: "[1] [2] [3] [4] [5] [6] [7]".into(),
            weight: 1.0,
        },
        NullspaceTraceSpec {
            text: "[8] [9] [10] [11] [12] [13] [14]".into(),
            weight: 1.0,
        },
    ];
    let neg_prompts = vec!["[1] [2] [3] [25]".to_string()];

    let opts = FitSwigluNeuronOptions {
        layer: Some(3),
        slot: 5, // Dormant L3 slot from fixture!
        pos_prompts,
        neg_traces,
        neg_prompts,
        token_deltas: vec![
            FitSwigluTokenDelta {
                target: DlaTarget::Text("[15]".into()),
                delta: -0.15,
            },
            FitSwigluTokenDelta {
                target: DlaTarget::Text("[16]".into()),
                delta: 0.15,
            },
        ],
        pos_tgt: 6.0,
        neg_tgt: -7.0,
        l2: 0.005,
        neg_weight: 4.0,
        hard_neg_weight: 10.0,
        max_iter: 80,
        w2_ridge: 1e-4,
        max_w2_norm: None,
        jacobian_samples: 3,
        center_vocab: true,
        zero_ballast: true,
        dry_run: false,
        ..FitSwigluNeuronOptions::default()
    };

    let rep = s.fit_swiglu_neuron(&opts).unwrap();
    assert!(rep.applied);
    assert_eq!(rep.layer, 3);
    assert_eq!(rep.slot, 5);
    assert_eq!(rep.ballast_dims_zeroed, 2);
    assert!(
        rep.max_ballast_drift < 1e-9,
        "ballast drift must be strictly zero, got {}",
        rep.max_ballast_drift
    );
    assert!(
        rep.act_pos_mean > 1.0 && rep.snr > 10.0,
        "expected sharp SwiGLU gate SNR > 10x, got pos_mean={} neg_max={} snr={}",
        rep.act_pos_mean,
        rep.act_neg_trace_max.max(rep.act_neg_prompt_max),
        rep.snr
    );
    assert_eq!(rep.token_outcomes.len(), 2);
    // Token [15] moved strongly negative, token [16] moved strongly positive!
    assert!(
        rep.token_outcomes[0].actual_mean_delta < -0.10
            && rep.token_outcomes[0].residual.abs() < 0.06,
        "expected [15] shift ~-0.15, got {:?}",
        rep.token_outcomes[0]
    );
    assert!(
        rep.token_outcomes[1].actual_mean_delta > 0.10
            && rep.token_outcomes[1].residual.abs() < 0.06,
        "expected [16] shift ~+0.15, got {:?}",
        rep.token_outcomes[1]
    );

    // Immediately verify in RAM via `diff_seq_kl` on a protected negative trace: near-zero KL!
    let kl = s
        .diff_seq_kl(
            "[1] [2] [3] [4] [5] [6] [7]",
            None,
            None,
            SeqKlTeacher::Reference,
            3,
            3,
            2,
            false,
        )
        .unwrap();
    assert_eq!(kl.resume_layer, Some(3));
    assert!(
        kl.mean_kl < 1e-2,
        "expected near-zero KL on negative trace after L3 SwiGLU graft, got {}",
        kl.mean_kl
    );
}

#[test]
fn diff_rollout_anchor_slicing_and_sim_bf16_fragility_work() {
    let fx = build_hybrid_fixture();
    let mut s = open_session(&fx.container, None);
    s.set_ref_overlay(fx.ref_ckpt.to_str().unwrap()).unwrap();
    s.apply_external_overlay(&OverlayKind::Safetensors {
        path: fx.ref_ckpt.to_str().unwrap().to_string(),
    })
    .unwrap();

    // 1. Mid-trace anchor slicing right before `</think>` (`anchor_offset_tokens = -2`).
    let full_trace = "[1] [2] [3] [4] [5] [6] </think> [10] [11] [12]";
    let ro_anchor = s
        .diff_rollout(&DiffRolloutOptions {
            prompts: vec![GreedyPromptSpec {
                id: "t0".into(),
                prompt: full_trace.into(),
            }],
            default_start: Some(RolloutStartSpec {
                start_at: None,
                start_anchor: Some("</think>".into()),
                anchor_offset_tokens: -2,
            }),
            max_new_tokens: 8,
            low_margin_threshold: 0.15,
            sim_bf16: Some(true),
            sim_bf16_ref: false,
            ..DiffRolloutOptions::default()
        })
        .unwrap();
    assert!(ro_anchor.sim_bf16);
    assert!(!ro_anchor.sim_bf16_ref);
    assert_eq!(ro_anchor.items[0].full_prompt_tokens, 10);
    assert_eq!(ro_anchor.items[0].prompt_tokens, 4); // 6 tokens before `</think>` minus 2 = 4!
    assert!(ro_anchor.items[0].anchor_matched);
    assert!(ro_anchor.bf16_fragility_score >= 0.0 && ro_anchor.bf16_fragility_score <= 1.0);

    // 2. Identical Ref == Cand under `sim_bf16 = true` vs `f32` Ref in `layer_chaos_profile`
    //    must expose a non-zero 1-ULP `bf16` rounding floor starting at layer 0!
    let ch_bf16 = s
        .layer_chaos_profile(&LayerChaosOptions {
            prompt: "[1] [2] [3] [4] [5] [6]".into(),
            sim_bf16: Some(true),
            sim_bf16_ref: false,
            include_logit_kl: true,
            ..LayerChaosOptions::default()
        })
        .unwrap();
    assert!(ch_bf16.sim_bf16);
    assert_eq!(ch_bf16.start_layer, 0);
    assert!(
        ch_bf16.layers[0].rel_hidden_delta_mean > 0.0,
        "expected non-zero bf16 ULP delta at L0, got {}",
        ch_bf16.layers[0].rel_hidden_delta_mean
    );
    assert!(ch_bf16.final_rel_hidden_delta_mean > 0.0);
}

#[test]
fn scale_overlay_sweeps_alpha_relative_to_ref_in_ram_with_zero_disk_io() {
    let fx = build_hybrid_fixture();
    let mut s = open_session(&fx.container, None);
    s.set_ref_overlay(fx.ref_ckpt.to_str().unwrap()).unwrap();
    s.apply_external_overlay(&OverlayKind::Safetensors {
        path: fx.cand_ckpt.to_str().unwrap().to_string(),
    })
    .unwrap();
    s.snapshot_overlay("cand_full").unwrap();

    let prompt = "[1] [2] [3] [4] [5] [6]";
    let kl_full = s
        .diff_seq_kl(prompt, None, None, SeqKlTeacher::Reference, 3, 3, 2, false)
        .unwrap();

    // Scale to alpha = 0.0 relative to Ref -> must match Ref with exact 0.0 KL!
    let r0 = s
        .scale_overlay(&ScaleOverlayOptions {
            scale: 0.0,
            relative_to_ref: true,
            source_snapshot: Some("cand_full".into()),
            ..ScaleOverlayOptions::default()
        })
        .unwrap();
    assert!(r0.relative_to_ref);
    let kl_zero = s
        .diff_seq_kl(prompt, None, None, SeqKlTeacher::Reference, 3, 3, 2, false)
        .unwrap();
    assert!(kl_zero.ref_cached);
    assert!(
        kl_zero.mean_kl < 1e-7,
        "alpha=0.0 relative to Ref must give 0 KL, got {}",
        kl_zero.mean_kl
    );

    // Scale to alpha = 0.5 relative to Ref -> strictly intermediate KL between 0 and full!
    let r_half = s
        .scale_overlay(&ScaleOverlayOptions {
            scale: 0.5,
            layers: Some(vec![1]),
            relative_to_ref: true,
            source_snapshot: Some("cand_full".into()),
            ..ScaleOverlayOptions::default()
        })
        .unwrap();
    assert_eq!(r_half.tensors_scaled, 1);
    let kl_half = s
        .diff_seq_kl(prompt, None, None, SeqKlTeacher::Reference, 3, 3, 2, false)
        .unwrap();
    assert!(kl_half.ref_cached);
    assert!(
        kl_half.mean_kl > 1e-6 && kl_half.mean_kl < kl_full.mean_kl,
        "expected 0 < kl_half ({}) < kl_full ({})",
        kl_half.mean_kl,
        kl_full.mean_kl
    );
}

#[test]
fn diff_seq_kl_batch_parallel_workers_match_serial_bit_for_bit() {
    let fx = build_hybrid_fixture();
    let mut s = open_session(&fx.container, None);
    s.set_ref_overlay(fx.ref_ckpt.to_str().unwrap()).unwrap();
    s.apply_external_overlay(&OverlayKind::Safetensors {
        path: fx.cand_ckpt.to_str().unwrap().to_string(),
    })
    .unwrap();
    let items = vec![
        SeqKlBatchItem {
            id: "a".into(),
            prompt: "[1] [2] [3] [4] [5] [6]".into(),
            start_pos: Some(1),
            end_pos: None,
        },
        SeqKlBatchItem {
            id: "b".into(),
            prompt: "[7] [8] [9] [10] [11] [12]".into(),
            start_pos: Some(1),
            end_pos: None,
        },
        SeqKlBatchItem {
            id: "c".into(),
            prompt: "[13] [14] [15] [16] [17] [18]".into(),
            start_pos: Some(1),
            end_pos: None,
        },
    ];
    let serial = s
        .diff_seq_kl_batch(&DiffSeqKlBatchOptions {
            items: items.clone(),
            workers: 1,
            ..DiffSeqKlBatchOptions::default()
        })
        .unwrap();
    let parallel = s
        .diff_seq_kl_batch(&DiffSeqKlBatchOptions {
            items,
            workers: 3,
            ..DiffSeqKlBatchOptions::default()
        })
        .unwrap();
    assert_eq!(parallel.workers_used, 3);
    assert_eq!(parallel.items_scored, 3);
    assert_eq!(parallel.ref_ram_hits, 3);
    assert!((parallel.mean_kl_weighted - serial.mean_kl_weighted).abs() < 1e-12);
    for (p, r) in parallel.results.iter().zip(&serial.results) {
        assert_eq!(p.id, r.id);
        assert!((p.report.mean_kl - r.report.mean_kl).abs() < 1e-12);
        assert_eq!(
            p.report.exact_top1_flip_count,
            r.report.exact_top1_flip_count
        );
    }
}

#[test]
fn fit_swiglu_neurons_synthesizes_multiple_gates_with_single_capture_and_joint_verify() {
    let fx = build_hybrid_fixture();
    let mut s = open_session(&fx.container, None);
    let rep = s
        .fit_swiglu_neurons(&FitSwigluNeuronsOptions {
            layer: Some(3),
            neurons: vec![
                SwigluNeuronSpec {
                    id: "n1".into(),
                    slot: Some(5),
                    pos_prompts: vec!["[18] [19] [25] [26]".into(), "[20] [21] [25] [26]".into()],
                    neg_prompts: vec!["[1] [2] [3] [25]".into()],
                    token_deltas: vec![FitSwigluTokenDelta {
                        target: DlaTarget::Text("[15]".into()),
                        delta: -0.15,
                    }],
                    ..SwigluNeuronSpec::default()
                },
                SwigluNeuronSpec {
                    id: "n2".into(),
                    slot: None, // Auto-selects dormant slot 6 (0-flip quietest unused slot)!
                    pos_prompts: vec!["[22] [23] [27] [28]".into(), "[24] [25] [27] [28]".into()],
                    neg_prompts: vec!["[4] [5] [6] [27]".into()],
                    token_deltas: vec![FitSwigluTokenDelta {
                        target: DlaTarget::Text("[16]".into()),
                        delta: 0.15,
                    }],
                    focal_pass: Some(true),
                    ridge_v: Some(true),
                    ..SwigluNeuronSpec::default()
                },
            ],
            neg_traces: vec![NullspaceTraceSpec {
                text: "[1] [2] [3] [4] [5] [6] [7]".into(),
                weight: 1.0,
            }],
            max_iter: 60,
            verify_kl_traces: vec![SeqKlBatchItem {
                id: "neg0".into(),
                prompt: "[1] [2] [3] [4] [5]".into(),
                start_pos: None,
                end_pos: None,
            }],
            verify_rollout: Some(DiffRolloutOptions {
                prompts: vec![GreedyPromptSpec {
                    id: "r0".into(),
                    prompt: "[1] [2] [3] [4]".into(),
                }],
                max_new_tokens: 6,
                include_text: false,
                ..DiffRolloutOptions::default()
            }),
            ..FitSwigluNeuronsOptions::default()
        })
        .unwrap();
    assert!(rep.applied);
    assert_eq!(rep.neurons_fitted, 2);
    assert_eq!(rep.shared_neg_trace_tokens, 7);
    assert!(rep.max_ballast_drift < 1e-9);
    assert!(rep.neurons[0].token_outcomes[0].actual_mean_delta < -0.05);
    assert!(rep.neurons[1].token_outcomes[0].actual_mean_delta > 0.05);
    assert!(rep.round_weights_bf16);
    assert_eq!(rep.auto_slots_selected, 1);
    assert_eq!(rep.neurons[1].slot, 6);
    assert!(rep.neurons[1].auto_selected && !rep.neurons[0].top_neg_leaks.is_empty());
    assert!(rep.verify_kl.as_ref().is_some_and(|k| k.items_scored == 1));
    assert!(rep
        .verify_rollout
        .as_ref()
        .is_some_and(|r| r.prompts_evaluated == 1));
}
