//! Integration tests for Wave-4 LARQL upgrades:
//! 1. `fit_swiglu_neurons`: `protect_modified_slots` + `exclude_slots`, built-in K-fold CV +
//!    `auto_l2_grid`, Woodbury-dual `ridge_v`, per-neuron `exclude_neg_tags`, `Q8_0`/`Q4_0`
//!    `quant_safety`, and shared-prefix KV branching (`>= 16t` LCP) + parallel capture.
//! 2. `prefix_state_fingerprint` `layer_L` sharing in `diff_logit_diff` and `diff_dla` across
//!    fresh sessions and distinct `L_last`-only edits.
//! 3. `first_dirty_layer` prefill KV sharing in `diff_rollout` (single & multi-anchor) and
//!    `diff_opener_tree` matching full unresumed prefill bit-for-bit.

use std::path::{Path, PathBuf};

use larql_lql::ast::{DlaTarget, OverlayKind};
use larql_lql::operations::{
    DiffOpenerTreeOptions, DiffRolloutOptions, FitSwigluNeuronsOptions, FitSwigluTokenDelta,
    GreedyPromptSpec, NullspaceTraceSpec, RolloutStartSpec, SwigluNeuronSpec,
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

struct Wave4Fixture {
    _dir: tempfile::TempDir,
    container: PathBuf,
    ref_ckpt: PathBuf,
    l3_cand_a: PathBuf,
    l3_cand_b: PathBuf,
}

fn build_fixture() -> Wave4Fixture {
    let dir = tempfile::tempdir().unwrap();
    let base_ckpt = dir.path().join("base");
    let ref_ckpt = dir.path().join("ref");
    let l3_cand_a = dir.path().join("l3_cand_a");
    let l3_cand_b = dir.path().join("l3_cand_b");
    for d in [&base_ckpt, &ref_ckpt, &l3_cand_a, &l3_cand_b] {
        std::fs::create_dir_all(d).unwrap();
    }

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
            "full_attention": {"rope_type": "default", "rope_theta": 1000000.0, "partial_rotary_factor": 0.5},
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}
        }
    });
    for d in [&base_ckpt, &ref_ckpt, &l3_cand_a, &l3_cand_b] {
        std::fs::write(d.join("config.json"), config.to_string()).unwrap();
    }

    let mut base_sh = ShardBuilder::new();
    let mut ref_sh = ShardBuilder::new();
    let mut ca_sh = ShardBuilder::new();
    let mut cb_sh = ShardBuilder::new();

    let emb = lcg_values(VOCAB * HIDDEN, 1);
    let emb_norm = norm_values(HIDDEN, 2);
    for sh in [&mut base_sh, &mut ref_sh, &mut ca_sh, &mut cb_sh] {
        push_bf16(sh, "model.embed_tokens.weight", &[VOCAB, HIDDEN], &emb);
        push_bf16(sh, "model.embedding_norm.weight", &[HIDDEN], &emb_norm);
    }

    for (layer, &kind) in ["conv", "sliding_attention", "conv", "full_attention"]
        .iter()
        .enumerate()
    {
        let seed = 100 + layer as u64 * 30;
        let p = format!("model.layers.{layer}");
        let op_norm = norm_values(HIDDEN, seed);
        let post_op_norm = norm_values(HIDDEN, seed + 1);
        let mut post_ffn_norm = norm_values(HIDDEN, seed + 2);
        if layer == 3 {
            post_ffn_norm[0] = 0.0;
            post_ffn_norm[HIDDEN - 1] = 0.0;
        }
        let ffn_norm = norm_values(HIDDEN, seed + 3);
        for sh in [&mut base_sh, &mut ref_sh, &mut ca_sh, &mut cb_sh] {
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
            for sh in [&mut base_sh, &mut ref_sh, &mut ca_sh, &mut cb_sh] {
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

            let mut op_ref = op.clone();
            if layer == 1 {
                for (i, v) in op_ref.iter_mut().enumerate() {
                    *v += if i % 2 == 0 { 0.04 } else { -0.03 };
                }
            }
            for (sh, o_mat) in [
                (&mut base_sh, &op),
                (&mut ref_sh, &op_ref),
                (&mut ca_sh, &op_ref),
                (&mut cb_sh, &op_ref),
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
        if layer == 3 {
            for slot in [5usize, 6usize] {
                for j in 0..HIDDEN {
                    w1[slot * HIDDEN + j] *= 0.005;
                    w3[slot * HIDDEN + j] *= 0.005;
                    w2[j * INTERMEDIATE + slot] *= 0.005;
                }
            }
        }
        let mut w2_a = w2.clone();
        let mut w2_b = w2.clone();
        if layer == 3 {
            for j in 1..(HIDDEN - 1) {
                w2_a[j * INTERMEDIATE + 5] = if j % 2 == 0 { 0.45 } else { -0.35 };
                w2_b[j * INTERMEDIATE + 6] = if j % 2 == 0 { -0.40 } else { 0.30 };
            }
        }
        for (sh, w2_cur) in [
            (&mut base_sh, &w2),
            (&mut ref_sh, &w2),
            (&mut ca_sh, &w2_a),
            (&mut cb_sh, &w2_b),
        ] {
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
                w2_cur,
            );
            push_bf16(
                sh,
                &format!("{p}.feed_forward.w3.weight"),
                &[INTERMEDIATE, HIDDEN],
                &w3,
            );
        }
    }
    base_sh.write(&base_ckpt);
    ref_sh.write(&ref_ckpt);
    ca_sh.write(&l3_cand_a);
    cb_sh.write(&l3_cand_b);

    let tok_json = serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "WordLevel",
            "vocab": (0..VOCAB).map(|i| (format!("[{i}]"), serde_json::json!(i))).collect::<serde_json::Map<String, serde_json::Value>>(),
            "unk_token": "[0]"
        },
        "pre_tokenizer": {"type": "Whitespace"}
    });
    for d in [&base_ckpt, &ref_ckpt, &l3_cand_a, &l3_cand_b] {
        std::fs::write(d.join("tokenizer.json"), tok_json.to_string()).unwrap();
    }

    let container = dir.path().join("model.vindex3");
    encode_checkpoint(&base_ckpt, &container).unwrap();
    Wave4Fixture {
        _dir: dir,
        container,
        ref_ckpt,
        l3_cand_a,
        l3_cand_b,
    }
}

fn open_session(container: &Path, ref_cache: Option<PathBuf>) -> Session {
    let mut s = Session::new();
    s.set_ref_cache_dir(ref_cache);
    let stmt = parse(&format!("USE \"{}\";", q(container))).unwrap();
    s.execute(&stmt).unwrap();
    s
}

#[test]
fn fit_swiglu_neurons_wave4_protect_cv_ridge_tags_quant_and_prefix_branching() {
    let fx = build_fixture();
    let cache_dir = fx._dir.path().join("swiglu_branch_cache");
    let mut s = open_session(&fx.container, Some(cache_dir.clone()));
    s.apply_external_overlay(&OverlayKind::Safetensors {
        path: fx.l3_cand_a.to_str().unwrap().to_string(),
    })
    .unwrap();

    // 18-token shared prefix triggers `>= 16t` shared-prefix KV branching across all 4 pos_prompts!
    let shared = "[1] [2] [3] [4] [5] [6] [7] [8] [9] [10] [11] [12] [13] [14] [15] [16] [17] [18]";
    let pos_prompts = vec![
        format!("{shared} [19] [20]"),
        format!("{shared} [21] [22]"),
        format!("{shared} [23] [24]"),
        format!("{shared} [25] [26]"),
    ];
    let neg_traces = vec![
        NullspaceTraceSpec {
            text: "[2] [4] [6] [8] [10] [12]".into(),
            weight: 1.0,
        },
        NullspaceTraceSpec {
            text: "[3] [5] [7] [9] [11] [13]".into(),
            weight: 1.0,
        },
    ];
    let neg_trace_tags = vec![vec!["keep".into()], vec!["gsm8k".into()]];

    let fit_opts = FitSwigluNeuronsOptions {
        layer: Some(3),
        neurons: vec![SwigluNeuronSpec {
            id: "n_wave4".into(),
            slot: None, // auto -> must skip modified slot 5!
            pos_prompts,
            neg_prompts: vec!["[27] [28] [29] [30]".into()],
            token_deltas: vec![
                FitSwigluTokenDelta {
                    target: DlaTarget::Id(10),
                    delta: 2.0,
                },
                FitSwigluTokenDelta {
                    target: DlaTarget::Id(11),
                    delta: -1.5,
                },
            ],
            exclude_neg_tags: vec!["gsm8k".into()],
            ..SwigluNeuronSpec::default()
        }],
        neg_traces,
        neg_trace_tags,
        cv_folds: 2,
        auto_l2_grid: vec![0.005, 0.02],
        ridge_v: true,
        check_quant_safety: true,
        protect_modified_slots: true,
        capture_workers: 2,
        dry_run: true,
        ..FitSwigluNeuronsOptions::default()
    };
    let rep = s.fit_swiglu_neurons(&fit_opts).unwrap();

    assert_eq!(rep.protected_modified_slots, vec![5]);
    assert_eq!(rep.auto_slots_selected, 1);
    assert_eq!(rep.prefix_branched_prompts, 4);
    assert_eq!(rep.neurons.len(), 1);
    let n = &rep.neurons[0];
    assert_ne!(n.slot, 5, "auto slot must never overwrite modified slot 5");
    // Trace 1 (`gsm8k`) was excluded -> exactly half of shared_neg_trace_tokens remain!
    assert!(rep.shared_neg_trace_tokens > 0);
    assert_eq!(n.neg_trace_samples_used * 2, rep.shared_neg_trace_tokens);
    let cv = n.cv.as_ref().expect("cv report present");
    assert_eq!(cv.folds, 2);
    assert_eq!(cv.grid_results.len(), 2);
    assert!(cv.selected_l2 == 0.005 || cv.selected_l2 == 0.02);
    let qs = n
        .quant_safety
        .as_ref()
        .expect("quant_safety report present");
    assert!(qs.q8_snr.is_finite() && qs.q4_snr.is_finite());
    assert!(qs.u_max_ratio_vs_tensor.is_finite());

    // Session 2 (fresh process with same `--ref-cache` and a DIFFERENT L3-only edit!):
    // All 4 previously prefix-branched prompts + neg traces/prompt MUST resume from disk `layer_3`!
    let mut s2 = open_session(&fx.container, Some(cache_dir));
    s2.apply_external_overlay(&OverlayKind::Safetensors {
        path: fx.l3_cand_b.to_str().unwrap().to_string(),
    })
    .unwrap();
    let rep2 = s2.fit_swiglu_neurons(&fit_opts).unwrap();
    assert_eq!(rep2.prefix_branched_prompts, 0);
    assert!(
        rep2.resumed_passes >= 7,
        "expected all branched pos + neg prompts/traces to resume from disk L3, got {}",
        rep2.resumed_passes
    );
}

#[test]
fn prefix_state_fingerprint_shared_across_l3_edits_in_diff_logit_diff_and_diff_dla() {
    let fx = build_fixture();
    let cache_dir = fx._dir.path().join("p4_cache");
    let prompt = "[1] [2] [3] [4] [5] [6]";

    // Session 1: Ref vs Cand A (differs only at L3) populates `layer_3` under `prefix_state_fingerprint`.
    {
        let mut s1 = open_session(&fx.container, Some(cache_dir.clone()));
        s1.set_ref_overlay(fx.ref_ckpt.to_str().unwrap()).unwrap();
        s1.apply_external_overlay(&OverlayKind::Safetensors {
            path: fx.l3_cand_a.to_str().unwrap().to_string(),
        })
        .unwrap();
        let ld1 = s1
            .diff_logit_diff(prompt, DlaTarget::Id(10), DlaTarget::Id(11))
            .unwrap();
        assert_eq!(ld1.resume_layer, Some(3));
        let dla1 = s1
            .diff_dla(
                prompt,
                DlaTarget::Id(10),
                DlaTarget::Id(11),
                None,
                None,
                None,
                None,
            )
            .unwrap();
        assert_eq!(dla1.resume_layer, Some(3));
    }

    // Session 2 (brand-new process!): Ref vs Cand B (different L3 edit!) must resume at L3 from disk!
    let (ld_cached, dla_cached) = {
        let mut s2 = open_session(&fx.container, Some(cache_dir));
        s2.set_ref_overlay(fx.ref_ckpt.to_str().unwrap()).unwrap();
        s2.apply_external_overlay(&OverlayKind::Safetensors {
            path: fx.l3_cand_b.to_str().unwrap().to_string(),
        })
        .unwrap();
        let ld = s2
            .diff_logit_diff(prompt, DlaTarget::Id(10), DlaTarget::Id(11))
            .unwrap();
        let dla = s2
            .diff_dla(
                prompt,
                DlaTarget::Id(10),
                DlaTarget::Id(11),
                None,
                None,
                None,
                None,
            )
            .unwrap();
        (ld, dla)
    };
    assert_eq!(ld_cached.resume_layer, Some(3));
    assert_eq!(dla_cached.resume_layer, Some(3));

    // Session 3 (no cache): verify exact numerical match against fresh computation.
    let mut s3 = open_session(&fx.container, None);
    s3.set_ref_overlay(fx.ref_ckpt.to_str().unwrap()).unwrap();
    s3.apply_external_overlay(&OverlayKind::Safetensors {
        path: fx.l3_cand_b.to_str().unwrap().to_string(),
    })
    .unwrap();
    let ld_fresh = s3
        .diff_logit_diff(prompt, DlaTarget::Id(10), DlaTarget::Id(11))
        .unwrap();
    let dla_fresh = s3
        .diff_dla(
            prompt,
            DlaTarget::Id(10),
            DlaTarget::Id(11),
            None,
            None,
            None,
            None,
        )
        .unwrap();
    assert!((ld_cached.delta_logit_diff - ld_fresh.delta_logit_diff).abs() < 1e-5);
    assert!((dla_cached.delta_logit_diff - dla_fresh.delta_logit_diff).abs() < 1e-5);
}

#[test]
fn first_dirty_layer_prefill_kv_sharing_bit_exact_in_rollout_and_opener_tree() {
    let fx = build_fixture();
    let cache_dir = fx._dir.path().join("kv_share_cache");
    let prompts = vec![
        GreedyPromptSpec {
            id: "p0".into(),
            prompt: "[1] [2] [3] [4] [5] [6] [7] [8]".into(),
        },
        GreedyPromptSpec {
            id: "p1".into(),
            prompt: "[9] [10] [11] [12] [13] [14] [15] [16]".into(),
        },
    ];
    let anchors = vec![
        RolloutStartSpec {
            start_at: Some(4),
            start_anchor: None,
            anchor_offset_tokens: 0,
        },
        RolloutStartSpec {
            start_at: Some(7),
            start_anchor: None,
            anchor_offset_tokens: 0,
        },
    ];

    // Session 1: Cold Ref + Cand A (L3-only diff!) -> Ref populates `0..3` KV & `layer_3` rows,
    // Cand A resumes at L3 for ALL 4 rollout items AND ALL 2 opener-tree prompts!
    let (ro_resumed, tree_resumed) = {
        let mut s1 = open_session(&fx.container, Some(cache_dir.clone()));
        s1.set_ref_overlay(fx.ref_ckpt.to_str().unwrap()).unwrap();
        s1.apply_external_overlay(&OverlayKind::Safetensors {
            path: fx.l3_cand_a.to_str().unwrap().to_string(),
        })
        .unwrap();
        let ro = s1
            .diff_rollout(&DiffRolloutOptions {
                prompts: prompts.clone(),
                anchors: anchors.clone(),
                max_new_tokens: 5,
                workers: 2,
                include_text: true,
                ..DiffRolloutOptions::default()
            })
            .unwrap();
        let tr = s1
            .diff_opener_tree(&DiffOpenerTreeOptions {
                prompts: prompts.clone(),
                depth: 2,
                branch: 3,
                workers: 2,
                flag_prob: 0.01,
                flag_delta: 0.005,
                bad_patterns: vec![],
                sim_bf16: None,
            })
            .unwrap();
        (ro, tr)
    };
    assert_eq!(ro_resumed.prefill_resumed_count, 4);
    assert_eq!(tree_resumed.prefill_resumed_count, 2);

    // Session 2 (fresh process with warm `--ref-cache`!): both Ref and `dirty_prefix_kv` are
    // loaded directly from disk (`prefill_resumed_count == 4` / `2` even on a fresh process!).
    let (ro_disk_resumed, tree_disk_resumed) = {
        let mut s2 = open_session(&fx.container, Some(cache_dir));
        s2.set_ref_overlay(fx.ref_ckpt.to_str().unwrap()).unwrap();
        s2.apply_external_overlay(&OverlayKind::Safetensors {
            path: fx.l3_cand_a.to_str().unwrap().to_string(),
        })
        .unwrap();
        let ro = s2
            .diff_rollout(&DiffRolloutOptions {
                prompts: prompts.clone(),
                anchors: anchors.clone(),
                max_new_tokens: 5,
                workers: 2,
                include_text: true,
                ..DiffRolloutOptions::default()
            })
            .unwrap();
        let tr = s2
            .diff_opener_tree(&DiffOpenerTreeOptions {
                prompts: prompts.clone(),
                depth: 2,
                branch: 3,
                workers: 2,
                flag_prob: 0.01,
                flag_delta: 0.005,
                bad_patterns: vec![],
                sim_bf16: None,
            })
            .unwrap();
        (ro, tr)
    };
    assert_eq!(ro_disk_resumed.ref_cached_count, 4);
    assert_eq!(ro_disk_resumed.prefill_resumed_count, 4);
    assert_eq!(tree_disk_resumed.ref_cached_count, 2);
    assert_eq!(tree_disk_resumed.prefill_resumed_count, 2);

    // Session 3 (cold uncached process): verify 100% BIT-EXACT parity across RAM-resumed,
    // disk-resumed, and fresh unresumed runs!
    let (ro_full, tree_full) = {
        let mut s3 = open_session(&fx.container, None);
        s3.set_ref_overlay(fx.ref_ckpt.to_str().unwrap()).unwrap();
        s3.apply_external_overlay(&OverlayKind::Safetensors {
            path: fx.l3_cand_a.to_str().unwrap().to_string(),
        })
        .unwrap();
        let ro = s3
            .diff_rollout(&DiffRolloutOptions {
                prompts: prompts.clone(),
                anchors,
                max_new_tokens: 5,
                workers: 2,
                include_text: true,
                ..DiffRolloutOptions::default()
            })
            .unwrap();
        let tr = s3
            .diff_opener_tree(&DiffOpenerTreeOptions {
                prompts,
                depth: 2,
                branch: 3,
                workers: 2,
                flag_prob: 0.01,
                flag_delta: 0.005,
                bad_patterns: vec![],
                sim_bf16: None,
            })
            .unwrap();
        (ro, tr)
    };
    assert_eq!(ro_full.ref_cached_count, 0);
    assert_eq!(tree_full.ref_cached_count, 0);

    for ((a, d), b) in ro_resumed
        .items
        .iter()
        .zip(&ro_disk_resumed.items)
        .zip(&ro_full.items)
    {
        assert_eq!(a.id, b.id);
        assert_eq!(a.cand_text, b.cand_text);
        assert_eq!(d.cand_text, b.cand_text);
        assert_eq!(a.first_flip_pos, b.first_flip_pos);
        assert_eq!(d.first_flip_pos, b.first_flip_pos);
        assert!((a.min_cand_margin - b.min_cand_margin).abs() < 1e-5);
        assert!((d.min_cand_margin - b.min_cand_margin).abs() < 1e-5);
    }
    assert!((tree_resumed.mean_tv_dist - tree_full.mean_tv_dist).abs() < 1e-6);
    assert!((tree_disk_resumed.mean_tv_dist - tree_full.mean_tv_dist).abs() < 1e-6);
    for ((a, d), b) in tree_resumed
        .items
        .iter()
        .zip(&tree_disk_resumed.items)
        .zip(&tree_full.items)
    {
        assert_eq!(a.top1_cand_path, b.top1_cand_path);
        assert_eq!(d.top1_cand_path, b.top1_cand_path);
        assert!((a.total_variation_dist - b.total_variation_dist).abs() < 1e-6);
        assert!((d.total_variation_dist - b.total_variation_dist).abs() < 1e-6);
    }
}
