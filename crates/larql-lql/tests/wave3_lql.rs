//! Integration tests for Wave-3 LARQL upgrades:
//! 1. Unified prefix `layer_L` `--ref-cache` sharing across `L_last`-edited checkpoints + Jacobian `scan_ffn_slots`.
//! 2. Parallel `diff_rollout` (`workers > 1`), multi-anchor shared incremental prefill, and `ref_self_chaos` excess flips.
//! 3. `diff_opener_tree` 2–3 token opener probability-tree probe with bad-pattern flagging & Ref caching.

use std::path::{Path, PathBuf};

use larql_lql::ast::OverlayKind;
use larql_lql::operations::{
    DiffOpenerTreeOptions, DiffRolloutOptions, GreedyPromptSpec, NullspaceTraceSpec,
    RolloutStartSpec, ScanFfnSlotsOptions,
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

struct Wave3Fixture {
    _dir: tempfile::TempDir,
    container: PathBuf,
    ref_ckpt: PathBuf,
    l3_cand_ckpt: PathBuf,
    strong_cand_ckpt: PathBuf,
}

fn build_fixture() -> Wave3Fixture {
    let dir = tempfile::tempdir().unwrap();
    let base_ckpt = dir.path().join("base");
    let ref_ckpt = dir.path().join("ref");
    let l3_cand_ckpt = dir.path().join("l3_cand");
    let strong_cand_ckpt = dir.path().join("strong_cand");
    for d in [&base_ckpt, &ref_ckpt, &l3_cand_ckpt, &strong_cand_ckpt] {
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
    for d in [&base_ckpt, &ref_ckpt, &l3_cand_ckpt, &strong_cand_ckpt] {
        std::fs::write(d.join("config.json"), config.to_string()).unwrap();
    }

    let mut base_sh = ShardBuilder::new();
    let mut ref_sh = ShardBuilder::new();
    let mut l3_sh = ShardBuilder::new();
    let mut strong_sh = ShardBuilder::new();

    let emb = lcg_values(VOCAB * HIDDEN, 1);
    let emb_norm = norm_values(HIDDEN, 2);
    for sh in [&mut base_sh, &mut ref_sh, &mut l3_sh, &mut strong_sh] {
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
        for sh in [&mut base_sh, &mut ref_sh, &mut l3_sh, &mut strong_sh] {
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
            for sh in [&mut base_sh, &mut ref_sh, &mut l3_sh, &mut strong_sh] {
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
            let mut op_strong = op.clone();
            if layer == 1 {
                for (i, v) in op_ref.iter_mut().enumerate() {
                    *v += if i % 2 == 0 { 0.03 } else { -0.02 };
                }
                for (i, v) in op_strong.iter_mut().enumerate() {
                    *v += if i % 2 == 0 { 0.50 } else { -0.40 };
                }
            }
            for (sh, o_mat) in [
                (&mut base_sh, &op),
                (&mut ref_sh, &op_ref),
                (&mut l3_sh, &op_ref),
                (&mut strong_sh, &op_strong),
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
        let mut w2_l3 = w2.clone();
        if layer == 3 {
            for j in 0..HIDDEN {
                w1[5 * HIDDEN + j] *= 0.01;
                w3[5 * HIDDEN + j] *= 0.01;
                w2[j * INTERMEDIATE + 5] *= 0.01;
                w2_l3[j * INTERMEDIATE + 5] = if j > 0 && j < HIDDEN - 1 { 0.08 } else { 0.0 };
            }
        }
        for (sh, w2_cur) in [
            (&mut base_sh, &w2),
            (&mut ref_sh, &w2),
            (&mut l3_sh, &w2_l3),
            (&mut strong_sh, &w2),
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
    l3_sh.write(&l3_cand_ckpt);
    strong_sh.write(&strong_cand_ckpt);

    let tok_json = serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "WordLevel",
            "vocab": (0..VOCAB).map(|i| (format!("[{i}]"), serde_json::json!(i))).collect::<serde_json::Map<String, serde_json::Value>>(),
            "unk_token": "[0]"
        },
        "pre_tokenizer": {"type": "Whitespace"}
    });
    for d in [&base_ckpt, &ref_ckpt, &l3_cand_ckpt, &strong_cand_ckpt] {
        std::fs::write(d.join("tokenizer.json"), tok_json.to_string()).unwrap();
    }

    let container = dir.path().join("model.vindex3");
    encode_checkpoint(&base_ckpt, &container).unwrap();
    Wave3Fixture {
        _dir: dir,
        container,
        ref_ckpt,
        l3_cand_ckpt,
        strong_cand_ckpt,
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
fn prefix_layer_cache_shared_across_l3_edits_across_sessions() {
    let fx = build_fixture();
    let cache_dir = fx._dir.path().join("ref_cache");
    let trace = vec![NullspaceTraceSpec {
        text: "[1] [2] [3] [4] [5] [6] [7] [8]".into(),
        weight: 1.0,
    }];

    // Session 1: scan `ref_ckpt` at L3 — populates `layer_3` under `prefix_state_fingerprint(L0..L2)`.
    {
        let mut s1 = open_session(&fx.container, Some(cache_dir.clone()));
        s1.apply_external_overlay(&OverlayKind::Safetensors {
            path: fx.ref_ckpt.to_str().unwrap().to_string(),
        })
        .unwrap();
        let r1 = s1
            .scan_ffn_slots(&ScanFfnSlotsOptions {
                layer: Some(3),
                traces: trace.clone(),
                top_k: 4,
                eval_ablation_top_n: 4,
                include_slots: vec![5],
                exclude_slots: vec![],
                protect_modified_slots: true,
                zero_ballast: true,
                max_ablation_tokens: 16,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(r1.resumed_traces, 0);
        assert_eq!(r1.ablation_mode, "exact_last_layer_jacobian");
    }

    // Session 2: brand-new process with `l3_cand_ckpt` (differs ONLY at L3!) — MUST resume from disk L3!
    {
        let mut s2 = open_session(&fx.container, Some(cache_dir));
        s2.apply_external_overlay(&OverlayKind::Safetensors {
            path: fx.l3_cand_ckpt.to_str().unwrap().to_string(),
        })
        .unwrap();
        let r2 = s2
            .scan_ffn_slots(&ScanFfnSlotsOptions {
                layer: Some(3),
                traces: trace,
                top_k: 4,
                eval_ablation_top_n: 4,
                include_slots: vec![5],
                exclude_slots: vec![],
                protect_modified_slots: true,
                zero_ballast: true,
                max_ablation_tokens: 16,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(r2.resumed_traces, 1);
        assert_eq!(r2.protected_modified_slots, vec![5]);
        assert!(r2.top_slots.iter().all(|e| e.slot != 5));
    }
}

#[test]
fn diff_rollout_parallel_multi_anchor_and_ref_self_chaos_match_serial() {
    let fx = build_fixture();
    let cache_dir = fx._dir.path().join("ro_cache");
    let mut s = open_session(&fx.container, Some(cache_dir));
    s.set_ref_overlay(fx.ref_ckpt.to_str().unwrap()).unwrap();
    s.apply_external_overlay(&OverlayKind::Safetensors {
        path: fx.strong_cand_ckpt.to_str().unwrap().to_string(),
    })
    .unwrap();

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
            start_at: Some(3),
            start_anchor: None,
            anchor_offset_tokens: 0,
        },
        RolloutStartSpec {
            start_at: Some(6),
            start_anchor: None,
            anchor_offset_tokens: 0,
        },
    ];

    let serial = s
        .diff_rollout(&DiffRolloutOptions {
            prompts: prompts.clone(),
            anchors: anchors.clone(),
            max_new_tokens: 5,
            workers: 1,
            ref_self_chaos: true,
            include_text: false,
            ..DiffRolloutOptions::default()
        })
        .unwrap();
    let parallel = s
        .diff_rollout(&DiffRolloutOptions {
            prompts,
            anchors,
            max_new_tokens: 5,
            workers: 2,
            ref_self_chaos: true,
            include_text: false,
            ..DiffRolloutOptions::default()
        })
        .unwrap();

    assert_eq!(serial.prompts_evaluated, 4);
    assert_eq!(serial.anchors_per_prompt, 2);
    assert!(serial.ref_self_chaos);
    assert!(serial.ref_self_flipped_count.is_some());
    assert!(serial.excess_flip_rate.is_some());
    assert!(serial.net_new_flips.is_some());
    assert_eq!(parallel.workers_used, 2);
    assert_eq!(parallel.ref_cached_count, 4);
    assert_eq!(parallel.flipped_count, serial.flipped_count);
    assert_eq!(parallel.excess_flip_count, serial.excess_flip_count);
    for (p, r) in parallel.items.iter().zip(&serial.items) {
        assert_eq!(p.id, r.id);
        assert_eq!(p.prompt_tokens, r.prompt_tokens);
        assert_eq!(p.first_flip_pos, r.first_flip_pos);
        assert_eq!(p.ref_self_flipped, r.ref_self_flipped);
    }
}

#[test]
fn diff_opener_tree_detects_shifts_bad_patterns_and_caches_ref() {
    let fx = build_fixture();
    let cache_dir = fx._dir.path().join("tree_cache");
    let mut s = open_session(&fx.container, Some(cache_dir));
    s.set_ref_overlay(fx.ref_ckpt.to_str().unwrap()).unwrap();
    s.apply_external_overlay(&OverlayKind::Safetensors {
        path: fx.strong_cand_ckpt.to_str().unwrap().to_string(),
    })
    .unwrap();

    let opts = DiffOpenerTreeOptions {
        prompts: vec![
            GreedyPromptSpec {
                id: "m0".into(),
                prompt: "[1] [2] [3] [4]".into(),
            },
            GreedyPromptSpec {
                id: "m1".into(),
                prompt: "[5] [6] [7] [8]".into(),
            },
        ],
        depth: 2,
        branch: 3,
        workers: 2,
        flag_prob: 0.01,
        flag_delta: 0.005,
        bad_patterns: vec!["[".into()],
        sim_bf16: None,
    };
    let r1 = s.diff_opener_tree(&opts).unwrap();
    assert_eq!(r1.prompts_evaluated, 2);
    assert_eq!(r1.depth, 2);
    assert_eq!(r1.branch, 3);
    assert_eq!(r1.workers_used, 2);
    assert_eq!(r1.ref_cached_count, 0);
    assert!(r1.mean_tv_dist > 0.0);
    assert!(r1.mean_cand_bad_mass > 0.0);
    assert!(!r1.items[0].top_paths.is_empty());

    // Second call must hit `--ref-cache` for 100% of Reference opener trees!
    let r2 = s.diff_opener_tree(&opts).unwrap();
    assert_eq!(r2.ref_cached_count, 2);
    assert!((r2.mean_tv_dist - r1.mean_tv_dist).abs() < 1e-6);
}
