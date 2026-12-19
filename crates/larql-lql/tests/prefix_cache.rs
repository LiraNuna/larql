//! Integration tests for session-scoped prefix KV & recurrent continuation-state caching.

use std::path::Path;

use larql_lql::operations::{CaptureLayers, CapturePositions, CaptureSite, CaptureSpec};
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

fn build_lfm3_container() -> (tempfile::TempDir, std::path::PathBuf) {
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
        "sliding_window": 3,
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
    std::fs::write(ckpt.join("config.json"), config.to_string()).unwrap();

    let mut shard = ShardBuilder::new();
    push_bf16(
        &mut shard,
        "model.embed_tokens.weight",
        &[VOCAB, HIDDEN],
        &lcg_values(VOCAB * HIDDEN, 1),
    );
    push_bf16(
        &mut shard,
        "model.embedding_norm.weight",
        &[HIDDEN],
        &norm_values(HIDDEN, 2),
    );

    let layer_kinds = ["conv", "sliding_attention", "conv", "full_attention"];
    for (layer, &kind) in layer_kinds.iter().enumerate() {
        let seed = 100 + layer as u64 * 30;
        let p = format!("model.layers.{layer}");
        push_bf16(
            &mut shard,
            &format!("{p}.operator_norm.weight"),
            &[HIDDEN],
            &norm_values(HIDDEN, seed),
        );
        push_bf16(
            &mut shard,
            &format!("{p}.post_operator_norm.weight"),
            &[HIDDEN],
            &norm_values(HIDDEN, seed + 1),
        );
        push_bf16(
            &mut shard,
            &format!("{p}.post_ffn_norm.weight"),
            &[HIDDEN],
            &norm_values(HIDDEN, seed + 2),
        );
        push_bf16(
            &mut shard,
            &format!("{p}.ffn_norm.weight"),
            &[HIDDEN],
            &norm_values(HIDDEN, seed + 3),
        );
        if kind == "conv" {
            push_bf16(
                &mut shard,
                &format!("{p}.conv.in_proj.weight"),
                &[3 * HIDDEN, HIDDEN],
                &lcg_values(3 * HIDDEN * HIDDEN, seed + 4),
            );
            push_bf16(
                &mut shard,
                &format!("{p}.conv.conv.weight"),
                &[HIDDEN, 1, CONV_L_CACHE],
                &lcg_values(HIDDEN * CONV_L_CACHE, seed + 5),
            );
            push_bf16(
                &mut shard,
                &format!("{p}.conv.out_proj.weight"),
                &[HIDDEN, HIDDEN],
                &lcg_values(HIDDEN * HIDDEN, seed + 6),
            );
        } else {
            push_bf16(
                &mut shard,
                &format!("{p}.self_attn.q_proj.weight"),
                &[Q_HEADS * HEAD_DIM, HIDDEN],
                &lcg_values(Q_HEADS * HEAD_DIM * HIDDEN, seed + 4),
            );
            push_bf16(
                &mut shard,
                &format!("{p}.self_attn.k_proj.weight"),
                &[KV_HEADS * HEAD_DIM, HIDDEN],
                &lcg_values(KV_HEADS * HEAD_DIM * HIDDEN, seed + 5),
            );
            push_bf16(
                &mut shard,
                &format!("{p}.self_attn.v_proj.weight"),
                &[KV_HEADS * HEAD_DIM, HIDDEN],
                &lcg_values(KV_HEADS * HEAD_DIM * HIDDEN, seed + 6),
            );
            push_bf16(
                &mut shard,
                &format!("{p}.self_attn.o_proj.weight"),
                &[HIDDEN, Q_HEADS * HEAD_DIM],
                &lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, seed + 7),
            );
            push_bf16(
                &mut shard,
                &format!("{p}.self_attn.q_norm.weight"),
                &[HEAD_DIM],
                &norm_values(HEAD_DIM, seed + 8),
            );
            push_bf16(
                &mut shard,
                &format!("{p}.self_attn.k_norm.weight"),
                &[HEAD_DIM],
                &norm_values(HEAD_DIM, seed + 9),
            );
            push_bf16(
                &mut shard,
                &format!("{p}.self_attn.gate_proj.weight"),
                &[Q_HEADS, HIDDEN],
                &lcg_values(Q_HEADS * HIDDEN, seed + 10),
            );
        }
        push_bf16(
            &mut shard,
            &format!("{p}.feed_forward.w1.weight"),
            &[INTERMEDIATE, HIDDEN],
            &lcg_values(INTERMEDIATE * HIDDEN, seed + 11),
        );
        push_bf16(
            &mut shard,
            &format!("{p}.feed_forward.w2.weight"),
            &[HIDDEN, INTERMEDIATE],
            &lcg_values(HIDDEN * INTERMEDIATE, seed + 12),
        );
        push_bf16(
            &mut shard,
            &format!("{p}.feed_forward.w3.weight"),
            &[INTERMEDIATE, HIDDEN],
            &lcg_values(INTERMEDIATE * HIDDEN, seed + 13),
        );
    }
    shard.write(&ckpt);

    let container = dir.path().join("lfm3.vindex3");
    encode_checkpoint(&ckpt, &container).expect("encode hybrid LFM3 container");

    let vocab: serde_json::Map<String, serde_json::Value> =
        (0..VOCAB).map(|i| (format!("[{i}]"), i.into())).collect();
    let tokenizer = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "WhitespaceSplit"}, "post_processor": null,
        "decoder": null,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[0]"}
    });
    std::fs::write(container.join("tokenizer.json"), tokenizer.to_string()).unwrap();
    (dir, container)
}

fn open(container: &Path) -> Session {
    let mut s = Session::new();
    s.execute(&parse(&format!("USE \"{}\";", q(container))).unwrap())
        .unwrap();
    s
}

#[test]
fn shared_prefix_and_extension_match_fresh_uncached_sessions_on_hybrid_lfm3() {
    let (_dir, container) = build_lfm3_container();

    // Shared 5-token prefix across three distinct suffixes + one direct extension.
    let prefix = "[1] [2] [3] [4] [5]";
    let p1 = "[1] [2] [3] [4] [5] [10] [11]";
    let p2 = "[1] [2] [3] [4] [5] [12] [13] [14]";
    let p3 = "[1] [2] [3] [4] [5] [15] [16]";
    let ext = "[1] [2] [3] [4] [5] [15] [16] [17] [18]";

    // One persistent session warming & reusing the prefix cache across every operation.
    let mut cached = open(&container);
    let _ = cached.predict(prefix, 5).unwrap();
    let c_p1 = cached.predict(p1, 5).unwrap();
    let c_p2 = cached.predict(p2, 5).unwrap();
    let c_p3 = cached.predict(p3, 5).unwrap();
    let c_ext = cached.predict(ext, 5).unwrap();

    // Independent fresh sessions (cold cache) must match bit-for-bit on every prompt!
    for (label, prompt, got) in [
        ("p1", p1, c_p1),
        ("p2", p2, c_p2),
        ("p3", p3, c_p3),
        ("ext", ext, c_ext),
    ] {
        let fresh = open(&container).predict(prompt, 5).unwrap();
        assert_eq!(got.top, fresh.top, "INFER mismatch for {label}");
    }

    // GENERATE right after INFER on `ext` (exact cache hit) AND on `p2` (prefix hit).
    for prompt in [ext, p2] {
        let got = cached.generate(prompt, 4).unwrap();
        let fresh = open(&container).generate(prompt, 4).unwrap();
        assert_eq!(
            got.token_ids, fresh.token_ids,
            "GENERATE mismatch on {prompt}"
        );
    }

    // DLA with TOP COLUMNS, TOP HEADS, and TOP CHANNELS over prefix-cached prompts matches fresh session.
    for prompt in [p1, p2, ext] {
        let got = cached
            .dla(prompt, 5u32, 12u32, None, Some(20), Some(8), Some(20))
            .unwrap();
        let fresh = open(&container)
            .dla(prompt, 5u32, 12u32, None, Some(20), Some(8), Some(20))
            .unwrap();
        assert_eq!(
            got.exact_logit_diff.to_bits(),
            fresh.exact_logit_diff.to_bits(),
            "DLA exact_logit_diff mismatch on {prompt}"
        );
        assert_eq!(
            got.total_dla.to_bits(),
            fresh.total_dla.to_bits(),
            "DLA total_dla mismatch on {prompt}"
        );
        assert_eq!(got.top_columns, fresh.top_columns);
        assert_eq!(got.top_heads, fresh.top_heads);
        assert_eq!(got.top_channels, fresh.top_channels);
    }

    // CAPTURE across residual, ffn.down_input, short_conv.gated_y, attn.head_out, attn.weights,
    // and logits at POSITIONS LAST (plus multi-position attn.weights POSITIONS (5..9)) on a
    // prefix-cached prompt matches a fresh session bit-for-bit.
    let cases = [
        (CaptureSite::Residual, Some(CaptureLayers::One(3))),
        (CaptureSite::FfnDownInput, Some(CaptureLayers::One(2))),
        (CaptureSite::ShortConvGatedY, Some(CaptureLayers::One(2))),
        (
            CaptureSite::AttnHeadOut,
            Some(CaptureLayers::Many(vec![1, 3])),
        ),
        (
            CaptureSite::AttnWeights,
            Some(CaptureLayers::Many(vec![1, 3])),
        ),
        (CaptureSite::Logits, None),
    ];
    for (site, layers) in cases {
        let spec = CaptureSpec {
            site,
            layers: layers.as_ref(),
            prompt: ext,
            continuation: None,
            positions: &CapturePositions::Last,
        };
        let got = cached.capture(&spec).unwrap();
        let fresh = open(&container).capture(&spec).unwrap();
        assert_eq!(got.shape, fresh.shape, "shape mismatch on {:?}", site);
        assert_eq!(
            got.values().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            fresh
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "values mismatch on {:?}",
            site
        );
    }

    // Multi-position attn.weights over the suffix of a prefix-cached prompt: [2, 4, 4, 9].
    let range_pos = CapturePositions::List(vec![5, 6, 7, 8]);
    let layers_13 = CaptureLayers::Many(vec![1, 3]);
    let mw_spec = CaptureSpec {
        site: CaptureSite::AttnWeights,
        layers: Some(&layers_13),
        prompt: ext,
        continuation: None,
        positions: &range_pos,
    };
    let mw_got = cached.capture(&mw_spec).unwrap();
    let mw_fresh = open(&container).capture(&mw_spec).unwrap();
    assert_eq!(mw_got.shape, vec![2, Q_HEADS, 4, 9]);
    assert_eq!(mw_got.shape, mw_fresh.shape);
    assert_eq!(
        mw_got
            .values()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        mw_fresh
            .values()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "prefix-cached multi-position attn.weights must match fresh session bit-for-bit"
    );

    // Staging a live weight edit immediately invalidates the prefix cache, and DISCARD restores it.
    let base_p2 = cached.predict(p2, 5).unwrap().top;
    cached
        .execute(
            &parse(
                "UPDATE WEIGHTS SET DELTA = 16.0 WHERE TENSOR = \"3.feed_forward.w2.weight\" AND ROW = 0 AND COL IN (0, 1, 2, 3);",
            )
            .unwrap(),
        )
        .unwrap();
    let patched_p2 = cached.predict(p2, 5).unwrap().top;
    assert_ne!(
        patched_p2, base_p2,
        "live weight patch must invalidate cached prefix KV/conv snapshots"
    );

    cached
        .execute(&parse("DISCARD WEIGHT EDITS;").unwrap())
        .unwrap();
    assert_eq!(
        cached.predict(p2, 5).unwrap().top,
        base_p2,
        "discarding weight edits must restore exact base predictions"
    );
}

#[test]
fn batch_prefix_trie_planning_snapshots_internal_lcp_and_stacks_with_layer_resume_bit_for_bit() {
    let (dir, container) = build_lfm3_container();
    let cache_dir = dir.path().join("base_cache");

    // Two distinct L2-only overlays so L0..L1 are identical to Base.
    let make_ov = |name: &str, seed: u64| {
        let out = dir.path().join(name);
        std::fs::create_dir_all(&out).unwrap();
        let mut sh = ShardBuilder::new();
        push_bf16(
            &mut sh,
            "model.layers.2.feed_forward.w2.weight",
            &[HIDDEN, INTERMEDIATE],
            &lcg_values(HIDDEN * INTERMEDIATE, seed),
        );
        sh.write(&out);
        out
    };
    let ov_a = make_ov("ov_a", 9101);
    let ov_b = make_ov("ov_b", 9102);

    // Interleaved batch with 2 nested internal LCP nodes:
    //   A (6t):  [1] [2] [3] [4] [5] [6]
    //   AB (9t): [1] [2] [3] [4] [5] [6] [10] [11] [12]
    let prompts = [
        "[1] [2] [3] [4] [5] [6] [10] [11] [12] [20] [21]",
        "[7] [8] [9] [10] [11] [12]",
        "[1] [2] [3] [4] [5] [6] [15] [16] [17]",
        "[1] [2] [3] [4] [5] [6] [10] [11] [12] [22] [23] [24]",
    ];

    // 1. Cold --base-cache pass with upfront trie planning on ov_a:
    //    must match cold uncached sessions bit-for-bit AND persist all 4 L2 layer checkpoints!
    let mut s1 = open(&container);
    s1.set_base_cache_dir(Some(cache_dir.clone()));
    s1.execute(&parse(&format!("OVERLAY SAFETENSORS \"{}\";", q(&ov_a))).unwrap())
        .unwrap();
    let plan = s1.plan_batch_prefix_trie(&prompts).unwrap();
    assert_eq!(plan.shared_prefixes.len(), 2);
    assert!(plan.estimated_tokens_saved >= 15);
    s1.set_planned_prefixes(
        plan.shared_prefixes
            .iter()
            .map(|(p, _)| p.clone())
            .collect(),
    );

    for &idx in &plan.execution_order {
        let got = s1.logit_diff(prompts[idx], 5u32, 12u32).unwrap();
        let mut cold = open(&container);
        cold.execute(&parse(&format!("OVERLAY SAFETENSORS \"{}\";", q(&ov_a))).unwrap())
            .unwrap();
        let exp = cold.logit_diff(prompts[idx], 5u32, 12u32).unwrap();
        assert_eq!(
            got.logit_diff.to_bits(),
            exp.logit_diff.to_bits(),
            "trie cold pass mismatch on prompt {idx}"
        );
    }
    s1.clear_planned_prefixes();

    // Every prompt in the trie batch must have persisted a complete Base L2 checkpoint on disk.
    let l2_files: Vec<String> = std::fs::read_dir(&cache_dir)
        .unwrap()
        .filter_map(|e| e.ok().and_then(|e| e.file_name().into_string().ok()))
        .filter(|n| n.starts_with("layer_") && n.ends_with("_L2.bin"))
        .collect();
    assert_eq!(
        l2_files.len(),
        prompts.len(),
        "expected complete L2 layer checkpoints persisted for all 4 trie-planned prompts"
    );

    // 2. Fresh session with DIFFERENT L2 overlay + warm --base-cache + trie planning:
    //    resumes from L2 AND stacks resumed-layer prefix-trie snapshots across L2..L3!
    let mut s2 = open(&container);
    s2.set_base_cache_dir(Some(cache_dir));
    s2.execute(&parse(&format!("OVERLAY SAFETENSORS \"{}\";", q(&ov_b))).unwrap())
        .unwrap();
    s2.set_planned_prefixes(
        plan.shared_prefixes
            .iter()
            .map(|(p, _)| p.clone())
            .collect(),
    );
    for &idx in &plan.execution_order {
        let got = s2.logit_diff(prompts[idx], 5u32, 12u32).unwrap();
        assert_eq!(
            got.resume_layer,
            Some(2),
            "expected warm L2 resume on prompt {idx}"
        );
        let mut cold = open(&container);
        cold.execute(&parse(&format!("OVERLAY SAFETENSORS \"{}\";", q(&ov_b))).unwrap())
            .unwrap();
        let exp = cold.logit_diff(prompts[idx], 5u32, 12u32).unwrap();
        assert_eq!(
            got.logit_diff.to_bits(),
            exp.logit_diff.to_bits(),
            "resumed+trie pass mismatch on prompt {idx}"
        );
    }
    s2.clear_planned_prefixes();
}

#[test]
fn per_key_prefix_cache_and_parallel_read_only_subtrees_match_serial_bit_for_bit() {
    use larql_lql::ast::{ConditionalDlaSpec, ThresholdOp};
    use larql_lql::operations::{AttnKeySpan, AttnSpanProbeSpec};

    let (dir, container) = build_lfm3_container();
    let base_cache = dir.path().join("base_cache");
    let ref_cache = dir.path().join("ref_cache");

    let make_ov = |name: &str, seed: u64| {
        let out = dir.path().join(name);
        std::fs::create_dir_all(&out).unwrap();
        let mut sh = ShardBuilder::new();
        push_bf16(
            &mut sh,
            "model.layers.2.feed_forward.w2.weight",
            &[HIDDEN, INTERMEDIATE],
            &lcg_values(HIDDEN * INTERMEDIATE, seed),
        );
        push_bf16(
            &mut sh,
            "model.layers.3.self_attn.o_proj.weight",
            &[HIDDEN, Q_HEADS * HEAD_DIM],
            &lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, seed + 1),
        );
        sh.write(&out);
        out
    };
    let ov_ref = make_ov("ov_ref", 9201);
    let ov_cand = make_ov("ov_cand", 9202);

    // 3 independent top-level subtrees (2 shared-prefix pairs + 2 unrelated singletons).
    let prompts = [
        "[1] [2] [3] [4] [5] [6] [7] [8] [10] [11]",
        "[12] [13] [14] [15] [16] [17] [18] [19] [20]",
        "[1] [2] [3] [4] [5] [6] [7] [8] [21] [22] [23]",
        "[24] [25] [26] [27] [28] [29] [30] [31]",
        "[12] [13] [14] [15] [16] [17] [18] [19] [25] [26]",
        "[9] [8] [7] [6] [5] [4]",
    ];

    for sim_bf16 in [false, true] {
        // Compute serial reference reports on an isolated session with no parallel workers.
        let mut serial = open(&container);
        serial.set_sim_bf16(sim_bf16);
        serial.set_ref_overlay(ov_ref.to_str().unwrap()).unwrap();
        serial
            .execute(&parse(&format!("OVERLAY SAFETENSORS \"{}\";", q(&ov_cand))).unwrap())
            .unwrap();

        let cond_trigger = ConditionalDlaSpec {
            op: ThresholdOp::Gt,
            threshold: -1000.0,
            band_tol: None,
            layers: None,
            top_columns: Some(4),
            top_heads: Some(2),
            top_channels: None,
        };
        let attn_spec = AttnSpanProbeSpec {
            layer: 3,
            heads: Some(vec![0, 1]),
            top_k: Some(4),
            spans: vec![
                AttnKeySpan {
                    name: "head".into(),
                    start: 0,
                    end: 4,
                },
                AttnKeySpan {
                    name: "tail".into(),
                    start: 4,
                    end: 10,
                },
            ],
        };

        let expected: Vec<_> = prompts
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let cond = (i == 1).then_some(&cond_trigger);
                let attn = (i == 0).then_some(&attn_spec);
                serial
                    .diff_logit_diff_with_options(p, 5u32, 12u32, cond, attn)
                    .unwrap()
            })
            .collect();

        // Now run the exact same batch across parallel subtree workers via V3ReadOnlyView,
        // exercising per-key Ref/Cand prefix coexistence + shared disk caches.
        let mut par = open(&container);
        par.set_sim_bf16(sim_bf16);
        par.set_base_cache_dir(Some(base_cache.clone()));
        par.set_ref_cache_dir(Some(ref_cache.clone()));
        par.set_ref_overlay(ov_ref.to_str().unwrap()).unwrap();
        par.execute(&parse(&format!("OVERLAY SAFETENSORS \"{}\";", q(&ov_cand))).unwrap())
            .unwrap();

        let plan = par.plan_batch_prefix_trie(&prompts).unwrap();
        assert!(
            plan.subtrees.len() >= 3,
            "expected >= 3 independent subtrees, got {:?}",
            plan.subtrees
        );
        par.set_planned_prefixes(
            plan.shared_prefixes
                .iter()
                .map(|(p, _)| p.clone())
                .collect(),
        );

        let view = par.v3_read_only_view(true).unwrap();
        let results: std::sync::Mutex<Vec<(usize, larql_lql::operations::DiffLogitDiffReport)>> =
            std::sync::Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for subtree in &plan.subtrees {
                let res_ref = &results;
                let cond_ref = &cond_trigger;
                let attn_ref = &attn_spec;
                scope.spawn(move || {
                    for &idx in subtree {
                        let cond = (idx == 1).then_some(cond_ref);
                        let attn = (idx == 0).then_some(attn_ref);
                        let rep = view
                            .diff_logit_diff_with_options(prompts[idx], 5u32, 12u32, cond, attn)
                            .unwrap();
                        res_ref.lock().unwrap().push((idx, rep));
                    }
                });
            }
        });
        par.clear_planned_prefixes();

        let mut got = results.into_inner().unwrap();
        got.sort_by_key(|(idx, _)| *idx);
        assert_eq!(got.len(), prompts.len());
        for (idx, rep) in got {
            let exp = &expected[idx];
            assert_eq!(
                rep.candidate_logit_diff.to_bits(),
                exp.candidate_logit_diff.to_bits(),
                "parallel cand mismatch on prompt {idx} (sim_bf16={sim_bf16})"
            );
            assert_eq!(
                rep.base_logit_diff.to_bits(),
                exp.base_logit_diff.to_bits(),
                "parallel ref mismatch on prompt {idx} (sim_bf16={sim_bf16})"
            );
            assert_eq!(
                rep.delta_logit_diff.to_bits(),
                exp.delta_logit_diff.to_bits(),
                "parallel delta mismatch on prompt {idx} (sim_bf16={sim_bf16})"
            );
            if idx == 1 {
                let got_dla = rep.dla.as_ref().expect("expected triggered cond DLA");
                let exp_dla = exp.dla.as_ref().unwrap();
                assert_eq!(
                    got_dla.delta_logit_diff.to_bits(),
                    exp_dla.delta_logit_diff.to_bits(),
                    "parallel cond DLA mismatch (sim_bf16={sim_bf16})"
                );
            }
            if idx == 0 {
                let got_attn = rep.attn.as_ref().expect("expected fused attn");
                let exp_attn = exp.attn.as_ref().unwrap();
                assert_eq!(
                    got_attn.heads[0].tv_distance.to_bits(),
                    exp_attn.heads[0].tv_distance.to_bits(),
                    "parallel fused attn mismatch (sim_bf16={sim_bf16})"
                );
            }
        }
    }
}
