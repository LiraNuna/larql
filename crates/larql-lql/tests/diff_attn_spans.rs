//! Integration tests for named key-span attention mass tracking (`AttnKeySpan` / `AttnSpanMass`)
//! and `sim_bf16` support in `Session::diff_attn_with_spans`.

use std::path::Path;

use larql_lql::operations::AttnKeySpan;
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

fn build_fixture() -> (tempfile::TempDir, std::path::PathBuf, std::path::PathBuf) {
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
            &norm_values(HIDDEN, s + 2),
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
            &norm_values(HIDDEN, s + 4),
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
            push_bf16(
                &mut shard,
                &format!("{p}.self_attn.gate_proj.weight"),
                &[Q_HEADS, HIDDEN],
                &lcg_values(Q_HEADS * HIDDEN, s + 14),
            );
        }
        push_bf16(
            &mut shard,
            &format!("{p}.feed_forward.w1.weight"),
            &[INTERMEDIATE, HIDDEN],
            &lcg_values(INTERMEDIATE * HIDDEN, s + 11),
        );
        push_bf16(
            &mut shard,
            &format!("{p}.feed_forward.w3.weight"),
            &[INTERMEDIATE, HIDDEN],
            &lcg_values(INTERMEDIATE * HIDDEN, s + 12),
        );
        push_bf16(
            &mut shard,
            &format!("{p}.feed_forward.w2.weight"),
            &[HIDDEN, INTERMEDIATE],
            &lcg_values(HIDDEN * INTERMEDIATE, s + 13),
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
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": null,
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<bos>" }
    });
    std::fs::write(ckpt.join("tokenizer.json"), tokenizer.to_string()).unwrap();

    let vindex = dir.path().join("base.vindex3");
    encode_checkpoint(&ckpt, &vindex).unwrap();

    // Upstream-only edit on L2 w2 (L3 attention weights remain 0.000000 frozen!)
    let ov_l2 = dir.path().join("ov_l2");
    std::fs::create_dir_all(&ov_l2).unwrap();
    let mut ov_shard = ShardBuilder::new();
    push_bf16(
        &mut ov_shard,
        "model.layers.2.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &lcg_values(HIDDEN * INTERMEDIATE, 8888),
    );
    ov_shard.write(&ov_l2);
    (dir, vindex, ov_l2)
}

#[test]
fn diff_attn_with_spans_tracks_upstream_mass_shift_validates_bounds_and_honors_sim_bf16() {
    let (_dir, vindex, ov_l2) = build_fixture();
    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    sess.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l2))).unwrap())
        .unwrap();

    let prompt = "t1 t2 t3 t4 t5 t6 t7 t8"; // 8 tokens -> active_keys = 8
    let spans = vec![
        AttnKeySpan {
            name: "cwd".into(),
            start: 0,
            end: 3,
        },
        AttnKeySpan {
            name: "rest".into(),
            start: 3,
            end: 8,
        },
    ];

    let rep = sess
        .diff_attn_with_spans(prompt, 3, Some(&[2]), Some(-1), 4, &spans)
        .unwrap();
    assert_eq!(rep.resume_layer, Some(2));
    assert_eq!(rep.heads.len(), 1);
    let h = &rep.heads[0];
    assert_eq!(h.head, 2);
    assert_eq!(h.span_masses.len(), 2);

    let cwd = &h.span_masses[0];
    let rest = &h.span_masses[1];
    assert_eq!(cwd.name, "cwd");
    assert!((cwd.ref_mass + rest.ref_mass - 1.0).abs() < 1e-5);
    assert!((cwd.candidate_mass + rest.candidate_mass - 1.0).abs() < 1e-5);
    assert!(((cwd.candidate_mass - cwd.ref_mass) - cwd.delta_mass).abs() < 1e-6);
    // Upstream L2 edit shifts L3 attention distribution even though L3 weights are frozen!
    assert!(cwd.delta_mass.abs() > 1e-6 || h.l1_shift > 1e-6);

    // Out-of-bounds span fails closed
    let bad = sess.diff_attn_with_spans(
        prompt,
        3,
        Some(&[2]),
        Some(-1),
        4,
        &[AttnKeySpan {
            name: "oob".into(),
            start: 6,
            end: 9,
        }],
    );
    assert!(bad.is_err());

    // sim_bf16=true produces a slightly shifted attention mass vs f32 residual
    sess.set_sim_bf16(true);
    let rep_bf16 = sess
        .diff_attn_with_spans(prompt, 3, Some(&[2]), Some(-1), 4, &spans)
        .unwrap();
    assert_ne!(
        rep_bf16.heads[0].span_masses[0].candidate_mass.to_bits(),
        cwd.candidate_mass.to_bits()
    );
}

#[test]
fn fused_logit_diff_attn_spans_matches_standalone_diff_attn_bit_for_bit_with_trie_and_disk_cache() {
    use larql_lql::operations::AttnSpanProbeSpec;

    let (dir, vindex, ov_l2) = build_fixture();
    let cache_dir = dir.path().join("base_cache");

    // Reference standalone diff_attn on `p_long` (8 tokens sharing 6-token prefix with `p_sib`)
    let p_sib = "t1 t2 t3 t4 t5 t6 t9 t10";
    let p_long = "t1 t2 t3 t4 t5 t6 t7 t8";
    let spans = vec![
        AttnKeySpan {
            name: "cwd".into(),
            start: 0,
            end: 3,
        },
        AttnKeySpan {
            name: "rest".into(),
            start: 3,
            end: 8,
        },
    ];
    let spec = AttnSpanProbeSpec {
        layer: 3,
        heads: Some(vec![2]),
        top_k: Some(4),
        spans: spans.clone(),
    };

    let mut cold = Session::new();
    cold.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    cold.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l2))).unwrap())
        .unwrap();
    let expected = cold
        .diff_attn_with_spans(p_long, 3, Some(&[2]), Some(-1), 4, &spans)
        .unwrap();

    // Session 1: primes --base-cache (including L2 layer checkpoint + Ref attn row) via diff_logit_diff_with_options
    let mut s1 = Session::new();
    s1.set_base_cache_dir(Some(cache_dir.clone()));
    s1.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    s1.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l2))).unwrap())
        .unwrap();
    let d1 = s1
        .diff_logit_diff_with_options(p_long, "t7", "t8", None, Some(&spec))
        .unwrap();
    let a1 = d1
        .attn
        .as_ref()
        .expect("fused diff_logit_diff must emit attn");
    assert_eq!(a1.heads[0].span_masses, expected.heads[0].span_masses);
    assert_eq!(
        a1.heads[0].tv_distance.to_bits(),
        expected.heads[0].tv_distance.to_bits()
    );
    // Verify Ref attn row was persisted to --base-cache
    let attn_files: Vec<String> = std::fs::read_dir(&cache_dir)
        .unwrap()
        .filter_map(|e| e.ok().and_then(|e| e.file_name().into_string().ok()))
        .filter(|n| n.starts_with("attn_") && n.ends_with("_L3_q7.bin"))
        .collect();
    assert!(
        !attn_files.is_empty(),
        "expected Ref attn row persisted in --base-cache"
    );

    // Session 2 (fresh RAM, warm --base-cache + batch prefix trie) mounting a BRAND-NEW L2 overlay
    // (`ov_l2_b`): primes sibling `p_sib` first so `p_long` rides the resumed prefix-trie KV
    // snapshot (running only 2 suffix tokens!) and fuses L3 attn while hitting Base's disk `attn_`!
    let ov_l2_b = dir.path().join("ov_l2_b");
    std::fs::create_dir_all(&ov_l2_b).unwrap();
    let mut ov_b_shard = ShardBuilder::new();
    push_bf16(
        &mut ov_b_shard,
        "model.layers.2.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &lcg_values(HIDDEN * INTERMEDIATE, 9999),
    );
    ov_b_shard.write(&ov_l2_b);

    let mut cold_b = Session::new();
    cold_b
        .execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    cold_b
        .execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l2_b))).unwrap())
        .unwrap();
    let expected_b = cold_b
        .diff_attn_with_spans(p_long, 3, Some(&[2]), Some(-1), 4, &spans)
        .unwrap();

    let mut s2 = Session::new();
    s2.set_base_cache_dir(Some(cache_dir));
    s2.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    s2.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l2_b))).unwrap())
        .unwrap();
    let plan = s2.plan_batch_prefix_trie(&[p_sib, p_long]).unwrap();
    assert_eq!(plan.shared_prefixes.len(), 1);
    s2.set_planned_prefixes(plan.shared_prefixes.into_iter().map(|(p, _)| p).collect());

    let _ = s2.logit_diff(p_sib, "t7", "t8").unwrap();
    let d2 = s2
        .logit_diff_with_options(p_long, "t7", "t8", None, Some(&spec))
        .unwrap();
    assert_eq!(d2.resume_layer, Some(2));
    let a2 = d2
        .attn
        .as_ref()
        .expect("fused plain logit_diff must emit attn");
    assert_eq!(
        a2.heads[0].span_masses[0].ref_mass.to_bits(),
        expected_b.heads[0].span_masses[0].ref_mass.to_bits()
    );
    assert_eq!(
        a2.heads[0].span_masses[0].candidate_mass.to_bits(),
        expected_b.heads[0].span_masses[0].candidate_mass.to_bits()
    );
    assert_eq!(
        a2.heads[0].tv_distance.to_bits(),
        expected_b.heads[0].tv_distance.to_bits()
    );
}

#[test]
fn fused_attn_spans_with_deeper_resume_layer_shares_prefix_attn_cache_without_looping() {
    use larql_lql::operations::AttnSpanProbeSpec;
    let (dir, vindex, _) = build_fixture();
    let base_cache = dir.path().join("base_cache");
    let ref_cache = dir.path().join("ref_cache");
    let prompt = "t1 t2 t3 t4 t5 t6 t7 t8";

    // Parent edits L0 (so L1 attn differs from RAW_BASE); children A & B share L0..L2 and differ
    // only at L3 FFN, so --resume-ref yields resume_layer=3 > attn_layer=1!
    let l0_w = lcg_values(HIDDEN * INTERMEDIATE, 8101);
    let make_ov = |name: &str, l3_seed: Option<u64>| {
        let out = dir.path().join(name);
        std::fs::create_dir_all(&out).unwrap();
        let mut sh = ShardBuilder::new();
        push_bf16(
            &mut sh,
            "model.layers.0.feed_forward.w2.weight",
            &[HIDDEN, INTERMEDIATE],
            &l0_w,
        );
        if let Some(s) = l3_seed {
            push_bf16(
                &mut sh,
                "model.layers.3.feed_forward.w2.weight",
                &[HIDDEN, INTERMEDIATE],
                &lcg_values(HIDDEN * INTERMEDIATE, s),
            );
        }
        sh.write(&out);
        out
    };
    let ov_parent = make_ov("ov_parent", None);
    let ov_a = make_ov("ov_a", Some(8201));
    let ov_b = make_ov("ov_b", Some(8202));

    let spans = vec![
        AttnKeySpan {
            name: "first".into(),
            start: 0,
            end: 4,
        },
        AttnKeySpan {
            name: "second".into(),
            start: 4,
            end: 8,
        },
    ];
    let spec = AttnSpanProbeSpec {
        layer: 1,
        heads: Some(vec![0]),
        top_k: Some(4),
        spans: spans.clone(),
    };

    let mut cold_b = Session::new();
    cold_b
        .execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    cold_b
        .execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_b))).unwrap())
        .unwrap();
    let exp_attn = cold_b
        .diff_attn_with_spans(prompt, 1, Some(&[0]), Some(-1), 4, &spans)
        .unwrap();

    // Session 1: primes Parent@L3 checkpoint + L1 prefix-fingerprinted attn row on ov_a.
    let mut s1 = Session::new();
    s1.set_base_cache_dir(Some(base_cache.clone()));
    s1.set_ref_cache_dir(Some(ref_cache.clone()));
    s1.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    s1.set_resume_overlay(&ov_parent.display().to_string())
        .unwrap();
    s1.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_a))).unwrap())
        .unwrap();
    let d_a = s1
        .diff_logit_diff_with_options(prompt, "t7", "t8", None, Some(&spec))
        .unwrap();
    let a_a = d_a.attn.as_ref().expect("fused attn on ov_a");
    assert_ne!(
        a_a.resume_layer,
        Some(3),
        "L1 attn report must never claim resume_layer=3"
    );

    // Session 2 (fresh RAM, warm disk caches): ov_b resumes Stage 1 at L3 AND hits ov_a's cached
    // L1 attn row via prefix_state_fingerprint(L2) (0ms hit -> attn.resume_layer == None)!
    let mut s2 = Session::new();
    s2.set_base_cache_dir(Some(base_cache));
    s2.set_ref_cache_dir(Some(ref_cache));
    s2.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    s2.set_resume_overlay(&ov_parent.display().to_string())
        .unwrap();
    s2.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_b))).unwrap())
        .unwrap();
    let d_b1 = s2
        .diff_logit_diff_with_options(prompt, "t7", "t8", None, Some(&spec))
        .unwrap();
    assert_eq!(d_b1.resume_layer, Some(3));
    let a_b1 = d_b1.attn.as_ref().expect("fused attn on ov_b");
    assert_eq!(
        a_b1.resume_layer, None,
        "L1 attn must hit shared L0..L1 disk cache"
    );
    assert_eq!(
        a_b1.heads[0].tv_distance.to_bits(),
        exp_attn.heads[0].tv_distance.to_bits()
    );

    // Repeat on ov_b must hit candidate_cached=true (no permanent hidden-cache miss loop!).
    let d_b2 = s2
        .diff_logit_diff_with_options(prompt, "t7", "t8", None, Some(&spec))
        .unwrap();
    assert!(
        d_b2.candidate_cached,
        "repeat call must hit cached candidate hidden"
    );
}
