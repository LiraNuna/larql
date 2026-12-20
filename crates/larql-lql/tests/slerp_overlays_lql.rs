//! Integration tests for in-RAM tiered `slerp_overlays` (SLERP unit/raw, LERP, scale_primary,
//! layer grafting, sandwich post-norm relative ballast pinning, and head/KV-group slice freezing).

use std::path::Path;

use larql_lql::operations::{FrozenSpec, SlerpComponentFilter, SlerpMode, SlerpRule, SlerpSpec};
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

fn build_hybrid_fixture_with_ballast() -> (tempfile::TempDir, std::path::PathBuf) {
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
        // Make row 0 and row 5 relative ballast (< 0.10 * median = 0.10) on every layer!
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

fn add_delta(base: &[f32], delta: &[f32]) -> Vec<f32> {
    base.iter().zip(delta).map(|(&b, &d)| b + d).collect()
}

#[test]
fn tiered_slerp_pins_ballast_freezes_hubs_resets_layer_and_matches_endpoints() {
    let (dir, vindex) = build_hybrid_fixture_with_ballast();

    // Build primary (`ov_a`) editing L1 sliding attn, L2 w1/w2/w3, L3 full attn + L3 w2,
    // and donor (`ov_b`) editing L1 sliding attn, L2 w2 (NOT w1/w3!), L3 full attn + L3 w2,
    // with orthogonal positive deltas (cos >= 0) so `slerp_raw` succeeds cleanly.
    let mut sa = ShardBuilder::new();
    let mut sb = ShardBuilder::new();

    for &(l, s_off) in &[(1usize, 200u64), (3usize, 400u64)] {
        let p = format!("model.layers.{l}.self_attn");
        let base_q = lcg_values(Q_HEADS * HEAD_DIM * HIDDEN, s_off + 5);
        let base_k = lcg_values(KV_HEADS * HEAD_DIM * HIDDEN, s_off + 6);
        let base_v = lcg_values(KV_HEADS * HEAD_DIM * HIDDEN, s_off + 7);
        let base_o = lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, s_off + 8);
        let base_g = lcg_values(Q_HEADS * HIDDEN, s_off + 14);
        let da_q: Vec<f32> = (0..base_q.len())
            .map(|i| if i % 2 == 0 { 0.12 } else { 0.0 })
            .collect();
        let db_q: Vec<f32> = (0..base_q.len())
            .map(|i| if i % 2 == 1 { 0.16 } else { 0.0 })
            .collect();
        let da_k: Vec<f32> = (0..base_k.len())
            .map(|i| if i % 2 == 0 { 0.10 } else { 0.0 })
            .collect();
        let db_k: Vec<f32> = (0..base_k.len())
            .map(|i| if i % 2 == 1 { 0.14 } else { 0.0 })
            .collect();
        let da_o: Vec<f32> = (0..base_o.len())
            .map(|i| if i % 2 == 0 { 0.11 } else { 0.0 })
            .collect();
        let db_o: Vec<f32> = (0..base_o.len())
            .map(|i| if i % 2 == 1 { 0.15 } else { 0.0 })
            .collect();
        let da_g: Vec<f32> = (0..base_g.len())
            .map(|i| if i % 2 == 0 { 0.09 } else { 0.0 })
            .collect();
        let db_g: Vec<f32> = (0..base_g.len())
            .map(|i| if i % 2 == 1 { 0.13 } else { 0.0 })
            .collect();

        push_bf16(
            &mut sa,
            &format!("{p}.q_proj.weight"),
            &[Q_HEADS * HEAD_DIM, HIDDEN],
            &add_delta(&base_q, &da_q),
        );
        push_bf16(
            &mut sb,
            &format!("{p}.q_proj.weight"),
            &[Q_HEADS * HEAD_DIM, HIDDEN],
            &add_delta(&base_q, &db_q),
        );
        push_bf16(
            &mut sa,
            &format!("{p}.k_proj.weight"),
            &[KV_HEADS * HEAD_DIM, HIDDEN],
            &add_delta(&base_k, &da_k),
        );
        push_bf16(
            &mut sb,
            &format!("{p}.k_proj.weight"),
            &[KV_HEADS * HEAD_DIM, HIDDEN],
            &add_delta(&base_k, &db_k),
        );
        push_bf16(
            &mut sa,
            &format!("{p}.v_proj.weight"),
            &[KV_HEADS * HEAD_DIM, HIDDEN],
            &add_delta(&base_v, &da_k),
        );
        push_bf16(
            &mut sb,
            &format!("{p}.v_proj.weight"),
            &[KV_HEADS * HEAD_DIM, HIDDEN],
            &add_delta(&base_v, &db_k),
        );
        push_bf16(
            &mut sa,
            &format!("{p}.o_proj.weight"),
            &[HIDDEN, Q_HEADS * HEAD_DIM],
            &add_delta(&base_o, &da_o),
        );
        push_bf16(
            &mut sb,
            &format!("{p}.o_proj.weight"),
            &[HIDDEN, Q_HEADS * HEAD_DIM],
            &add_delta(&base_o, &db_o),
        );
        push_bf16(
            &mut sa,
            &format!("{p}.gate_proj.weight"),
            &[Q_HEADS, HIDDEN],
            &add_delta(&base_g, &da_g),
        );
        push_bf16(
            &mut sb,
            &format!("{p}.gate_proj.weight"),
            &[Q_HEADS, HIDDEN],
            &add_delta(&base_g, &db_g),
        );
    }

    // L2 FFN: both edit w2; ONLY primary edits w1/w3 (matching v28/v24 structure!).
    let base_l2_w1 = lcg_values(INTERMEDIATE * HIDDEN, 311);
    let base_l2_w3 = lcg_values(INTERMEDIATE * HIDDEN, 312);
    let base_l2_w2 = lcg_values(HIDDEN * INTERMEDIATE, 313);
    let da_w1 = vec![0.10f32; base_l2_w1.len()];
    let da_w2: Vec<f32> = (0..base_l2_w2.len())
        .map(|i| if i % 2 == 0 { 0.12 } else { 0.0 })
        .collect();
    let db_w2: Vec<f32> = (0..base_l2_w2.len())
        .map(|i| if i % 2 == 1 { 0.12 } else { 0.0 })
        .collect();
    push_bf16(
        &mut sa,
        "model.layers.2.feed_forward.w1.weight",
        &[INTERMEDIATE, HIDDEN],
        &add_delta(&base_l2_w1, &da_w1),
    );
    push_bf16(
        &mut sa,
        "model.layers.2.feed_forward.w3.weight",
        &[INTERMEDIATE, HIDDEN],
        &add_delta(&base_l2_w3, &da_w1),
    );
    push_bf16(
        &mut sa,
        "model.layers.2.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &add_delta(&base_l2_w2, &da_w2),
    );
    push_bf16(
        &mut sb,
        "model.layers.2.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &add_delta(&base_l2_w2, &db_w2),
    );

    // L3 FFN: both edit w2 (will be reset via `raw_base` rule!).
    let base_l3_w2 = lcg_values(HIDDEN * INTERMEDIATE, 413);
    push_bf16(
        &mut sa,
        "model.layers.3.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &add_delta(&base_l3_w2, &da_w2),
    );
    push_bf16(
        &mut sb,
        "model.layers.3.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &add_delta(&base_l3_w2, &db_w2),
    );

    let dir_a = dir.path().join("ov_a");
    let dir_b = dir.path().join("ov_b");
    std::fs::create_dir_all(&dir_a).unwrap();
    std::fs::create_dir_all(&dir_b).unwrap();
    sa.write(&dir_a);
    sb.write(&dir_b);

    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();

    let spec = SlerpSpec {
        default_mode: SlerpMode::SlerpRaw,
        default_t: 0.70,
        rules: vec![
            SlerpRule {
                layers: None,
                layer_min: None,
                layer_max: None,
                components: vec![SlerpComponentFilter::AttnFull],
                mode: SlerpMode::Lerp,
                t: 0.50,
                ignore_other: false,
                allow_obtuse: false,
            },
            SlerpRule {
                layers: None,
                layer_min: None,
                layer_max: None,
                components: vec![SlerpComponentFilter::FfnGateUp],
                mode: SlerpMode::ScalePrimary,
                t: 0.30,
                ignore_other: false,
                allow_obtuse: false,
            },
            SlerpRule {
                layers: Some(vec![3]),
                layer_min: None,
                layer_max: None,
                components: vec![SlerpComponentFilter::Ffn],
                mode: SlerpMode::Base,
                t: 0.0,
                ignore_other: false,
                allow_obtuse: false,
            },
        ],
        ballast_rel: Some(0.10),
        ballast_abs: 1e-3,
        freeze_slices: vec!["L3.H00".into(), "L3.H02".into(), "L3.KV1".into()],
        ..Default::default()
    };

    let summary = sess
        .slerp_overlays(
            &dir_a.display().to_string(),
            Some(&dir_b.display().to_string()),
            &spec,
        )
        .unwrap();

    // 1. Ballast rows pinned bit-for-bit to Base (`0.000000`).
    assert_eq!(summary.max_rel_ballast_drift, 0.0);
    assert!(summary.rel_ballast_rows_checked > 0);
    // 2. L3 FFN reset to Base (`per_layer_ffn_frob` has NO L3 entry!).
    assert!(!summary.per_layer_ffn_frob.contains_key(&3));
    assert!(summary.per_layer_ffn_frob.contains_key(&2));
    // 3. Frozen hubs L3.H00, L3.H02, L3.KV1 are exact-zero, while unfrozen H01/H03/KV0 are > 0!
    let l3_attn = summary.per_layer_attn_norms.get(&3).expect("L3 attn norms");
    assert_eq!(l3_attn.head_total[0], 0.0);
    assert!(l3_attn.head_total[1] > 0.0);
    assert_eq!(l3_attn.head_total[2], 0.0);
    assert!(l3_attn.head_total[3] > 0.0);
    assert!(l3_attn.kv_total[0] > 0.0);
    assert_eq!(l3_attn.kv_total[1], 0.0);
    // 4. ASSERT FROZEN passes with 0 violations!
    let frozen = sess
        .assert_frozen(&FrozenSpec {
            layers: vec![0],
            embeddings: true,
            norms: true,
            short_conv: true,
            ffn_layers: vec![3],
            heads: vec![(3, 0), (3, 2)],
            kv_groups: vec![(3, 1)],
            ballast: true,
            tol: 0.0,
            ..Default::default()
        })
        .unwrap();
    assert!(frozen.ok, "unexpected violations: {:?}", frozen.violations);

    // 5. `slerp_raw` strictly beats `lerp` norm on orthogonal deltas (constructive norm preservation):
    //    For orthogonal equal-norm vectors at t=0.5, slerp_raw norm == sqrt(2) * lerp norm.
    let mut spec_lerp_only = spec.clone();
    spec_lerp_only.default_mode = SlerpMode::Lerp;
    spec_lerp_only.default_t = 0.50;
    let sum_lerp = sess
        .slerp_overlays(
            &dir_a.display().to_string(),
            Some(&dir_b.display().to_string()),
            &spec_lerp_only,
        )
        .unwrap();
    let mut spec_raw_only = spec_lerp_only.clone();
    spec_raw_only.default_mode = SlerpMode::SlerpRaw;
    let sum_raw = sess
        .slerp_overlays(
            &dir_a.display().to_string(),
            Some(&dir_b.display().to_string()),
            &spec_raw_only,
        )
        .unwrap();
    let l1_lerp = sum_lerp.per_layer_attn_frob[&1];
    let l1_raw = sum_raw.per_layer_attn_frob[&1];
    assert!(
        (l1_raw / l1_lerp - std::f64::consts::SQRT_2).abs() < 0.05,
        "orthogonal slerp_raw/lerp ratio expected ~sqrt(2), got {:.4}",
        l1_raw / l1_lerp
    );

    // 6. Guardrail: obtuse deltas rejected by `slerp_raw` when `allow_obtuse == false`.
    let mut s_opp = ShardBuilder::new();
    let neg_da_w2: Vec<f32> = da_w2.iter().map(|&x| -x).collect();
    push_bf16(
        &mut s_opp,
        "model.layers.2.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &add_delta(&base_l2_w2, &neg_da_w2),
    );
    let dir_opp = dir.path().join("ov_opp");
    std::fs::create_dir_all(&dir_opp).unwrap();
    s_opp.write(&dir_opp);
    let err = sess
        .slerp_overlays(
            &dir_a.display().to_string(),
            Some(&dir_opp.display().to_string()),
            &SlerpSpec {
                default_mode: SlerpMode::SlerpRaw,
                default_t: 0.5,
                ..Default::default()
            },
        )
        .unwrap_err();
    assert!(
        err.to_string().contains("obtuse"),
        "expected obtuse rejection, got: {err}"
    );

    // 7. Regression: antipodal vectors under `slerp_raw` + `allow_obtuse = true` fall back
    // cleanly to LERP instead of dividing by `sin(PI)` and overflowing to ±Inf.
    let anti_sum = sess
        .slerp_overlays(
            &dir_a.display().to_string(),
            Some(&dir_opp.display().to_string()),
            &SlerpSpec {
                default_mode: SlerpMode::Lerp,
                default_t: 0.5,
                rules: vec![SlerpRule {
                    layers: Some(vec![2]),
                    layer_min: None,
                    layer_max: None,
                    components: vec![SlerpComponentFilter::FfnDown],
                    mode: SlerpMode::SlerpRaw,
                    t: 0.5,
                    ignore_other: false,
                    allow_obtuse: true,
                }],
                ..Default::default()
            },
        )
        .unwrap();
    assert!(
        anti_sum.delta_frobenius_norm.is_finite(),
        "antipodal slerp_raw with allow_obtuse must stay finite, got {}",
        anti_sum.delta_frobenius_norm
    );
}
