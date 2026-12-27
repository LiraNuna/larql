//! Integration tests for `ASSERT FROZEN`, relative sandwich-norm ballast detection
//! (`|gamma| < max(1e-3, 0.10 * median(|gamma|))`), and per-head / per-KV-group `||ΔW||`
//! telemetry in `OVERLAY SAFETENSORS`.

use std::path::Path;

use larql_lql::ast::{OverlayKind, Statement};
use larql_lql::operations::FrozenSpec;
use larql_lql::{parse, run_batch_structured_json_in as run_batch_json_in, Session};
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

struct BaseTensors {
    l3_q: Vec<f32>,
    l3_k: Vec<f32>,
    l3_o: Vec<f32>,
    l3_gate: Vec<f32>,
    l3_w2: Vec<f32>,
}

fn build_hybrid_ballast_fixture() -> (tempfile::TempDir, std::path::PathBuf, BaseTensors) {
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

    let mut base_l3 = None;
    for l in 0..4 {
        let p = format!("model.layers.{l}");
        let s = (l as u64 + 1) * 100;
        push_bf16(
            &mut shard,
            &format!("{p}.operator_norm.weight"),
            &[HIDDEN],
            &norm_values(HIDDEN, s + 1),
        );
        // On layer 3 post_ffn_norm: set row 0 to 0.05 (relative ballast < 0.10 * 1.0 = 0.10,
        // NOT < 1e-3 absolute ballast!) and all other rows to 1.0.
        let mut post_op = vec![1.0f32; HIDDEN];
        let mut post_ffn = vec![1.0f32; HIDDEN];
        if l == 3 {
            post_op[2] = 0.0005; // both abs and rel ballast
            post_ffn[0] = 0.05; // rel ballast ONLY (0.05 >= 1e-3, < 0.10 * 1.0)
        }
        push_bf16(
            &mut shard,
            &format!("{p}.post_operator_norm.weight"),
            &[HIDDEN],
            &post_op,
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
            &post_ffn,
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
            let qv = lcg_values(Q_HEADS * HEAD_DIM * HIDDEN, s + 5);
            let kv = lcg_values(KV_HEADS * HEAD_DIM * HIDDEN, s + 6);
            let vv = lcg_values(KV_HEADS * HEAD_DIM * HIDDEN, s + 7);
            let ov = lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, s + 8);
            let gv = lcg_values(Q_HEADS * HIDDEN, s + 14);
            push_bf16(
                &mut shard,
                &format!("{p}.self_attn.q_proj.weight"),
                &[Q_HEADS * HEAD_DIM, HIDDEN],
                &qv,
            );
            push_bf16(
                &mut shard,
                &format!("{p}.self_attn.k_proj.weight"),
                &[KV_HEADS * HEAD_DIM, HIDDEN],
                &kv,
            );
            push_bf16(
                &mut shard,
                &format!("{p}.self_attn.v_proj.weight"),
                &[KV_HEADS * HEAD_DIM, HIDDEN],
                &vv,
            );
            push_bf16(
                &mut shard,
                &format!("{p}.self_attn.o_proj.weight"),
                &[HIDDEN, Q_HEADS * HEAD_DIM],
                &ov,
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
                &gv,
            );
            if l == 3 {
                base_l3 = Some((qv, kv, ov, gv));
            }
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
        let w2 = lcg_values(HIDDEN * INTERMEDIATE, s + 13);
        push_bf16(
            &mut shard,
            &format!("{p}.feed_forward.w2.weight"),
            &[HIDDEN, INTERMEDIATE],
            &w2,
        );
        if l == 3 {
            let (l3_q, l3_k, l3_o, l3_gate) = base_l3.take().unwrap();
            let base = BaseTensors {
                l3_q,
                l3_k,
                l3_o,
                l3_gate,
                l3_w2: w2,
            };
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
            return (dir, vindex, base);
        }
    }
    unreachable!()
}

#[test]
fn parses_assert_frozen_syntax_and_rejects_empty() {
    let stmt = parse(
        r#"ASSERT FROZEN LAYERS 0-1 EMBEDDINGS NORMS SHORT_CONV BALLAST ATTN LAYER 1 FFN LAYERS (2, 3) HEADS (L3.H00, L3.H02) KV (L3.KV0) TENSORS ("3.feed_forward.w2.weight") TOL 1e-6;"#,
    )
    .expect("parses full ASSERT FROZEN");
    match stmt {
        Statement::AssertFrozen { spec } => {
            assert_eq!(spec.layers, vec![0, 1]);
            assert!(spec.embeddings);
            assert!(spec.norms);
            assert!(spec.short_conv);
            assert!(spec.ballast);
            assert_eq!(spec.attn_layers, vec![1]);
            assert_eq!(spec.ffn_layers, vec![2, 3]);
            assert_eq!(spec.heads, vec![(3, 0), (3, 2)]);
            assert_eq!(spec.kv_groups, vec![(3, 0)]);
            assert_eq!(spec.tensors, vec!["3.feed_forward.w2.weight"]);
            assert!((spec.tol - 1e-6).abs() < 1e-12);
        }
        other => panic!("unexpected AST: {other:?}"),
    }
    assert!(parse("ASSERT FROZEN;").is_err());
}

#[test]
fn overlay_emits_exact_per_head_kv_and_relative_ballast_and_assert_frozen_enforces_invariants() {
    let (dir, vindex, base) = build_hybrid_ballast_fixture();

    // 1. Build a CLEAN overlay modifying ONLY L3.H01 (q/o/gate), L3.KV1 (k), and non-ballast row 1 of L3.w2
    let clean_dir = dir.path().join("ov_clean");
    std::fs::create_dir_all(&clean_dir).unwrap();
    let mut q_mod = base.l3_q.clone();
    for r in HEAD_DIM..(2 * HEAD_DIM) {
        q_mod[r * HIDDEN] += 0.25;
    }
    let mut o_mod = base.l3_o.clone();
    for r in 0..HIDDEN {
        // Avoid row 2 (abs/rel ballast of post_operator_norm)
        if r == 2 {
            continue;
        }
        o_mod[r * (Q_HEADS * HEAD_DIM) + HEAD_DIM] += 0.125;
    }
    let mut gate_mod = base.l3_gate.clone();
    gate_mod[HIDDEN] += 0.5; // head 1 of [Q_HEADS, HIDDEN]
    let mut k_mod = base.l3_k.clone();
    for r in HEAD_DIM..(2 * HEAD_DIM) {
        k_mod[r * HIDDEN] += 0.25; // KV group 1
    }
    let mut w2_clean = base.l3_w2.clone();
    w2_clean[INTERMEDIATE] += 0.25; // row 1 (NOT row 0 relative ballast!)

    let mut shard = ShardBuilder::new();
    push_bf16(
        &mut shard,
        "model.layers.3.self_attn.q_proj.weight",
        &[Q_HEADS * HEAD_DIM, HIDDEN],
        &q_mod,
    );
    push_bf16(
        &mut shard,
        "model.layers.3.self_attn.o_proj.weight",
        &[HIDDEN, Q_HEADS * HEAD_DIM],
        &o_mod,
    );
    push_bf16(
        &mut shard,
        "model.layers.3.self_attn.gate_proj.weight",
        &[Q_HEADS, HIDDEN],
        &gate_mod,
    );
    push_bf16(
        &mut shard,
        "model.layers.3.self_attn.k_proj.weight",
        &[KV_HEADS * HEAD_DIM, HIDDEN],
        &k_mod,
    );
    push_bf16(
        &mut shard,
        "model.layers.3.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &w2_clean,
    );
    shard.write(&clean_dir);

    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    let summary = sess
        .apply_external_overlay(&OverlayKind::Safetensors {
            path: clean_dir.display().to_string(),
        })
        .unwrap()
        .expect("overlay summary");

    assert_eq!(
        summary.total_rel_ballast_rows, 2,
        "L3 post_op[2] + L3 post_ffn[0]"
    );
    assert_eq!(summary.rel_ballast_rows_checked, 2);
    assert_eq!(summary.max_rel_ballast_drift, 0.0);
    assert_eq!(summary.max_ballast_drift, 0.0);

    let attn3 = summary
        .per_layer_attn_norms
        .get(&3)
        .expect("L3 attn norms must be emitted");
    assert_eq!(attn3.head_total[0], 0.0);
    assert!(attn3.head_total[1] > 0.0);
    assert!(attn3.q_proj[1] > 0.0 && attn3.o_proj[1] > 0.0 && attn3.gate_proj[1] > 0.0);
    assert_eq!(attn3.head_total[2], 0.0);
    assert_eq!(attn3.head_total[3], 0.0);
    assert_eq!(attn3.kv_total[0], 0.0);
    assert!(attn3.kv_total[1] > 0.0);

    // Per-layer ||ΔAttn||_F and ||ΔFFN||_F must decompose L3 exactly (Pythagorean identity)
    // since L3 norms are untouched in `clean_dir`.
    let l3_attn = *summary
        .per_layer_attn_frob
        .get(&3)
        .expect("L3 attn frob norm must be emitted");
    let l3_ffn = *summary
        .per_layer_ffn_frob
        .get(&3)
        .expect("L3 ffn frob norm must be emitted");
    let l3_tot = *summary.per_layer_norms.get(&3).unwrap();
    assert!(l3_attn > 0.0 && l3_ffn > 0.0);
    assert!(
        ((l3_attn * l3_attn + l3_ffn * l3_ffn).sqrt() - l3_tot).abs() < 1e-9,
        "attn^2 + ffn^2 must equal total^2: attn={l3_attn}, ffn={l3_ffn}, tot={l3_tot}"
    );
    assert!(!summary.per_layer_attn_frob.contains_key(&0));

    // Clean ASSERT FROZEN passes (L0..L2, embeddings, norms, short_conv, ballast, L3.H00/H02/KV0)
    let pass_spec = FrozenSpec {
        layers: vec![0, 1, 2],
        embeddings: true,
        norms: true,
        short_conv: true,
        attn_layers: vec![1],
        ffn_layers: vec![],
        heads: vec![(3, 0), (3, 2)],
        kv_groups: vec![(3, 0)],
        tensors: vec![],
        ballast: true,
        tol: 0.0,
        ..Default::default()
    };
    let rep_ok = sess.assert_frozen(&pass_spec).unwrap();
    assert!(rep_ok.ok, "unexpected violations: {:?}", rep_ok.violations);

    // Asserting modified head L3.H01 & KV1 fails with exact violations!
    let fail_res = sess.execute(&parse("ASSERT FROZEN HEADS (L3.H01) KV (L3.KV1);").unwrap());
    assert!(fail_res.is_err(), "L3.H01 and L3.KV1 were modified");
    let err_msg = fail_res.unwrap_err().to_string();
    assert!(err_msg.contains("L03.H01"), "err: {err_msg}");
    assert!(err_msg.contains("L03.KV1"), "err: {err_msg}");

    // 2. Build a DIRTY overlay touching relative-ballast row 0 of L3.w2 AND L0 ShortConv!
    let dirty_dir = dir.path().join("ov_dirty");
    std::fs::create_dir_all(&dirty_dir).unwrap();
    let mut w2_dirty = base.l3_w2.clone();
    w2_dirty[0] += 0.125; // row 0 IS relative ballast (< 0.10 * 1.0) even though post_ffn_norm[0] = 0.05 >= 1e-3!
    let mut dirty_shard = ShardBuilder::new();
    push_bf16(
        &mut dirty_shard,
        "model.layers.3.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &w2_dirty,
    );
    push_bf16(
        &mut dirty_shard,
        "model.layers.0.conv.out_proj.weight",
        &[HIDDEN, HIDDEN],
        &lcg_values(HIDDEN * HIDDEN, 9999),
    );
    dirty_shard.write(&dirty_dir);

    let sum_dirty = sess
        .apply_external_overlay(&OverlayKind::Safetensors {
            path: dirty_dir.display().to_string(),
        })
        .unwrap()
        .unwrap();
    // Absolute ballast is 0.0 (since 0.05 >= 1e-3), but RELATIVE ballast catches it!
    assert_eq!(sum_dirty.max_ballast_drift, 0.0);
    assert!(sum_dirty.max_rel_ballast_drift > 0.1);
    assert!(
        sum_dirty
            .per_layer_attn_frob
            .get(&0)
            .copied()
            .unwrap_or(0.0)
            > 0.0,
        "L0 ShortConv edit must appear in per_layer_attn_frob[0]"
    );
    assert!(
        sum_dirty.per_layer_ffn_frob.get(&3).copied().unwrap_or(0.0) > 0.0,
        "L3 w2 edit must appear in per_layer_ffn_frob[3]"
    );

    let out = run_batch_json_in(&mut sess, "ASSERT FROZEN LAYERS 0-1 SHORT_CONV BALLAST;");
    assert_eq!(
        out.errors, 1,
        "ASSERT FROZEN violation must increment BatchOutcome.errors"
    );
    let data = &out.results[0]["data"];
    assert_eq!(data["ok"], serde_json::json!(false));
    let cats: Vec<&str> = data["violations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["category"].as_str().unwrap())
        .collect();
    assert!(cats.contains(&"layer"), "cats: {cats:?}");
    assert!(cats.contains(&"short_conv"), "cats: {cats:?}");
    assert!(cats.contains(&"ballast"), "cats: {cats:?}");

    // H1: restore_from_base refreshes overlay.integrity so ASSERT FROZEN reflects restored L0,
    // and reset_patches restores the original violation!
    sess.restore_from_base(&[larql_lql::operations::OverlayTargetSpec {
        layer: Some(0),
        ..Default::default()
    }])
    .unwrap();
    let rep_restored = sess
        .assert_frozen(&FrozenSpec {
            layers: vec![0],
            short_conv: true,
            ..Default::default()
        })
        .unwrap();
    assert!(
        rep_restored.ok,
        "after restoring L0 to Base, ASSERT FROZEN LAYER 0 SHORT_CONV must pass: {:?}",
        rep_restored.violations
    );
    assert!(sess.reset_patches().unwrap());
    let rep_reset = sess
        .assert_frozen(&FrozenSpec {
            layers: vec![0],
            short_conv: true,
            ..Default::default()
        })
        .unwrap();
    assert!(
        !rep_reset.ok,
        "after reset_patches, L0 ShortConv violation must reappear"
    );

    // L1: Positive scientific notation TOL (e.g. `1e5`) parses cleanly.
    let parsed_pos_sci = parse("ASSERT FROZEN LAYERS 0-1 TOL 1e5;").unwrap();
    assert!(
        sess.execute(&parsed_pos_sci).is_ok(),
        "TOL 1e5 must parse as 100000.0 and pass"
    );

    // C3: Direct conv.conv.weight edit is caught by LAYER 0 + SHORT_CONV, and NaN fails closed
    // even under a huge TOL 1e5!
    let c3_dir = dir.path().join("ov_c3_conv_nan");
    std::fs::create_dir_all(&c3_dir).unwrap();
    let mut c3_shard = ShardBuilder::new();
    push_bf16(
        &mut c3_shard,
        "model.layers.0.conv.conv.weight",
        &[HIDDEN, 1, CONV_L_CACHE],
        &lcg_values(HIDDEN * CONV_L_CACHE, 424242),
    );
    let mut w2_nan = base.l3_w2.clone();
    w2_nan[0] = f32::NAN;
    push_bf16(
        &mut c3_shard,
        "model.layers.3.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &w2_nan,
    );
    c3_shard.write(&c3_dir);

    sess.apply_external_overlay(&OverlayKind::Safetensors {
        path: c3_dir.display().to_string(),
    })
    .unwrap();
    let rep_conv = sess
        .assert_frozen(&FrozenSpec {
            layers: vec![0],
            short_conv: true,
            ..Default::default()
        })
        .unwrap();
    assert!(!rep_conv.ok, "conv.conv.weight edit must trigger violation");
    assert!(
        rep_conv
            .violations
            .iter()
            .any(|v| v.category == "short_conv" && v.target.contains("conv.conv.weight")),
        "expected short_conv violation on conv.conv.weight, got: {:?}",
        rep_conv.violations
    );
    let rep_nan = sess
        .assert_frozen(&FrozenSpec {
            layers: vec![3],
            ballast: true,
            tol: 1e5,
            ..Default::default()
        })
        .unwrap();
    assert!(
        !rep_nan.ok,
        "NaN in w2 / relative ballast must fail closed even when tol=1e5"
    );
}
