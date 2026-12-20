//! Integration tests for zero-disk-I/O in-RAM sparse FFN slot mounting (`mount_ffn_slots`),
//! `.safetensors` sparse-slot bundles, ballast pinning, `L3` resume stacking, and
//! `zero_modified_ffn_slots` (`zero(RAW)` vs `add(neuron)` decomposition).

use std::path::Path;

use larql_lql::operations::{load_ffn_slot_patches_from_safetensors, FfnSlotPatch, SeqKlTeacher};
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

fn build_4layer_fixture() -> (tempfile::TempDir, std::path::PathBuf) {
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
        let mut post_ffn = vec![1.0f32; HIDDEN];
        post_ffn[1] = 0.02; // Relative ballast row 1!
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

#[test]
fn mount_ffn_slots_matches_materialized_checkpoint_pins_ballast_and_zeroes_modified_slots() {
    let (dir, vindex) = build_4layer_fixture();
    let base_cache = dir.path().join("base_cache");
    let ref_cache = dir.path().join("ref_cache");
    let prompt = "t1 t2 t3 t4 t5 t6".to_string();

    // Anchor overlay modifies L2.w2 (pinning ballast row 1 to Base, leaving L3 untouched).
    let anchor_dir = dir.path().join("anchor_l2");
    std::fs::create_dir_all(&anchor_dir).unwrap();
    let mut s_anc = ShardBuilder::new();
    let base_l2_w2 = lcg_values(HIDDEN * INTERMEDIATE, 313);
    let mut anc_l2_w2 = lcg_values(HIDDEN * INTERMEDIATE, 5501);
    anc_l2_w2[INTERMEDIATE..(INTERMEDIATE + INTERMEDIATE)]
        .copy_from_slice(&base_l2_w2[INTERMEDIATE..(INTERMEDIATE + INTERMEDIATE)]);
    push_bf16(
        &mut s_anc,
        "model.layers.2.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &anc_l2_w2,
    );
    s_anc.write(&anchor_dir);

    // Prepare 2 sparse L3 slot patches (slots 3 and 17), intentionally injecting non-zero value
    // in ballast row 1 of w2_col to verify ballast pinning!
    let mut w1_s3 = lcg_values(HIDDEN, 9001);
    let mut w3_s3 = lcg_values(HIDDEN, 9002);
    let mut w2_s3 = lcg_values(HIDDEN, 9003);
    w2_s3[1] = 0.77; // ballast row!
    let w1_s17 = lcg_values(HIDDEN, 9011);
    let w3_s17 = lcg_values(HIDDEN, 9012);
    let w2_s17 = lcg_values(HIDDEN, 9013);

    // Encode to BF16 and build a ground-truth materialized disk checkpoint (`mat_dir`).
    let round_bf16 = |vals: &[f32]| -> Vec<f32> {
        let bytes = larql_models::quant::half::encode_bf16(vals);
        bytes
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect()
    };
    w1_s3 = round_bf16(&w1_s3);
    w3_s3 = round_bf16(&w3_s3);
    w2_s3 = round_bf16(&w2_s3);

    let mut mat_w1 = round_bf16(&lcg_values(INTERMEDIATE * HIDDEN, 411));
    let mut mat_w3 = round_bf16(&lcg_values(INTERMEDIATE * HIDDEN, 412));
    let mut mat_w2 = round_bf16(&lcg_values(HIDDEN * INTERMEDIATE, 413));
    let base_l3_w2 = mat_w2.clone();
    for c in 0..HIDDEN {
        mat_w1[3 * HIDDEN + c] = w1_s3[c];
        mat_w3[3 * HIDDEN + c] = w3_s3[c];
        mat_w2[c * INTERMEDIATE + 3] = if c == 1 {
            base_l3_w2[c * INTERMEDIATE + 3]
        } else {
            w2_s3[c]
        };
        mat_w1[17 * HIDDEN + c] = round_bf16(&w1_s17)[c];
        mat_w3[17 * HIDDEN + c] = round_bf16(&w3_s17)[c];
        mat_w2[c * INTERMEDIATE + 17] = if c == 1 {
            base_l3_w2[c * INTERMEDIATE + 17]
        } else {
            round_bf16(&w2_s17)[c]
        };
    }
    let mat_dir = dir.path().join("mat_l3");
    std::fs::create_dir_all(&mat_dir).unwrap();
    let mut s_mat = ShardBuilder::new();
    push_bf16(
        &mut s_mat,
        "model.layers.2.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &anc_l2_w2,
    );
    push_bf16(
        &mut s_mat,
        "model.layers.3.feed_forward.w1.weight",
        &[INTERMEDIATE, HIDDEN],
        &mat_w1,
    );
    push_bf16(
        &mut s_mat,
        "model.layers.3.feed_forward.w3.weight",
        &[INTERMEDIATE, HIDDEN],
        &mat_w3,
    );
    push_bf16(
        &mut s_mat,
        "model.layers.3.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &mat_w2,
    );
    s_mat.write(&mat_dir);

    // Also test loading from a lightweight sparse `.safetensors` patch bundle!
    let sparse_dir = dir.path().join("sparse_bundle");
    std::fs::create_dir_all(&sparse_dir).unwrap();
    let mut s_sp = ShardBuilder::new();
    push_bf16(&mut s_sp, "slot_3.w1", &[HIDDEN], &w1_s3);
    push_bf16(&mut s_sp, "slot_3.w3", &[HIDDEN], &w3_s3);
    push_bf16(&mut s_sp, "slot_3.w2", &[HIDDEN], &w2_s3);
    push_bf16(&mut s_sp, "slot_17.w1", &[HIDDEN], &w1_s17);
    push_bf16(&mut s_sp, "slot_17.w3", &[HIDDEN], &w3_s17);
    push_bf16(&mut s_sp, "slot_17.w2", &[HIDDEN], &w2_s17);
    s_sp.write(&sparse_dir);
    let loaded_patches =
        load_ffn_slot_patches_from_safetensors(&sparse_dir.join("model.safetensors"), None)
            .unwrap();
    assert_eq!(loaded_patches.len(), 2);

    // Ground truth from materialized disk checkpoint.
    let mut ref_sess = Session::new();
    ref_sess
        .execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    ref_sess
        .execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&mat_dir))).unwrap())
        .unwrap();
    let exp_ld = ref_sess.logit_diff(&prompt, "t5", "t12").unwrap();

    // Mount anchor via `set_resume_overlay`, warm L3 once, then mount sparse slots in RAM!
    let mut sess = Session::new();
    sess.set_base_cache_dir(Some(base_cache));
    sess.set_ref_cache_dir(Some(ref_cache));
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    sess.set_resume_overlay(&anchor_dir.display().to_string())
        .unwrap();
    let w = sess
        .warm_resume_layer(std::slice::from_ref(&prompt), Some(3))
        .unwrap();
    assert_eq!(w.warmed, 1);

    let summary = sess
        .mount_ffn_slots(
            Some("resume_ref"),
            Some(3),
            &loaded_patches,
            true,
            1e-3,
            Some(0.10),
        )
        .unwrap();
    assert_eq!(
        summary.max_rel_ballast_drift, 0.0,
        "ballast row 1 must stay 0.000000!"
    );

    let got_ld = sess.logit_diff(&prompt, "t5", "t12").unwrap();
    assert_eq!(
        got_ld.resume_layer,
        Some(3),
        "sparse L3 mount must resume at L3!"
    );
    assert_eq!(
        got_ld.logit_diff.to_bits(),
        exp_ld.logit_diff.to_bits(),
        "in-RAM mount_ffn_slots must match materialized safetensors bit-for-bit!"
    );

    // Scale w2 of slot 3 to 0.5x in RAM and verify logit_diff changes smoothly!
    let mut scaled_patches = loaded_patches.clone();
    scaled_patches[0].scale = 0.5;
    let _ = sess
        .mount_ffn_slots(
            Some("resume_ref"),
            Some(3),
            &scaled_patches,
            true,
            1e-3,
            Some(0.10),
        )
        .unwrap();
    let scaled_ld = sess.logit_diff(&prompt, "t5", "t12").unwrap();
    assert_eq!(scaled_ld.resume_layer, Some(3));
    assert_ne!(scaled_ld.logit_diff.to_bits(), got_ld.logit_diff.to_bits());

    // `zero_modified_ffn_slots` auto-detects modified slots [3, 17], zeroes ONLY them with
    // ballast pinned, and lets `diff_seq_kl` decompose zero(RAW) vs full!
    sess.set_ref_overlay(&anchor_dir.display().to_string())
        .unwrap();
    let (zeroed_slots, zsum) = sess
        .zero_modified_ffn_slots(Some("resume_ref"), Some(3), true)
        .unwrap();
    assert_eq!(zeroed_slots, vec![3, 17]);
    assert_eq!(zsum.max_rel_ballast_drift, 0.0);
    let kl_zero = sess
        .diff_seq_kl(
            &prompt,
            Some(2),
            None,
            SeqKlTeacher::Reference,
            2,
            2,
            2,
            false,
        )
        .unwrap();
    assert_eq!(kl_zero.resume_layer, Some(3));
    assert!(kl_zero.mean_kl >= 0.0);

    // Explicit `FfnSlotPatch::zero_slot` round-trip check on slot 3 only.
    let _ = sess
        .mount_ffn_slots(
            Some("resume_ref"),
            Some(3),
            &[FfnSlotPatch::zero_slot(3)],
            true,
            1e-3,
            Some(0.10),
        )
        .unwrap();
    let (detected_one, _) = sess
        .zero_modified_ffn_slots(Some("resume_ref"), Some(3), true)
        .unwrap();
    assert_eq!(detected_one, vec![3]);

    // Regression: zeroing L3 slots vs `base` preserves L2 weights on `cand_ov` (never wipes L2!).
    let (detected_vs_base, zsum_base) = sess
        .zero_modified_ffn_slots(Some("base"), Some(3), true)
        .unwrap();
    assert_eq!(detected_vs_base, vec![3]);
    assert!(
        zsum_base.per_layer_ffn_frob.get(&2).copied().unwrap_or(0.0) > 1e-3,
        "zero_modified_ffn_slots must preserve candidate L2 FFN weights, got {:?}",
        zsum_base.per_layer_ffn_frob
    );

    // Regression: non-finite bf16_u16 (NaN / Inf) is rejected cleanly.
    let mut bad_patch = FfnSlotPatch::zero_slot(5);
    bad_patch.zero = false;
    bad_patch.w2_bf16_u16 = Some(vec![0x7f80u16; HIDDEN]); // +Inf in BF16
    assert!(
        sess.mount_ffn_slots(Some("resume_ref"), Some(3), &[bad_patch], true, 0.0, None,)
            .is_err(),
        "expected non-finite bf16_u16 to be rejected"
    );
}
