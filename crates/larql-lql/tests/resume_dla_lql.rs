//! Integration tests for `Cand - ResumeRef` component DLA attribution (`diff_dla_against_resume_ref`
//! and inline `resume_dla` triggers on `logit_diff` / `diff_logit_diff`).

use std::path::Path;

use larql_lql::operations::{CaptureLayers, ResumeDlaSpec};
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
fn diff_resume_dla_and_drift_trigger_match_explicit_ref_diff_dla_bit_for_bit() {
    let (dir, vindex) = build_fixture();
    let base_cache = dir.path().join("base_cache");
    let ref_cache = dir.path().join("ref_cache");
    let prompt = "t1 t2 t3 t4 t5 t6".to_string();

    // Parent modifies L1.w2; Child keeps L1 identical to Parent and modifies L3.o_proj + L3.w2.
    let parent_dir = dir.path().join("parent_l1");
    let child_dir = dir.path().join("child_l3");
    std::fs::create_dir_all(&parent_dir).unwrap();
    std::fs::create_dir_all(&child_dir).unwrap();

    let p_l1_w2 = lcg_values(HIDDEN * INTERMEDIATE, 4401);
    let mut sp = ShardBuilder::new();
    push_bf16(
        &mut sp,
        "model.layers.1.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &p_l1_w2,
    );
    sp.write(&parent_dir);

    let mut sc = ShardBuilder::new();
    push_bf16(
        &mut sc,
        "model.layers.1.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &p_l1_w2,
    );
    push_bf16(
        &mut sc,
        "model.layers.3.self_attn.o_proj.weight",
        &[HIDDEN, Q_HEADS * HEAD_DIM],
        &lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, 4402),
    );
    push_bf16(
        &mut sc,
        "model.layers.3.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &lcg_values(HIDDEN * INTERMEDIATE, 4403),
    );
    sc.write(&child_dir);

    // Ground truth: explicit `set_ref_overlay(parent)` + `diff_dla` on L3.
    let mut gt = Session::new();
    gt.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    gt.set_ref_overlay(&parent_dir.display().to_string())
        .unwrap();
    gt.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&child_dir))).unwrap())
        .unwrap();
    let exp_dla = gt
        .diff_dla(
            &prompt,
            "t5",
            "t12",
            Some(&CaptureLayers::One(3)),
            Some(8),
            Some(4),
            None,
        )
        .unwrap();

    // Active session: compare against RAW_BASE (`ref_source == None`), mount parent as
    // `set_resume_overlay`, warm parent@L3, and run `diff_logit_diff_with_resume_dla` with
    // `max_drift = Some(0.0)` so any drift vs parent triggers `resume_dla` automatically!
    let mut sess = Session::new();
    sess.set_base_cache_dir(Some(base_cache));
    sess.set_ref_cache_dir(Some(ref_cache));
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    sess.set_resume_overlay(&parent_dir.display().to_string())
        .unwrap();
    let w = sess
        .warm_resume_layer(std::slice::from_ref(&prompt), Some(3))
        .unwrap();
    assert_eq!(w.warmed, 1);

    sess.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&child_dir))).unwrap())
        .unwrap();
    let rspec = ResumeDlaSpec {
        on_breach: true,
        max_drift: Some(0.0),
        drop_dir: None,
        layers: None, // auto-selects dirty layer L3..4!
        top_columns: Some(8),
        top_heads: Some(4),
        top_channels: None,
    };
    let rep = sess
        .diff_logit_diff_with_resume_dla(&prompt, "t5", "t12", None, None, Some(&rspec))
        .unwrap();
    assert!(
        rep.ref_source.is_none(),
        "main comparison must stay vs RAW_BASE"
    );
    assert_eq!(rep.resume_layer, Some(3));
    assert_eq!(
        rep.resume_logit_diff.unwrap().to_bits(),
        exp_dla.base_logit_diff.to_bits()
    );
    let rdla = rep
        .resume_dla
        .as_ref()
        .expect("resume_dla must trigger on drift vs parent");
    assert_eq!(rdla.layer_deltas, exp_dla.layer_deltas);
    assert_eq!(rdla.head_deltas, exp_dla.head_deltas);
    assert_eq!(rdla.column_deltas, exp_dla.column_deltas);
    // Verify additive decomposition weight_term + act_term == delta on every head delta!
    for hd in &rdla.head_deltas {
        assert!(
            ((hd.weight_term + hd.act_term) - hd.delta).abs() < 1e-4,
            "head L{}.H{}: w={} + a={} != d={}",
            hd.layer,
            hd.head,
            hd.weight_term,
            hd.act_term,
            hd.delta
        );
    }
}
