//! Integration tests for in-memory `OVERLAY SAFETENSORS`, `OVERLAY LORA`, and `OVERLAY CLEAR`.

use std::path::Path;

use larql_lql::ast::{DlaTarget, OverlayKind};
use larql_lql::{parse, Session, Statement};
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

fn write_lfm3_config_and_tok(ckpt: &Path) {
    let config = serde_json::json!({
        "architectures": ["Lfm3ForCausalLM"],
        "model_type": "lfm3",
        "torch_dtype": "bfloat16",
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": 2,
        "num_attention_heads": Q_HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "vocab_size": VOCAB,
        "max_position_embeddings": 64,
        "norm_eps": 1e-5,
        "conv_L_cache": CONV_L_CACHE,
        "conv_bias": false,
        "use_sandwich_norm": true,
        "tie_word_embeddings": true,
        "layer_types": ["conv", "full_attention"],
        "rope_parameters": {
            "full_attention": {
                "rope_type": "default",
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.5
            }
        }
    });
    std::fs::write(ckpt.join("config.json"), config.to_string()).unwrap();

    let mut vocab = serde_json::Map::new();
    for id in 0..VOCAB {
        let tok = match id {
            0 => "<bos>".to_string(),
            1 => "alpha".to_string(),
            2 => "beta".to_string(),
            3 => "gamma".to_string(),
            other => format!("tok{other}"),
        };
        vocab.insert(tok, serde_json::json!(id));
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
}

struct BaseWeights {
    w2_l1: Vec<f32>,
    o_proj_l1: Vec<f32>,
}

fn write_lfm3_shard(
    ckpt: &Path,
    override_w2_l1: Option<&[f32]>,
    override_o_l1: Option<&[f32]>,
) -> BaseWeights {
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

    let mut w2_l1 = Vec::new();
    let mut o_proj_l1 = Vec::new();

    for (layer, &kind) in ["conv", "full_attention"].iter().enumerate() {
        let seed = 200 + layer as u64 * 30;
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
            let base_o = lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, seed + 7);
            o_proj_l1 = base_o.clone();
            push_bf16(
                &mut shard,
                &format!("{p}.self_attn.o_proj.weight"),
                &[HIDDEN, Q_HEADS * HEAD_DIM],
                override_o_l1.unwrap_or(&base_o),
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
            &format!("{p}.feed_forward.w3.weight"),
            &[INTERMEDIATE, HIDDEN],
            &lcg_values(INTERMEDIATE * HIDDEN, seed + 12),
        );
        let base_w2 = lcg_values(HIDDEN * INTERMEDIATE, seed + 13);
        let w2_vals = if layer == 1 {
            w2_l1 = base_w2.clone();
            override_w2_l1.unwrap_or(&base_w2)
        } else {
            &base_w2
        };
        push_bf16(
            &mut shard,
            &format!("{p}.feed_forward.w2.weight"),
            &[HIDDEN, INTERMEDIATE],
            w2_vals,
        );
    }
    shard.write(ckpt);
    BaseWeights { w2_l1, o_proj_l1 }
}

#[test]
fn parses_overlay_forms() {
    let s1 = parse(r#"OVERLAY SAFETENSORS "cand_dir";"#).unwrap();
    assert!(!s1.writes_artifact());
    assert_eq!(s1.verb(), "OVERLAY");
    assert!(matches!(
        s1,
        Statement::Overlay {
            kind: OverlayKind::Safetensors { ref path }
        } if path == "cand_dir"
    ));

    let s2 = parse(r#"OVERLAY LORA "adapter_dir" SCALE 0.5;"#).unwrap();
    assert!(matches!(
        s2,
        Statement::Overlay {
            kind: OverlayKind::Lora { ref path, scale: Some(s) }
        } if path == "adapter_dir" && (s - 0.5).abs() < 1e-12
    ));

    let s3 = parse("OVERLAY CLEAR;").unwrap();
    assert!(matches!(
        s3,
        Statement::Overlay {
            kind: OverlayKind::Clear
        }
    ));
}

#[test]
fn overlay_safetensors_skips_unchanged_and_matches_full_reencode_bit_for_bit() {
    let dir = tempfile::tempdir().unwrap();
    let base_ckpt = dir.path().join("base_ckpt");
    let cand_ckpt = dir.path().join("cand_ckpt");
    std::fs::create_dir_all(&base_ckpt).unwrap();
    std::fs::create_dir_all(&cand_ckpt).unwrap();
    write_lfm3_config_and_tok(&base_ckpt);
    write_lfm3_config_and_tok(&cand_ckpt);

    let base_w = write_lfm3_shard(&base_ckpt, None, None);

    // Mutate only 2 tensors (w2 and o_proj on layer 1) in candidate checkpoint.
    let mut mod_w2 = base_w.w2_l1.clone();
    for (i, v) in mod_w2.iter_mut().enumerate() {
        if i % 3 == 0 {
            *v += 0.15;
        }
    }
    let mut mod_o = base_w.o_proj_l1.clone();
    for (i, v) in mod_o.iter_mut().enumerate() {
        if i % 4 == 0 {
            *v -= 0.12;
        }
    }
    write_lfm3_shard(&cand_ckpt, Some(&mod_w2), Some(&mod_o));

    let base_vindex = dir.path().join("base.vindex3");
    let cand_vindex = dir.path().join("cand.vindex3");
    encode_checkpoint(&base_ckpt, &base_vindex).unwrap();
    encode_checkpoint(&cand_ckpt, &cand_vindex).unwrap();

    // Baseline session on base.vindex3
    let mut base_sess = Session::new();
    base_sess
        .execute(&parse(&format!(r#"USE "{}";"#, q(&base_vindex))).unwrap())
        .unwrap();
    let base_pred = base_sess.predict("alpha beta", 4).unwrap();
    let base_dla = base_sess
        .dla(
            "alpha beta",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
            None,
            Some(4),
            Some(2),
            Some(2),
        )
        .unwrap();

    // Candidate session on freshly encoded cand.vindex3
    let mut cand_sess = Session::new();
    cand_sess
        .execute(&parse(&format!(r#"USE "{}";"#, q(&cand_vindex))).unwrap())
        .unwrap();
    let cand_pred = cand_sess.predict("alpha beta", 4).unwrap();
    let cand_dla = cand_sess
        .dla(
            "alpha beta",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
            None,
            Some(4),
            Some(2),
            Some(2),
        )
        .unwrap();

    // Mount candidate checkpoint as an in-memory overlay on top of base_sess!
    let summary = base_sess
        .apply_external_overlay(&OverlayKind::Safetensors {
            path: cand_ckpt.display().to_string(),
        })
        .unwrap()
        .expect("overlay summary");
    assert_eq!(summary.overlaid_tensors, 2);
    assert!(summary.unchanged_skipped >= 15, "{summary:?}");
    assert!(
        summary.delta_frobenius_norm > 0.1,
        "expected non-zero delta Frobenius norm, got {summary:?}"
    );
    assert_eq!(summary.per_layer_norms.len(), 1);
    assert!(
        (summary.per_layer_norms[&1] - summary.delta_frobenius_norm).abs() < 1e-9,
        "L1-only edit per_layer_norms[1] must equal total delta_frobenius_norm"
    );

    let ov_pred = base_sess.predict("alpha beta", 4).unwrap();
    let ov_dla = base_sess
        .dla(
            "alpha beta",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
            None,
            Some(4),
            Some(2),
            Some(2),
        )
        .unwrap();

    // Verify bit-exact parity with freshly encoded candidate container.
    assert_ne!(
        base_dla.exact_logit_diff.to_bits(),
        ov_dla.exact_logit_diff.to_bits(),
        "overlay must actually change model output"
    );
    assert_eq!(
        ov_dla.exact_logit_diff.to_bits(),
        cand_dla.exact_logit_diff.to_bits()
    );
    for (a, b) in ov_pred.top.iter().zip(cand_pred.top.iter()) {
        assert_eq!(a.token_id, b.token_id);
        assert_eq!(a.probability.to_bits(), b.probability.to_bits());
    }

    // Exporting safetensors while overlay is active writes the overlaid weights!
    let exported = dir.path().join("exported_overlaid");
    base_sess
        .execute(
            &parse(&format!(
                r#"EXPORT SAFETENSORS "{}" FROM BASE "{}";"#,
                q(&exported),
                q(&base_ckpt)
            ))
            .unwrap(),
        )
        .unwrap();
    let reenc = dir.path().join("reenc_overlaid.vindex3");
    encode_checkpoint(&exported, &reenc).unwrap();
    let mut check_sess = Session::new();
    check_sess
        .execute(&parse(&format!(r#"USE "{}";"#, q(&reenc))).unwrap())
        .unwrap();
    let reenc_pred = check_sess.predict("alpha beta", 4).unwrap();
    for (a, b) in reenc_pred.top.iter().zip(cand_pred.top.iter()) {
        assert_eq!(a.token_id, b.token_id);
        assert_eq!(a.probability.to_bits(), b.probability.to_bits());
    }

    // OVERLAY CLEAR restores exact untouched base predictions!
    base_sess
        .execute(&parse("OVERLAY CLEAR;").unwrap())
        .unwrap();
    let restored_pred = base_sess.predict("alpha beta", 4).unwrap();
    for (a, b) in restored_pred.top.iter().zip(base_pred.top.iter()) {
        assert_eq!(a.token_id, b.token_id);
        assert_eq!(a.probability.to_bits(), b.probability.to_bits());
    }
}

#[test]
fn overlay_lora_matches_explicitly_merged_checkpoint_bit_for_bit() {
    let dir = tempfile::tempdir().unwrap();
    let base_ckpt = dir.path().join("base_ckpt");
    let merged_ckpt = dir.path().join("merged_ckpt");
    let lora_dir = dir.path().join("adapter");
    std::fs::create_dir_all(&base_ckpt).unwrap();
    std::fs::create_dir_all(&merged_ckpt).unwrap();
    std::fs::create_dir_all(&lora_dir).unwrap();
    write_lfm3_config_and_tok(&base_ckpt);
    write_lfm3_config_and_tok(&merged_ckpt);

    let base_w = write_lfm3_shard(&base_ckpt, None, None);

    // Build a rank-4 PEFT LoRA adapter targeting 1.self_attn.o_proj.weight (16 x 16).
    let rank = 4usize;
    let alpha = 8.0f64;
    let scale_arg = 0.5f64;
    let factor = scale_arg * (alpha / rank as f64);
    let lora_a = lcg_values(rank * HIDDEN, 901);
    let lora_b = lcg_values(HIDDEN * rank, 902);

    std::fs::write(
        lora_dir.join("adapter_config.json"),
        serde_json::json!({
            "peft_type": "LORA",
            "r": rank,
            "lora_alpha": alpha,
            "target_modules": ["o_proj"]
        })
        .to_string(),
    )
    .unwrap();

    // Round A and B to BF16 in the adapter file (matching PyTorch PEFT safetensors).
    let a_bf16 = larql_models::quant::half::encode_bf16(&lora_a);
    let b_bf16 = larql_models::quant::half::encode_bf16(&lora_b);
    let a_f32: Vec<f32> = a_bf16
        .chunks_exact(2)
        .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
        .collect();
    let b_f32: Vec<f32> = b_bf16
        .chunks_exact(2)
        .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
        .collect();

    let mut adapter_shard = ShardBuilder::new();
    adapter_shard.push_bytes(
        "base_model.model.model.layers.1.self_attn.o_proj.lora_A.weight",
        "BF16",
        &[rank, HIDDEN],
        &a_bf16,
    );
    adapter_shard.push_bytes(
        "base_model.model.model.layers.1.self_attn.o_proj.lora_B.weight",
        "BF16",
        &[HIDDEN, rank],
        &b_bf16,
    );
    // Write as adapter_model.safetensors
    adapter_shard.write(&lora_dir);
    std::fs::rename(
        lora_dir.join("model.safetensors"),
        lora_dir.join("adapter_model.safetensors"),
    )
    .unwrap();

    // Compute exact reference merged BF16 matrix: base_bf16 + factor * (B @ A).
    let base_o_bf16 = larql_models::quant::half::encode_bf16(&base_w.o_proj_l1);
    let base_o_f32: Vec<f32> = base_o_bf16
        .chunks_exact(2)
        .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
        .collect();
    let mut merged_o = vec![0.0f32; HIDDEN * HIDDEN];
    for i in 0..HIDDEN {
        for j in 0..HIDDEN {
            let mut acc = 0.0f64;
            for r in 0..rank {
                acc += f64::from(b_f32[i * rank + r]) * f64::from(a_f32[r * HIDDEN + j]);
            }
            merged_o[i * HIDDEN + j] =
                (f64::from(base_o_f32[i * HIDDEN + j]) + factor * acc) as f32;
        }
    }
    write_lfm3_shard(&merged_ckpt, None, Some(&merged_o));

    let base_vindex = dir.path().join("base.vindex3");
    let merged_vindex = dir.path().join("merged.vindex3");
    encode_checkpoint(&base_ckpt, &base_vindex).unwrap();
    encode_checkpoint(&merged_ckpt, &merged_vindex).unwrap();

    let mut ov_sess = Session::new();
    ov_sess
        .execute(&parse(&format!(r#"USE "{}";"#, q(&base_vindex))).unwrap())
        .unwrap();
    let lines = ov_sess
        .execute(
            &parse(&format!(
                r#"OVERLAY LORA "{}" SCALE {scale_arg};"#,
                q(&lora_dir)
            ))
            .unwrap(),
        )
        .unwrap();
    assert!(lines[0].contains("1 modified tensor(s)"), "{lines:?}");

    let mut ref_sess = Session::new();
    ref_sess
        .execute(&parse(&format!(r#"USE "{}";"#, q(&merged_vindex))).unwrap())
        .unwrap();

    let ov_pred = ov_sess.predict("alpha beta", 4).unwrap();
    let ref_pred = ref_sess.predict("alpha beta", 4).unwrap();
    for (a, b) in ov_pred.top.iter().zip(ref_pred.top.iter()) {
        assert_eq!(a.token_id, b.token_id);
        assert_eq!(a.probability.to_bits(), b.probability.to_bits());
    }
}

#[test]
fn blend_overlays_matches_explicit_weighted_checkpoint_bit_for_bit() {
    use larql_lql::operations::BlendComponent;

    let dir = tempfile::tempdir().unwrap();
    let base_ckpt = dir.path().join("base_ckpt");
    let ckpt_a = dir.path().join("ckpt_a");
    let ckpt_b = dir.path().join("ckpt_b");
    let ckpt_mid = dir.path().join("ckpt_mid");
    for d in [&base_ckpt, &ckpt_a, &ckpt_b, &ckpt_mid] {
        std::fs::create_dir_all(d).unwrap();
        write_lfm3_config_and_tok(d);
    }

    let base_w = write_lfm3_shard(&base_ckpt, None, None);
    let round_bf16 = |vals: &[f32]| -> Vec<f32> {
        let bytes = larql_models::quant::half::encode_bf16(vals);
        bytes
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect()
    };
    let base_w2 = round_bf16(&base_w.w2_l1);
    let base_o = round_bf16(&base_w.o_proj_l1);

    // Checkpoint A modifies w2_l1 + o_proj_l1; Checkpoint B modifies ONLY o_proj_l1.
    let a_w2 = round_bf16(&base_w2.iter().map(|&v| v + 0.20).collect::<Vec<_>>());
    let a_o = round_bf16(&base_o.iter().map(|&v| v - 0.16).collect::<Vec<_>>());
    let b_o = round_bf16(&base_o.iter().map(|&v| v + 0.12).collect::<Vec<_>>());
    write_lfm3_shard(&ckpt_a, Some(&a_w2), Some(&a_o));
    write_lfm3_shard(&ckpt_b, None, Some(&b_o));

    // Explicit 0.5*A + 0.5*B checkpoint (where B keeps base_w2 on w2_l1!)
    let mid_w2: Vec<f32> = base_w2
        .iter()
        .zip(&a_w2)
        .map(|(&b, &a)| (0.5 * (a as f64) + 0.5 * (b as f64)) as f32)
        .collect();
    let mid_o: Vec<f32> = a_o
        .iter()
        .zip(&b_o)
        .map(|(&a, &b)| (0.5 * (a as f64) + 0.5 * (b as f64)) as f32)
        .collect();
    write_lfm3_shard(&ckpt_mid, Some(&mid_w2), Some(&mid_o));

    let base_vindex = dir.path().join("base.vindex3");
    let mid_vindex = dir.path().join("mid.vindex3");
    encode_checkpoint(&base_ckpt, &base_vindex).unwrap();
    encode_checkpoint(&ckpt_mid, &mid_vindex).unwrap();

    let mut ref_sess = Session::new();
    ref_sess
        .execute(&parse(&format!(r#"USE "{}";"#, q(&mid_vindex))).unwrap())
        .unwrap();
    let ref_ld = ref_sess
        .logit_diff(
            "alpha beta",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();

    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&base_vindex))).unwrap())
        .unwrap();

    // 50/50 in-memory blend must match explicit 50/50 checkpoint bit-for-bit!
    let s50 = sess
        .blend_overlays(&[
            BlendComponent {
                path: ckpt_a.display().to_string(),
                weight: 0.5,
            },
            BlendComponent {
                path: ckpt_b.display().to_string(),
                weight: 0.5,
            },
        ])
        .unwrap();
    assert_eq!(s50.kind, "blend");
    assert_eq!(s50.overlaid_tensors, 2);
    assert!(s50.delta_frobenius_norm > 0.0);
    let blend_ld = sess
        .logit_diff(
            "alpha beta",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert_eq!(blend_ld.logit_diff.to_bits(), ref_ld.logit_diff.to_bits());

    // Zero-weight blend restores exact Base (0 overlaid tensors) using cached RAM overlay bank!
    let s0 = sess
        .blend_overlays(&[
            BlendComponent {
                path: ckpt_a.display().to_string(),
                weight: 0.0,
            },
            BlendComponent {
                path: ckpt_b.display().to_string(),
                weight: 0.0,
            },
        ])
        .unwrap();
    assert_eq!(s0.overlaid_tensors, 0);
}

#[test]
fn export_overlay_safetensors_roundtrips_mutated_overlay_bit_for_bit() {
    use larql_lql::operations::OverlayTargetSpec;

    let dir = tempfile::tempdir().unwrap();
    let base_ckpt = dir.path().join("base");
    let cand_ckpt = dir.path().join("cand");
    let exported_ckpt = dir.path().join("exported");
    std::fs::create_dir_all(&base_ckpt).unwrap();
    std::fs::create_dir_all(&cand_ckpt).unwrap();
    write_lfm3_config_and_tok(&base_ckpt);
    write_lfm3_config_and_tok(&cand_ckpt);

    let base_w = write_lfm3_shard(&base_ckpt, None, None);
    let mod_w2: Vec<f32> = base_w.w2_l1.iter().map(|&v| v + 0.08).collect();
    let mod_o: Vec<f32> = base_w.o_proj_l1.iter().map(|&v| v - 0.06).collect();
    write_lfm3_shard(&cand_ckpt, Some(&mod_w2), Some(&mod_o));

    let base_vindex = dir.path().join("base.vindex3");
    encode_checkpoint(&base_ckpt, &base_vindex).unwrap();

    // Mount overlay -> surgically scale head 0 in RAM -> export verified safetensors!
    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&base_vindex))).unwrap())
        .unwrap();
    sess.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&cand_ckpt))).unwrap())
        .unwrap();
    sess.scale_delta(
        &[OverlayTargetSpec {
            layer: Some(1),
            head: Some(0),
            ..Default::default()
        }],
        0.5,
    )
    .unwrap();
    let edited_ld = sess
        .logit_diff(
            "alpha beta",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();

    let report = sess
        .export_safetensors(
            &exported_ckpt.display().to_string(),
            Some(&base_ckpt.display().to_string()),
        )
        .unwrap();
    assert!(report.verified);
    assert_eq!(report.live_overridden_tensors, 2);
    assert!(exported_ckpt.join("config.json").is_file());
    assert!(exported_ckpt.join("model.safetensors").is_file());

    // Mounting the exported checkpoint fresh must reproduce the exact edited logits bit-for-bit!
    let mut check_sess = Session::new();
    check_sess
        .execute(&parse(&format!(r#"USE "{}";"#, q(&base_vindex))).unwrap())
        .unwrap();
    check_sess
        .execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&exported_ckpt))).unwrap())
        .unwrap();
    let reloaded_ld = check_sess
        .logit_diff(
            "alpha beta",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert_eq!(
        reloaded_ld.logit_diff.to_bits(),
        edited_ld.logit_diff.to_bits()
    );
}

#[test]
fn overlay_interference_project_orthogonal_and_graft_work_in_ram() {
    use larql_lql::operations::{OrthogonalGranularity, OverlayTargetSpec};

    let dir = tempfile::tempdir().unwrap();
    let base_ckpt = dir.path().join("base");
    let ckpt_a = dir.path().join("ckpt_a");
    let ckpt_b = dir.path().join("ckpt_b");
    let ckpt_expected_graft = dir.path().join("ckpt_expected_graft");
    for d in [&base_ckpt, &ckpt_a, &ckpt_b, &ckpt_expected_graft] {
        std::fs::create_dir_all(d).unwrap();
        write_lfm3_config_and_tok(d);
    }

    let base_w = write_lfm3_shard(&base_ckpt, None, None);
    let cols = Q_HEADS * HEAD_DIM;

    // A modifies head 0 (+0.20) and head 1 (+0.10) of L1.o_proj.
    // B modifies head 0 (-0.20 -> destructive cosine -1.0!) and head 2 (+0.25 -> orthogonal!).
    let mut o_a = base_w.o_proj_l1.clone();
    let mut o_b = base_w.o_proj_l1.clone();
    let mut o_graft = base_w.o_proj_l1.clone();
    for r in 0..HIDDEN {
        for k in 0..HEAD_DIM {
            // Head 0: opposite signs between A and B -> destructive collision!
            o_a[r * cols + k] += 0.20;
            o_b[r * cols + k] -= 0.20;
            // Head 1: A only
            o_a[r * cols + HEAD_DIM + k] += 0.10;
            // Head 2: B only (orthogonal to A)
            o_b[r * cols + 2 * HEAD_DIM + k] += 0.25;

            // Expected graft of B's head 2 onto A: keeps A's heads 0 & 1 and adds B's head 2!
            o_graft[r * cols + k] += 0.20;
            o_graft[r * cols + HEAD_DIM + k] += 0.10;
            o_graft[r * cols + 2 * HEAD_DIM + k] += 0.25;
        }
    }
    write_lfm3_shard(&ckpt_a, None, Some(&o_a));
    write_lfm3_shard(&ckpt_b, None, Some(&o_b));
    write_lfm3_shard(&ckpt_expected_graft, None, Some(&o_graft));

    let base_vindex = dir.path().join("base.vindex3");
    encode_checkpoint(&base_ckpt, &base_vindex).unwrap();

    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&base_vindex))).unwrap())
        .unwrap();

    // 1. Interference analysis must flag L1.H0 as destructive (~ -1.0) and L1.H2 as non-colliding!
    let rep = sess
        .overlay_interference(
            &ckpt_a.display().to_string(),
            &ckpt_b.display().to_string(),
            16,
        )
        .unwrap();
    assert_eq!(rep.destructive_heads, 1);
    let h0 = rep
        .head_interference
        .iter()
        .find(|h| h.layer == 1 && h.head == 0 && h.matrix == "o_proj")
        .expect("head 0 interference");
    assert_eq!(h0.classification, "destructive");
    assert!(
        h0.cosine < -0.95,
        "expected cosine ~ -1.0, got {}",
        h0.cosine
    );
    assert!(
        rep.non_colliding_b_heads
            .get(&1)
            .is_some_and(|hs| hs.contains(&2) && !hs.contains(&0)),
        "head 2 should be safe to graft, head 0 should be excluded: {:?}",
        rep.non_colliding_b_heads
    );

    // 2. Head-level orthogonal merge (B ⊥ A, add_protected = true) zeroes B's colliding head 0
    //    component while preserving A's heads 0 & 1 AND B's orthogonal head 2!
    let orth_sum = sess
        .project_orthogonal(
            &ckpt_b.display().to_string(),
            &ckpt_a.display().to_string(),
            1.0,
            OrthogonalGranularity::Head,
            false,
            true,
        )
        .unwrap();
    assert_eq!(orth_sum.overlaid_tensors, 1);
    let orth_ld = sess
        .logit_diff(
            "alpha beta",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();

    // 3. Explicit head graft of B's head 2 onto A must match expected_graft bit-for-bit
    //    (and match the orthogonal merge because head 0 collision projected to exact 0)!
    sess.graft_overlay(
        &ckpt_a.display().to_string(),
        &ckpt_b.display().to_string(),
        &[OverlayTargetSpec {
            layer: Some(1),
            head: Some(2),
            matrix: Some("o_proj".into()),
            ..Default::default()
        }],
        1.0,
    )
    .unwrap();
    let graft_ld = sess
        .logit_diff(
            "alpha beta",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();

    sess.execute(
        &parse(&format!(
            r#"OVERLAY SAFETENSORS "{}";"#,
            q(&ckpt_expected_graft)
        ))
        .unwrap(),
    )
    .unwrap();
    let expected_ld = sess
        .logit_diff(
            "alpha beta",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert_eq!(
        graft_ld.logit_diff.to_bits(),
        expected_ld.logit_diff.to_bits()
    );
    assert!(
        (orth_ld.logit_diff - expected_ld.logit_diff).abs() < 1e-4,
        "head-orthogonal merge {} should match non-colliding graft {}",
        orth_ld.logit_diff,
        expected_ld.logit_diff
    );
}

#[test]
fn superposition_audit_certifies_weight_activation_additivity_and_flips() {
    use larql_lql::operations::{AuditProbeSpec, AuditTraceSpec};

    let dir = tempfile::tempdir().unwrap();
    let base_ckpt = dir.path().join("base");
    let ckpt_a = dir.path().join("ckpt_a");
    let ckpt_b = dir.path().join("ckpt_b");
    let ckpt_sum = dir.path().join("ckpt_sum");
    for d in [&base_ckpt, &ckpt_a, &ckpt_b, &ckpt_sum] {
        std::fs::create_dir_all(d).unwrap();
        write_lfm3_config_and_tok(d);
    }

    let base_w = write_lfm3_shard(&base_ckpt, None, None);
    let cols = Q_HEADS * HEAD_DIM;

    // Disjoint heads on L1.o_proj: A edits head 0, B edits head 2 -> exact weight cosine == 0.0!
    let mut o_a = base_w.o_proj_l1.clone();
    let mut o_b = base_w.o_proj_l1.clone();
    let mut o_sum = base_w.o_proj_l1.clone();
    for r in 0..HIDDEN {
        for k in 0..HEAD_DIM {
            o_a[r * cols + k] += 0.05;
            o_b[r * cols + 2 * HEAD_DIM + k] -= 0.04;
            o_sum[r * cols + k] += 0.05;
            o_sum[r * cols + 2 * HEAD_DIM + k] -= 0.04;
        }
    }
    write_lfm3_shard(&ckpt_a, None, Some(&o_a));
    write_lfm3_shard(&ckpt_b, None, Some(&o_b));
    write_lfm3_shard(&ckpt_sum, None, Some(&o_sum));

    let base_vindex = dir.path().join("base.vindex3");
    encode_checkpoint(&base_ckpt, &base_vindex).unwrap();

    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&base_vindex))).unwrap())
        .unwrap();

    let probes = vec![AuditProbeSpec {
        id: "P1".into(),
        prompt: "alpha beta gamma".into(),
        target_a: DlaTarget::Text("gamma".into()),
        target_b: DlaTarget::Text("alpha".into()),
    }];
    let traces = vec![AuditTraceSpec {
        id: "T1".into(),
        prompt: "alpha beta gamma".into(),
        start_pos: None,
        end_pos: None,
    }];

    let rep = sess
        .superposition_audit(
            &ckpt_a.display().to_string(),
            &ckpt_b.display().to_string(),
            &probes,
            &traces,
            0.25,
            10,
        )
        .unwrap();

    // Weight cosine on disjoint head slices must be exact 0.0!
    assert!(
        rep.weight_cosine.cosine.abs() < 1e-6,
        "disjoint head edits should have 0 weight cosine, got {}",
        rep.weight_cosine.cosine
    );
    assert_eq!(rep.resume_layer, Some(1));
    assert_eq!(rep.probes.len(), 1);
    assert_eq!(rep.traces.len(), 1);
    assert!(rep.rel_perturbation_sum > 0.0);
    assert!(rep.total_positions_checked >= 3);

    // Cross-check `sum_logit_diff` matches explicit `ckpt_sum` overlay bit-for-bit!
    sess.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ckpt_sum))).unwrap())
        .unwrap();
    let explicit_sum = sess
        .logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert!(
        (rep.probes[0].sum_logit_diff - explicit_sum.logit_diff).abs() < 1e-4,
        "superposition sum {} should match explicit sum {}",
        rep.probes[0].sum_logit_diff,
        explicit_sum.logit_diff
    );
    let expected_err = (rep.probes[0].sum_logit_diff - rep.probes[0].predicted_sum).abs();
    assert!((rep.probes[0].additivity_error - expected_err).abs() < 1e-6);
}

#[test]
fn nullspace_project_overlay_suppresses_protected_output_and_exports_safetensors() {
    use larql_lql::operations::NullspaceProjectOptions;

    let dir = tempfile::tempdir().unwrap();
    let base_ckpt = dir.path().join("base");
    let cand_ckpt = dir.path().join("cand");
    let proj_file = dir.path().join("projectors.safetensors");
    for d in [&base_ckpt, &cand_ckpt] {
        std::fs::create_dir_all(d).unwrap();
        write_lfm3_config_and_tok(d);
    }

    let base_w = write_lfm3_shard(&base_ckpt, None, None);
    let mod_w2: Vec<f32> = base_w.w2_l1.iter().map(|&v| v + 0.12).collect();
    let mod_o: Vec<f32> = base_w.o_proj_l1.iter().map(|&v| v - 0.15).collect();
    write_lfm3_shard(&cand_ckpt, Some(&mod_w2), Some(&mod_o));

    let base_vindex = dir.path().join("base.vindex3");
    encode_checkpoint(&base_ckpt, &base_vindex).unwrap();

    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&base_vindex))).unwrap())
        .unwrap();
    sess.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&cand_ckpt))).unwrap())
        .unwrap();

    // Measure protected drift BEFORE nullspace projection.
    let diff_before = sess
        .diff_logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();

    // Project both `o_proj` and `w2` at L1 into the nullspace of the protected trace (small rel_lam)
    // AND export the exact `[d, d]` F32 projectors to `.safetensors`!
    let rep = sess
        .nullspace_project_overlay(&NullspaceProjectOptions {
            protected_traces: vec!["alpha beta gamma".into()],
            token_weights: Vec::new(),
            layers: Some(vec![1]),
            modules: vec!["o_proj".into(), "w2".into()],
            rel_lam: 1e-3,
            zero_ballast: true,
            apply_to_overlay: true,
            projector_out: Some(proj_file.display().to_string()),
        })
        .unwrap();

    assert!(rep.applied);
    assert_eq!(rep.max_ballast_drift, 0.0);
    assert_eq!(rep.modules.len(), 2);
    for m in &rep.modules {
        assert!(
            m.suppression_ratio < 0.05,
            "expected >95% protected output suppression on {}, got ratio {}",
            m.module,
            m.suppression_ratio
        );
    }

    // Verify protected logit-diff drift shrank dramatically!
    let diff_after = sess
        .diff_logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert!(
        diff_after.delta_logit_diff.abs() < diff_before.delta_logit_diff.abs() * 0.15,
        "expected sharp protected drift drop: before={}, after={}",
        diff_before.delta_logit_diff,
        diff_after.delta_logit_diff
    );

    // Verify exported `.safetensors` header contains exact `[d, d]` F32 projector tensors!
    let raw = std::fs::read(&proj_file).unwrap();
    assert!(raw.len() > 8);
    let hlen = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
    let hdr: serde_json::Value = serde_json::from_slice(&raw[8..8 + hlen]).unwrap();
    assert_eq!(
        hdr["__metadata__"]["schema"],
        "larql-nullspace-projector/v1"
    );
    assert_eq!(hdr["layers.1.o_proj.projector"]["dtype"], "F32");
    assert_eq!(
        hdr["layers.1.o_proj.projector"]["shape"],
        serde_json::json!([Q_HEADS * HEAD_DIM, Q_HEADS * HEAD_DIM])
    );
    assert_eq!(
        hdr["layers.1.w2.projector"]["shape"],
        serde_json::json!([INTERMEDIATE, INTERMEDIATE])
    );
}

#[test]
fn export_overlay_delta_and_apply_overlay_delta_roundtrip_bit_identically() {
    use larql_lql::operations::OverlayTargetSpec;

    let dir = tempfile::tempdir().unwrap();
    let base_ckpt = dir.path().join("base");
    let ref_ckpt = dir.path().join("ref_champ");
    let delta_file = dir.path().join("strike.delta.safetensors");
    let applied_ckpt = dir.path().join("applied_out");
    for d in [&base_ckpt, &ref_ckpt] {
        std::fs::create_dir_all(d).unwrap();
        write_lfm3_config_and_tok(d);
    }
    std::fs::write(ref_ckpt.join("modeling_custom.py"), "# custom\n").unwrap();

    let base_w = write_lfm3_shard(&base_ckpt, None, None);
    let mod_w2: Vec<f32> = base_w.w2_l1.iter().map(|&v| v + 0.08).collect();
    let mod_o: Vec<f32> = base_w.o_proj_l1.iter().map(|&v| v - 0.06).collect();
    write_lfm3_shard(&ref_ckpt, Some(&mod_w2), Some(&mod_o));

    let base_vindex = dir.path().join("base.vindex3");
    encode_checkpoint(&base_ckpt, &base_vindex).unwrap();

    // Mount `ref_ckpt` as BOTH reference and candidate, then mutate ONLY head 0 of `L1.o_proj`.
    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&base_vindex))).unwrap())
        .unwrap();
    sess.set_ref_overlay(&ref_ckpt.display().to_string())
        .unwrap();
    sess.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ref_ckpt))).unwrap())
        .unwrap();
    sess.scale_delta(
        &[OverlayTargetSpec {
            layer: Some(1),
            head: Some(0),
            ..Default::default()
        }],
        0.5,
    )
    .unwrap();
    let expected_ld = sess
        .logit_diff(
            "alpha beta",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();

    // Sparse delta vs `ref_ckpt` must export ONLY the 1 modified tensor (`L1.o_proj`), NOT `w2`!
    let exp = sess
        .export_overlay_delta(&delta_file.display().to_string(), true)
        .unwrap();
    assert!(exp.diffed_against_ref);
    assert_eq!(
        exp.tensor_count, 1,
        "only L1.o_proj changed relative to ref_ckpt, got {:?}",
        exp.tensors
    );
    assert!(delta_file.is_file());

    // Apply sparse delta onto `ref_ckpt` -> must copy `modeling_custom.py` & match logits bit-for-bit!
    let app = sess
        .apply_overlay_delta(
            &ref_ckpt.display().to_string(),
            &delta_file.display().to_string(),
            &applied_ckpt.display().to_string(),
            true,
        )
        .unwrap();
    assert_eq!(app.tensors_replaced, 1);
    assert!(applied_ckpt.join("modeling_custom.py").is_file());

    let mut check = Session::new();
    check
        .execute(&parse(&format!(r#"USE "{}";"#, q(&base_vindex))).unwrap())
        .unwrap();
    check
        .execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&applied_ckpt))).unwrap())
        .unwrap();
    let reloaded_ld = check
        .logit_diff(
            "alpha beta",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert_eq!(
        reloaded_ld.logit_diff.to_bits(),
        expected_ld.logit_diff.to_bits()
    );
}
