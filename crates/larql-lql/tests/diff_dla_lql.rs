//! Integration tests for native `DIFF DLA` (comparing active overlay / soft prompt against
//! the untouched bound Base container in one hot session).

use std::path::Path;

use larql_lql::operations::{npy_file_bytes, CaptureLayers, DlaTarget, NpyDescr};
use larql_lql::{parse, run_batch_structured_json_in as run_batch_json_in, Session, Statement};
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

fn build_lfm3_fixture() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let ckpt = dir.path().join("ckpt");
    std::fs::create_dir_all(&ckpt).unwrap();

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
            &format!("{p}.feed_forward.w3.weight"),
            &[INTERMEDIATE, HIDDEN],
            &lcg_values(INTERMEDIATE * HIDDEN, seed + 12),
        );
        push_bf16(
            &mut shard,
            &format!("{p}.feed_forward.w2.weight"),
            &[HIDDEN, INTERMEDIATE],
            &lcg_values(HIDDEN * INTERMEDIATE, seed + 13),
        );
    }
    shard.write(&ckpt);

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

    let vindex = dir.path().join("base.vindex3");
    encode_checkpoint(&ckpt, &vindex).unwrap();
    (dir, vindex)
}

#[test]
fn parses_diff_dla_and_computes_exact_deltas_against_base() {
    let stmt = parse(
        r#"DIFF DLA "alpha beta" FOR "gamma" VS ID 1 AT LAYERS (0..2) TOP 4 NEURONS TOP 2 HEADS TOP 2 CHANNELS;"#,
    )
    .unwrap();
    assert!(!stmt.writes_artifact());
    assert_eq!(stmt.verb(), "DIFF");
    assert!(matches!(stmt, Statement::DiffDla { .. }));

    let (dir, vindex) = build_lfm3_fixture();
    let sp_path = dir.path().join("sp.npy");
    let sp_vals = lcg_values(3 * HIDDEN, 333);
    let raw_f32: Vec<u8> = sp_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(
        &sp_path,
        npy_file_bytes(NpyDescr::F4, &[3, HIDDEN], &raw_f32).unwrap(),
    )
    .unwrap();

    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();

    // Unmodified session: all deltas must be exact 0.0!
    let zero_diff = sess
        .diff_dla(
            "alpha beta",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
            None,
            Some(4),
            Some(4),
            Some(4),
        )
        .unwrap();
    assert!(!zero_diff.candidate_has_weight_edits);
    assert!(!zero_diff.candidate_has_soft_prompt);
    assert_eq!(zero_diff.delta_logit_diff, 0.0);
    assert!(zero_diff.head_deltas.iter().all(|h| h.delta == 0.0));

    // Load soft prompt and run DIFF DLA through JSON batch mode!
    let batch = run_batch_json_in(
        &mut sess,
        &format!(
            r#"LOAD SOFT_PROMPT "{}"; DIFF DLA "alpha beta" FOR "gamma" VS "alpha" AT LAYERS (0..2) TOP 4 NEURONS TOP 4 HEADS TOP 4 CHANNELS;"#,
            q(&sp_path)
        ),
    );
    assert_eq!(batch.errors, 0, "{:?}", batch.results);
    let diff_entry = &batch.results[1];
    assert_eq!(diff_entry["statement"], serde_json::json!("DIFF DLA"));
    let data = &diff_entry["data"];
    assert_eq!(data["candidate_has_soft_prompt"], serde_json::json!(true));
    assert_eq!(data["candidate_has_weight_edits"], serde_json::json!(false));
    let base_ld = data["base_logit_diff"].as_f64().unwrap();
    let cand_ld = data["candidate_logit_diff"].as_f64().unwrap();
    let delta_ld = data["delta_logit_diff"].as_f64().unwrap();
    assert!((delta_ld - (cand_ld - base_ld)).abs() < 1e-5);
    assert!(delta_ld.abs() > 1e-4, "soft prompt should move logit diff");
    assert_eq!(data["head_deltas"].as_array().unwrap().len(), 4);
    assert_eq!(data["column_deltas"].as_array().unwrap().len(), 4);
    assert_eq!(data["channel_deltas"].as_array().unwrap().len(), 4);
    // Exact additive decomposition: weight_term + act_term == delta on every head, column, channel.
    for key in ["head_deltas", "column_deltas", "channel_deltas"] {
        for item in data[key].as_array().unwrap() {
            let d = item["delta"].as_f64().unwrap();
            let wt = item["weight_term"].as_f64().unwrap();
            let at = item["act_term"].as_f64().unwrap();
            assert!(
                ((wt + at) - d).abs() < 1e-4,
                "{key} decomposition mismatch: wt={wt} at={at} d={d}"
            );
        }
    }
}

#[test]
fn frozen_prefix_checkpoint_resumes_at_first_dirty_layer_bit_for_bit() {
    let (dir, vindex) = build_lfm3_fixture();

    // Build an L1-only safetensors overlay (`first_dirty_layer == 1`, L0 untouched!).
    let ov_l1_dir = dir.path().join("ov_l1");
    std::fs::create_dir_all(&ov_l1_dir).unwrap();
    let mut ov_l1 = ShardBuilder::new();
    push_bf16(
        &mut ov_l1,
        "model.layers.1.self_attn.o_proj.weight",
        &[HIDDEN, Q_HEADS * HEAD_DIM],
        &lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, 9001),
    );
    ov_l1.write(&ov_l1_dir);

    // Reference full L0->L1 forward pass on the L1-overlaid model (no resume).
    let mut ref_sess = Session::new();
    ref_sess
        .execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    ref_sess
        .execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l1_dir))).unwrap())
        .unwrap();
    let ref_ld = ref_sess
        .logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    let ref_dla_l1 = ref_sess
        .dla(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
            Some(&CaptureLayers::One(1)),
            Some(24),
            Some(4),
            None,
        )
        .unwrap();
    let ref_dla_all = ref_sess
        .dla(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
            None,
            None,
            None,
            None,
        )
        .unwrap();

    // Diff session: Base runs once and captures `h[1]`; Candidate resumes at `L1`!
    let mut diff_sess = Session::new();
    diff_sess
        .execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    diff_sess
        .execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l1_dir))).unwrap())
        .unwrap();

    let dld = diff_sess
        .diff_logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert!(!dld.base_cached);
    assert_eq!(dld.resume_layer, Some(1));
    assert_eq!(dld.candidate_logit_a.to_bits(), ref_ld.logit_a.to_bits());
    assert_eq!(dld.candidate_logit_b.to_bits(), ref_ld.logit_b.to_bits());
    assert_eq!(
        dld.candidate_logit_diff.to_bits(),
        ref_ld.logit_diff.to_bits()
    );

    // DIFF DLA AT LAYER 1 (with head & column taps) also resumes at L1 with exact parity!
    let ddla_l1 = diff_sess
        .diff_dla(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
            Some(&CaptureLayers::One(1)),
            Some(4),
            Some(4),
            None,
        )
        .unwrap();
    assert_eq!(ddla_l1.resume_layer, Some(1));
    assert_eq!(
        ddla_l1.candidate_logit_diff.to_bits(),
        ref_dla_l1.exact_logit_diff.to_bits()
    );
    assert!(
        (ddla_l1.layer_deltas[0].candidate_layer_dla - ref_dla_l1.layers[0].layer_dla).abs() < 1e-5
    );
    assert_eq!(ddla_l1.head_deltas.len(), 4);
    assert_eq!(ddla_l1.column_deltas.len(), 4);
    // Only L1 `o_proj` was edited: L1 attention `head_out` is bit-identical to Base, so 100% of
    // every L1 head delta must appear in `weight_term` with `act_term == 0`!
    assert!(
        ddla_l1
            .head_deltas
            .iter()
            .any(|h| h.weight_term.abs() > 1e-4),
        "o_proj edit should produce non-zero head weight_term"
    );
    for h in &ddla_l1.head_deltas {
        assert!(
            h.act_term.abs() < 1e-5,
            "L1 o_proj-only edit must have zero head act_term, got {:?}",
            h
        );
        assert!(((h.weight_term + h.act_term) - h.delta).abs() < 1e-5);
    }
    for c in &ddla_l1.column_deltas {
        assert!(((c.weight_term + c.act_term) - c.delta).abs() < 1e-5);
    }

    // Full-stack layer-only DIFF DLA (layers 0..2) ALSO resumes at L1 using saved prefix planes!
    let ddla_all = diff_sess
        .diff_dla(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
            None,
            None,
            None,
            None,
        )
        .unwrap();
    assert_eq!(ddla_all.resume_layer, Some(1));
    assert_eq!(ddla_all.layer_deltas.len(), 2);
    for (row, ref_row) in ddla_all.layer_deltas.iter().zip(ref_dla_all.layers.iter()) {
        assert!((row.candidate_operator_dla - ref_row.operator_dla).abs() < 1e-5);
        assert!((row.candidate_ffn_dla - ref_row.ffn_dla).abs() < 1e-5);
    }

    // Now swap to an L0-dirty overlay (`first_dirty_layer == 0`) — must fail closed (no resume!).
    let ov_l0_dir = dir.path().join("ov_l0");
    std::fs::create_dir_all(&ov_l0_dir).unwrap();
    let mut ov_l0 = ShardBuilder::new();
    push_bf16(
        &mut ov_l0,
        "model.layers.0.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &lcg_values(HIDDEN * INTERMEDIATE, 7777),
    );
    ov_l0.write(&ov_l0_dir);
    diff_sess
        .execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l0_dir))).unwrap())
        .unwrap();
    let dld_l0 = diff_sess
        .diff_logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert!(dld_l0.base_cached);
    assert_eq!(dld_l0.resume_layer, None);
}

#[test]
fn disk_base_cache_persists_hidden_dla_and_layer_checkpoints_across_sessions() {
    let (dir, vindex) = build_lfm3_fixture();
    let cache_dir = dir.path().join("base_cache");

    let ov_l1_dir = dir.path().join("ov_l1");
    std::fs::create_dir_all(&ov_l1_dir).unwrap();
    let mut ov_l1 = ShardBuilder::new();
    push_bf16(
        &mut ov_l1,
        "model.layers.1.self_attn.o_proj.weight",
        &[HIDDEN, Q_HEADS * HEAD_DIM],
        &lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, 4242),
    );
    ov_l1.write(&ov_l1_dir);

    // Session 1: populates the disk Base cache (hidden, DLA report, and L1 layer checkpoint).
    let mut s1 = Session::new();
    s1.set_base_cache_dir(Some(cache_dir.clone()));
    s1.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    s1.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l1_dir))).unwrap())
        .unwrap();
    let r1_ld = s1
        .diff_logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert!(!r1_ld.base_cached);
    assert_eq!(r1_ld.resume_layer, Some(1));
    let r1_dla = s1
        .diff_dla(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
            Some(&CaptureLayers::One(1)),
            Some(4),
            Some(4),
            None,
        )
        .unwrap();
    assert!(!r1_dla.base_cached);
    assert_eq!(r1_dla.resume_layer, Some(1));

    // Session 2 (fresh process/session):
    // - Same overlay `ov_l1` hits overlay-keyed disk cache for BOTH Base and Candidate (`candidate_cached == true`)!
    // - A second unseen L1 overlay `ov_l1_b` hits Base disk cache AND resumes from Base L1 checkpoint!
    let mut s2 = Session::new();
    s2.set_base_cache_dir(Some(cache_dir.clone()));
    s2.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    s2.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l1_dir))).unwrap())
        .unwrap();
    let r2_ld = s2
        .diff_logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert!(r2_ld.base_cached, "expected disk base_hidden hit");
    assert!(
        r2_ld.candidate_cached,
        "expected overlay-keyed candidate_cached hit"
    );
    assert_eq!(
        r2_ld.base_logit_diff.to_bits(),
        r1_ld.base_logit_diff.to_bits()
    );
    assert_eq!(
        r2_ld.candidate_logit_diff.to_bits(),
        r1_ld.candidate_logit_diff.to_bits()
    );

    let r2_dla = s2
        .diff_dla(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
            Some(&CaptureLayers::One(1)),
            Some(4),
            Some(4),
            None,
        )
        .unwrap();
    assert!(r2_dla.base_cached, "expected disk base_dla hit");
    assert!(
        r2_dla.candidate_cached,
        "expected overlay-keyed candidate DLA hit"
    );
    assert_eq!(
        r2_dla.base_logit_diff.to_bits(),
        r1_dla.base_logit_diff.to_bits()
    );
    assert_eq!(
        r2_dla.candidate_logit_diff.to_bits(),
        r1_dla.candidate_logit_diff.to_bits()
    );
    assert_eq!(r2_dla.head_deltas, r1_dla.head_deltas);
    assert_eq!(r2_dla.column_deltas, r1_dla.column_deltas);

    // Unseen L1 overlay `ov_l1_b` in Session 2 misses candidate cache and resumes at L1 from disk!
    let ov_l1_b_dir = dir.path().join("ov_l1_b");
    std::fs::create_dir_all(&ov_l1_b_dir).unwrap();
    let mut ov_l1_b = ShardBuilder::new();
    push_bf16(
        &mut ov_l1_b,
        "model.layers.1.self_attn.o_proj.weight",
        &[HIDDEN, Q_HEADS * HEAD_DIM],
        &lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, 4343),
    );
    ov_l1_b.write(&ov_l1_b_dir);
    s2.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l1_b_dir))).unwrap())
        .unwrap();
    let r2_b = s2
        .diff_logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert!(r2_b.base_cached);
    assert!(!r2_b.candidate_cached);
    assert_eq!(
        r2_b.resume_layer,
        Some(1),
        "expected disk L1 resume hit for new overlay"
    );

    // Session 3 with a different RepresentationSource must NOT collide with Stored entries.
    let mut s3 = Session::new();
    s3.set_representation_source(larql_lql::RepresentationSource::Auto);
    s3.set_base_cache_dir(Some(cache_dir));
    s3.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    s3.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l1_dir))).unwrap())
        .unwrap();
    let r3_ld = s3
        .diff_logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert!(
        !r3_ld.base_cached,
        "Auto rep source must not reuse Stored disk cache"
    );
}

#[test]
fn in_memory_restore_from_base_scale_delta_and_reset_patches_work_with_exact_parity() {
    use larql_lql::operations::OverlayTargetSpec;

    let (dir, vindex) = build_lfm3_fixture();
    let ov_dir = dir.path().join("ov_both");
    std::fs::create_dir_all(&ov_dir).unwrap();
    let mut ov = ShardBuilder::new();
    push_bf16(
        &mut ov,
        "model.layers.0.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &lcg_values(HIDDEN * INTERMEDIATE, 8100),
    );
    push_bf16(
        &mut ov,
        "model.layers.1.self_attn.o_proj.weight",
        &[HIDDEN, Q_HEADS * HEAD_DIM],
        &lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, 8200),
    );
    ov.write(&ov_dir);

    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    sess.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_dir))).unwrap())
        .unwrap();

    // Baseline mounted overlay (both L0 and L1 dirty -> resume_layer == None).
    let orig = sess
        .diff_logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert_eq!(orig.resume_layer, None);
    assert!(orig.delta_logit_diff.abs() > 1e-4);

    // 1. Restore L0 completely -> L0 tensor removed from overlay view!
    let m0 = sess
        .restore_from_base(&[OverlayTargetSpec {
            layer: Some(0),
            ..Default::default()
        }])
        .unwrap();
    assert_eq!(m0.tensors_modified, 1);
    assert_eq!(m0.tensors_restored_to_base, 1);
    assert_eq!(m0.overlaid_tensors_remaining, 1);

    let after_l0_restore = sess
        .diff_logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert!(after_l0_restore.base_cached);
    assert_ne!(
        after_l0_restore.candidate_logit_diff.to_bits(),
        orig.candidate_logit_diff.to_bits()
    );

    // 2. Scale L1 heads [0, 1] to 0.5 of overlay delta -> distinct intermediate logit diff!
    let m_half = sess
        .scale_delta(
            &[OverlayTargetSpec {
                layer: Some(1),
                heads: Some(vec![0, 1]),
                ..Default::default()
            }],
            0.5,
        )
        .unwrap();
    assert_eq!(m_half.tensors_modified, 1);
    assert_eq!(m_half.tensors_restored_to_base, 0);
    let after_half = sess
        .diff_logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert_ne!(
        after_half.candidate_logit_diff.to_bits(),
        after_l0_restore.candidate_logit_diff.to_bits()
    );

    // 3. Restore ALL 4 heads of L1.o_proj -> overlay now byte-identical to Base (0 remaining)!
    let m_all = sess
        .restore_from_base(&[OverlayTargetSpec {
            layer: Some(1),
            heads: Some(vec![0, 1, 2, 3]),
            ..Default::default()
        }])
        .unwrap();
    assert_eq!(m_all.tensors_restored_to_base, 1);
    assert_eq!(m_all.overlaid_tensors_remaining, 0);
    let at_base = sess
        .diff_logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert_eq!(at_base.delta_logit_diff, 0.0);
    assert_eq!(
        at_base.candidate_logit_diff.to_bits(),
        orig.base_logit_diff.to_bits()
    );

    // 4. reset_patches() restores exact mount-time overlay bit-for-bit!
    assert!(sess.reset_patches().unwrap());
    assert!(!sess.reset_patches().unwrap());
    let after_reset = sess
        .diff_logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert!(after_reset.base_cached);
    assert_eq!(
        after_reset.candidate_logit_diff.to_bits(),
        orig.candidate_logit_diff.to_bits()
    );
}

#[test]
fn diff_dla_populates_base_hidden_and_sibling_prefix_prompts_persist_layer_checkpoints() {
    let (dir, vindex) = build_lfm3_fixture();
    let cache_dir = dir.path().join("base_cache_polish");

    let ov_l1_dir = dir.path().join("ov_l1");
    std::fs::create_dir_all(&ov_l1_dir).unwrap();
    let mut ov_l1 = ShardBuilder::new();
    push_bf16(
        &mut ov_l1,
        "model.layers.1.self_attn.o_proj.weight",
        &[HIDDEN, Q_HEADS * HEAD_DIM],
        &lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, 6161),
    );
    ov_l1.write(&ov_l1_dir);

    // Reference full L0->L1 forward pass on the sibling prompt (no resume).
    let mut ref_sess = Session::new();
    ref_sess
        .execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    ref_sess
        .execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l1_dir))).unwrap())
        .unwrap();
    let ref_sib = ref_sess
        .logit_diff(
            "alpha beta tok4",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();

    // Session 1:
    //  (a) Run `diff_dla` ONLY on "alpha beta gamma" (must ALSO persist base hidden for diff_logit_diff!)
    //  (b) Run `diff_logit_diff` on sibling "alpha beta tok4" (hits in-RAM KV prefix "alpha beta"
    //      from (a), and must stitch + persist L1 layer checkpoint via causal prefix lookup!).
    let mut s1 = Session::new();
    s1.set_base_cache_dir(Some(cache_dir.clone()));
    s1.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    s1.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l1_dir))).unwrap())
        .unwrap();
    let dla_a = s1
        .diff_dla(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
            Some(&CaptureLayers::One(1)),
            Some(4),
            Some(4),
            None,
        )
        .unwrap();
    assert!(!dla_a.base_cached);
    assert_eq!(dla_a.resume_layer, Some(1));

    let sib_1 = s1
        .diff_logit_diff(
            "alpha beta tok4",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert!(!sib_1.base_cached);
    assert_eq!(
        sib_1.resume_layer,
        Some(1),
        "sibling prompt sharing a prefix with earlier probe must stitch and resume at L1"
    );
    assert_eq!(
        sib_1.candidate_logit_diff.to_bits(),
        ref_sib.logit_diff.to_bits()
    );

    // Session 2 (brand new session hitting --base-cache):
    //  (a) `diff_logit_diff` on "alpha beta gamma" must get `base_cached = true` from `diff_dla`!
    //  (b) `diff_logit_diff` on sibling "alpha beta tok4" must get `base_cached = true` AND `resume_layer = Some(1)`!
    let mut s2 = Session::new();
    s2.set_base_cache_dir(Some(cache_dir));
    s2.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    s2.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l1_dir))).unwrap())
        .unwrap();

    let ld_from_dla = s2
        .diff_logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert!(
        ld_from_dla.base_cached,
        "diff_dla must populate base_hidden so subsequent diff_logit_diff hits cache"
    );
    assert!(
        ld_from_dla.candidate_cached,
        "diff_dla must also populate overlay-keyed candidate hidden cache"
    );
    assert!((ld_from_dla.base_logit_diff - dla_a.base_logit_diff).abs() < 1e-5);

    let sib_2 = s2
        .diff_logit_diff(
            "alpha beta tok4",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert!(sib_2.base_cached);
    assert!(sib_2.candidate_cached);
    assert_eq!(
        sib_2.candidate_logit_diff.to_bits(),
        ref_sib.logit_diff.to_bits()
    );
}

#[test]
fn set_ref_overlay_computes_exact_cand_vs_ref_diff_dla_and_resumes_from_ref_layer() {
    let (dir, vindex) = build_lfm3_fixture();
    // Both Ref and Cand share identical L0 modification, but differ ONLY on L1 o_proj!
    let shared_l0_w2 = lcg_values(HIDDEN * INTERMEDIATE, 7100);

    let ref_dir = dir.path().join("ref_ov");
    let cand_dir = dir.path().join("cand_ov");
    std::fs::create_dir_all(&ref_dir).unwrap();
    std::fs::create_dir_all(&cand_dir).unwrap();

    let mut ref_shard = ShardBuilder::new();
    push_bf16(
        &mut ref_shard,
        "model.layers.0.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &shared_l0_w2,
    );
    push_bf16(
        &mut ref_shard,
        "model.layers.1.self_attn.o_proj.weight",
        &[HIDDEN, Q_HEADS * HEAD_DIM],
        &lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, 7200),
    );
    ref_shard.write(&ref_dir);

    let mut cand_shard = ShardBuilder::new();
    push_bf16(
        &mut cand_shard,
        "model.layers.0.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &shared_l0_w2,
    );
    push_bf16(
        &mut cand_shard,
        "model.layers.1.self_attn.o_proj.weight",
        &[HIDDEN, Q_HEADS * HEAD_DIM],
        &lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, 7300),
    );
    cand_shard.write(&cand_dir);

    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();

    // Measure Ref directly for ground truth.
    sess.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ref_dir))).unwrap())
        .unwrap();
    let ref_only_ld = sess
        .logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();

    // Mount Ref as reference baseline and Cand as active candidate!
    sess.set_ref_overlay(&q(&ref_dir)).unwrap();
    sess.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&cand_dir))).unwrap())
        .unwrap();

    // DIFF DLA Cand vs Ref: L0 is identical between Ref and Cand, so resume_layer == Some(1)
    // and L1 head act_term == 0.0 (only L1 o_proj differs between Ref and Cand)!
    let ddla = sess
        .diff_dla(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
            Some(&CaptureLayers::One(1)),
            Some(4),
            Some(4),
            None,
        )
        .unwrap();
    assert!(ddla.ref_source.is_some());
    assert_eq!(ddla.resume_layer, Some(1));
    assert!((ddla.base_logit_diff - ref_only_ld.logit_diff).abs() < 1e-4);
    assert!(ddla.head_deltas.iter().any(|h| h.weight_term.abs() > 1e-4));
    for h in &ddla.head_deltas {
        assert!(
            h.act_term.abs() < 1e-5,
            "Cand vs Ref differs only in L1 o_proj so L1 head act_term must be ~0, got {h:?}"
        );
    }

    // DIFF LOGIT DIFF Cand vs Ref must hit both Ref and Cand caches populated by DIFF DLA!
    let dld = sess
        .diff_logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert!(dld.ref_source.is_some());
    assert!(dld.base_cached);
    assert!(dld.candidate_cached);
    assert!((dld.base_logit_diff - ref_only_ld.logit_diff).abs() < 1e-4);
    assert!((dld.delta_logit_diff - ddla.delta_logit_diff).abs() < 1e-4);

    // Clearing ref returns to Base comparisons.
    assert!(sess.clear_ref_overlay().unwrap());
    assert!(!sess.clear_ref_overlay().unwrap());
    let dld_base = sess
        .diff_logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert!(dld_base.ref_source.is_none());
}

#[test]
fn causal_sweep_localizes_layers_and_heads_with_candidate_checkpoint_resume() {
    use larql_lql::operations::{CausalGranularity, OverlayTargetSpec};

    let (dir, vindex) = build_lfm3_fixture();
    let ov_dir = dir.path().join("ov_sweep");
    std::fs::create_dir_all(&ov_dir).unwrap();
    let mut ov = ShardBuilder::new();
    push_bf16(
        &mut ov,
        "model.layers.0.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &lcg_values(HIDDEN * INTERMEDIATE, 9100),
    );
    push_bf16(
        &mut ov,
        "model.layers.1.self_attn.o_proj.weight",
        &[HIDDEN, Q_HEADS * HEAD_DIM],
        &lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, 9200),
    );
    ov.write(&ov_dir);

    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    sess.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_dir))).unwrap())
        .unwrap();

    let orig_ld = sess
        .diff_logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();

    // Layer sweep over both L0 and L1: L1 must resume at resume_layer == 1!
    let layer_sweep = sess
        .causal_sweep(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
            CausalGranularity::Layer,
            None,
            None,
            0.0,
        )
        .unwrap();
    assert_eq!(layer_sweep.units_tested, 2);
    let l1_row = layer_sweep
        .results
        .iter()
        .find(|u| u.layer == 1)
        .expect("L1 sweep row");
    assert_eq!(l1_row.resume_layer, 1);

    // Verify L1 sweep result matches manual restore_from_base(L1) bit-for-bit!
    sess.restore_from_base(&[OverlayTargetSpec {
        layer: Some(1),
        ..Default::default()
    }])
    .unwrap();
    let manual_l1 = sess
        .diff_logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert_eq!(
        l1_row.ablated_logit_diff.to_bits(),
        manual_l1.candidate_logit_diff.to_bits()
    );
    sess.reset_patches().unwrap();

    // Head sweep on L1: sweeps all 4 heads resuming directly at L1!
    let head_sweep = sess
        .causal_sweep(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
            CausalGranularity::Head,
            Some(&[1]),
            Some("o_proj"),
            0.0,
        )
        .unwrap();
    assert_eq!(head_sweep.units_tested, Q_HEADS);
    assert!(head_sweep.results.iter().all(|u| u.resume_layer == 1));
    assert!(head_sweep.results[0].effect.abs() >= head_sweep.results[1].effect.abs());

    // Session overlay must be restored cleanly after sweep!
    let after_sweep = sess
        .diff_logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert_eq!(
        after_sweep.candidate_logit_diff.to_bits(),
        orig_ld.candidate_logit_diff.to_bits()
    );
}

#[test]
fn diff_attn_reports_per_head_position_shifts_and_resumes_from_dirty_layer() {
    let (dir, vindex) = build_lfm3_fixture();
    let ov_dir = dir.path().join("ov_qproj_l1");
    std::fs::create_dir_all(&ov_dir).unwrap();
    let mut ov = ShardBuilder::new();
    push_bf16(
        &mut ov,
        "model.layers.1.self_attn.q_proj.weight",
        &[Q_HEADS * HEAD_DIM, HIDDEN],
        &lcg_values(Q_HEADS * HEAD_DIM * HIDDEN, 9555),
    );
    ov.write(&ov_dir);

    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();

    // Non-softmax layer (L0 is ShortConv in our LFM3 fixture) must fail closed.
    assert!(
        sess.diff_attn("alpha beta gamma", 0, None, None, 4)
            .is_err(),
        "diff_attn must fail closed on non-softmax ShortConv layer"
    );

    // Unmodified session has zero attention shift and distributions summing to 1.0.
    let ident = sess
        .diff_attn("alpha beta gamma", 1, Some(&[0, 2]), None, 8)
        .unwrap();
    assert_eq!(ident.heads.len(), 2);
    assert_eq!(ident.heads[0].head, 0);
    assert_eq!(ident.heads[1].head, 2);
    for hr in &ident.heads {
        assert!(hr.l1_shift.abs() < 1e-6);
        let sum_ref: f32 = hr.top_ref.iter().map(|p| p.ref_weight).sum();
        assert!(
            (sum_ref - 1.0).abs() < 1e-4,
            "expected softmax sum ~1.0, got {sum_ref}"
        );
    }

    // With L1 q_proj overlay mounted: resumes directly at L1 and detects real weight shift!
    sess.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_dir))).unwrap())
        .unwrap();
    let shifted = sess
        .diff_attn("alpha beta gamma", 1, None, Some(-1), 8)
        .unwrap();
    assert_eq!(shifted.resume_layer, Some(1));
    assert_eq!(shifted.heads.len(), Q_HEADS);
    assert_eq!(shifted.query_pos, shifted.prompt_ids.len() - 1);
    assert!(
        shifted.heads.iter().any(|h| h.l1_shift > 1e-3),
        "expected non-zero attention shift after modifying L1 q_proj"
    );
    for hr in &shifted.heads {
        assert!((hr.tv_distance - 0.5 * hr.l1_shift).abs() < 1e-6);
        let sum_ref: f32 = hr.top_ref.iter().map(|p| p.ref_weight).sum();
        let sum_cand: f32 = hr.top_candidate.iter().map(|p| p.candidate_weight).sum();
        assert!((sum_ref - 1.0).abs() < 1e-4);
        assert!((sum_cand - 1.0).abs() < 1e-4);
        for p in &hr.top_shifts {
            assert!(((p.candidate_weight - p.ref_weight) - p.delta).abs() < 1e-6);
        }
    }
}

#[test]
fn stacked_soft_prompt_on_top_of_overlay_vs_ref_overlay_diffs_cleanly() {
    let (dir, vindex) = build_lfm3_fixture();
    let champ_dir = dir.path().join("champion_ov");
    std::fs::create_dir_all(&champ_dir).unwrap();
    let mut ov = ShardBuilder::new();
    push_bf16(
        &mut ov,
        "model.layers.1.self_attn.o_proj.weight",
        &[HIDDEN, Q_HEADS * HEAD_DIM],
        &lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, 7711),
    );
    ov.write(&champ_dir);

    // Create a 2-token F32 .npy soft prompt matching HIDDEN.
    let sp_path = dir.path().join("sp2.npy");
    let sp_vals: Vec<f32> = lcg_values(2 * HIDDEN, 8822)
        .into_iter()
        .map(|v| v * 3.0)
        .collect();
    let raw_sp = bytemuck_f32_le(&sp_vals);
    let npy_bytes = larql_lql::operations::npy_file_bytes(
        larql_lql::operations::NpyDescr::F4,
        &[2, HIDDEN],
        &raw_sp,
    )
    .unwrap();
    std::fs::write(&sp_path, npy_bytes).unwrap();

    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    sess.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&champ_dir))).unwrap())
        .unwrap();

    // Baseline Champion-only logit diff.
    let champ_only = sess
        .logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();

    // Now set Champion as Ref overlay AND stack soft prompt ON TOP of Champion!
    sess.set_ref_overlay(&champ_dir.display().to_string())
        .unwrap();
    sess.load_soft_prompt(&sp_path.display().to_string())
        .unwrap();

    let stacked_ld = sess
        .diff_logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert!(stacked_ld.candidate_has_weight_edits);
    assert!(stacked_ld.candidate_has_soft_prompt);
    assert!(stacked_ld.ref_source.is_some());
    assert_eq!(
        stacked_ld.base_logit_diff.to_bits(),
        champ_only.logit_diff.to_bits()
    );
    assert!(
        stacked_ld.delta_logit_diff.abs() > 1e-4,
        "soft prompt stacked on champion must shift logit diff"
    );

    // Second call must hit candidate_cached without colliding with Champion-only cache!
    let stacked_ld2 = sess
        .diff_logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    assert!(stacked_ld2.base_cached);
    assert!(stacked_ld2.candidate_cached);
    assert_eq!(
        stacked_ld2.candidate_logit_diff.to_bits(),
        stacked_ld.candidate_logit_diff.to_bits()
    );

    // DIFF DLA on (Champion + SoftPrompt) vs Champion: weights are identical so weight_term == 0.0!
    let stacked_dla = sess
        .diff_dla(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
            Some(&CaptureLayers::One(1)),
            Some(4),
            Some(4),
            None,
        )
        .unwrap();
    assert!(stacked_dla.candidate_has_weight_edits);
    assert!(stacked_dla.candidate_has_soft_prompt);
    assert!(stacked_dla.ref_source.is_some());
    assert!(stacked_dla.delta_logit_diff.abs() > 1e-4);
    assert!((stacked_dla.base_logit_diff - champ_only.logit_diff).abs() < 1e-5);
    assert!((stacked_dla.candidate_logit_diff - stacked_ld.candidate_logit_diff).abs() < 1e-5);
    for hd in &stacked_dla.head_deltas {
        assert!(
            ((hd.weight_term + hd.act_term) - hd.delta).abs() < 1e-5,
            "weight_term + act_term must equal delta exactly"
        );
    }

    // DIFF ATTN on (Champion + SoftPrompt) vs Champion: soft_prompt_mass > 0 and l1_shift > 0!
    let stacked_attn = sess
        .diff_attn("alpha beta gamma", 1, Some(&[0]), Some(-1), 6)
        .unwrap();
    assert!(stacked_attn.ref_source.is_some());
    assert!(
        stacked_attn.heads[0].soft_prompt_mass > 1e-4,
        "expected positive attention mass on stacked soft-prompt prefix"
    );
    assert!(stacked_attn.heads[0].l1_shift > 1e-4);
}

#[test]
fn suggest_head_mask_ranks_heads_and_emits_train_freeze_and_kv_groups() {
    use larql_lql::operations::HeadMaskProbe;

    let (dir, vindex) = build_lfm3_fixture();
    let ov_dir = dir.path().join("ov_mask");
    std::fs::create_dir_all(&ov_dir).unwrap();
    let mut ov = ShardBuilder::new();
    push_bf16(
        &mut ov,
        "model.layers.1.self_attn.o_proj.weight",
        &[HIDDEN, Q_HEADS * HEAD_DIM],
        &lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, 6161),
    );
    ov.write(&ov_dir);

    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    sess.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_dir))).unwrap())
        .unwrap();

    let target_probes = vec![HeadMaskProbe {
        id: "TGT_1".into(),
        prompt: "alpha beta gamma".into(),
        target_a: DlaTarget::Text("gamma".into()),
        target_b: DlaTarget::Text("alpha".into()),
        weight: 1.0,
    }];
    let protected_probes = vec![HeadMaskProbe {
        id: "PROT_1".into(),
        prompt: "beta alpha".into(),
        target_a: DlaTarget::Text("beta".into()),
        target_b: DlaTarget::Text("gamma".into()),
        weight: 1.0,
    }];

    let rep = sess
        .suggest_head_mask(&target_probes, &protected_probes, None, 2, 0.8, 0.0, None)
        .unwrap();
    assert_eq!(rep.mode, "delta");
    assert_eq!(rep.layers_scanned, vec![1]);
    assert_eq!(rep.total_heads_scanned, Q_HEADS);
    assert_eq!(rep.head_scores.len(), Q_HEADS);
    // Train + freeze partition all Q_HEADS cleanly with zero overlap!
    let tr = &rep.train_heads[&1];
    let fr = &rep.freeze_heads[&1];
    assert_eq!(tr.len() + fr.len(), Q_HEADS);
    assert!(tr.len() <= 2);
    for h in tr {
        assert!(!fr.contains(h));
    }
    // KV groups touched must be non-empty whenever at least one head is selected.
    if !tr.is_empty() {
        assert!(!rep.train_kv_groups[&1].is_empty());
    }
    // Scores must be sorted by net_score descending.
    for w in rep.head_scores.windows(2) {
        assert!(w[0].net_score >= w[1].net_score);
    }
    // PyTorch float masks must match Q_HEADS length and export cleanly to JSON.
    assert_eq!(rep.head_weights[&1].len(), Q_HEADS);
    assert_eq!(rep.head_weights_continuous[&1].len(), Q_HEADS);
    for (h, &w) in rep.head_weights[&1].iter().enumerate() {
        assert_eq!(w == 1.0, tr.contains(&h));
        assert!(
            (0.0..=1.0).contains(&rep.head_weights_continuous[&1][h]),
            "continuous weight out of [0, 1]"
        );
    }
    let mask_json_path = dir.path().join("exported_head_mask.json");
    rep.write_pytorch_mask_json(&mask_json_path, true).unwrap();
    let parsed: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&mask_json_path).unwrap()).unwrap();
    assert_eq!(parsed["schema"], "larql-head-mask/v1");
    assert_eq!(parsed["weight_mode"], "continuous");
    assert_eq!(parsed["weights"]["1"].as_array().unwrap().len(), Q_HEADS);
}

#[test]
fn diff_seq_kl_profiles_full_sequence_kl_with_batched_lm_head_and_resume() {
    use larql_lql::operations::SeqKlTeacher;

    let (dir, vindex) = build_lfm3_fixture();
    let ov_dir = dir.path().join("ov_seq_kl");
    std::fs::create_dir_all(&ov_dir).unwrap();
    let mut ov = ShardBuilder::new();
    push_bf16(
        &mut ov,
        "model.layers.1.self_attn.o_proj.weight",
        &[HIDDEN, Q_HEADS * HEAD_DIM],
        &lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, 7373),
    );
    ov.write(&ov_dir);

    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();

    // 1. Unmodified model must have exact 0.0 KL and 1.0 top-1 agreement across all positions!
    let zero = sess
        .diff_seq_kl(
            "alpha beta gamma",
            None,
            None,
            SeqKlTeacher::Candidate,
            5,
            3,
            2,
            true,
        )
        .unwrap();
    assert_eq!(zero.positions_scored, zero.prompt_ids.len());
    assert!(zero.mean_kl.abs() < 1e-6);
    assert!(zero.max_kl.abs() < 1e-6);
    assert!((zero.top1_agreement - 1.0).abs() < 1e-6);
    assert_eq!(zero.per_token.len(), zero.positions_scored);
    assert!(!zero.buckets.is_empty());

    // 2. With L1 overlay mounted: resumes at L1, detects positive KL and valid JSD/competing tokens!
    sess.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_dir))).unwrap())
        .unwrap();
    let shifted = sess
        .diff_seq_kl(
            "alpha beta gamma",
            None,
            None,
            SeqKlTeacher::Candidate,
            3,
            4,
            2,
            true,
        )
        .unwrap();
    assert!(shifted.ref_cached);
    assert!(
        shifted.mean_kl > 1e-5,
        "expected positive KL, got {}",
        shifted.mean_kl
    );
    assert!(shifted.max_kl >= shifted.mean_kl);
    assert!(shifted.mean_jsd > 0.0 && shifted.mean_jsd <= std::f64::consts::LN_2 + 1e-5);
    assert_eq!(shifted.top_divergences.len(), 3);
    assert_eq!(shifted.top_token_diffs.len(), 3);
    assert_eq!(
        shifted.top_token_diffs[0].pos,
        shifted.top_divergences[0].pos
    );
    assert!(!shifted.top_token_diffs[0].transition.is_empty());
    assert!(shifted.top_divergences[0].kl >= shifted.top_divergences[1].kl);
    assert!(!shifted.top_divergences[0].competing.is_empty());

    // 3. Reversing teacher_side swaps kl and reverse_kl at every position while keeping ref_top1_str
    //    and cand_top1_str invariant to teacher_side!
    let flipped = sess
        .diff_seq_kl(
            "alpha beta gamma",
            None,
            None,
            SeqKlTeacher::Reference,
            3,
            4,
            2,
            true,
        )
        .unwrap();
    assert!(flipped.ref_cached);
    assert_eq!(flipped.resume_layer, Some(1));
    for (a, b) in shifted.per_token.iter().zip(&flipped.per_token) {
        assert!((a.kl - b.reverse_kl).abs() < 1e-5);
        assert!((a.reverse_kl - b.kl).abs() < 1e-5);
        assert!((a.jsd - b.jsd).abs() < 1e-5);
    }
    if let Some(m) = flipped
        .top_token_diffs
        .iter()
        .find(|d| d.pos == shifted.top_token_diffs[0].pos)
    {
        assert_eq!(m.ref_top1_str, shifted.top_token_diffs[0].ref_top1_str);
        assert_eq!(m.cand_top1_str, shifted.top_token_diffs[0].cand_top1_str);
    }
}

#[test]
fn solve_head_delta_hits_target_margin_with_zero_protected_drift_and_zero_ballast_drift() {
    use larql_lql::operations::{
        SolveHeadDeltaOptions, SolveProtectedConstraint, SolveTargetConstraint,
    };

    let (dir, vindex) = build_lfm3_fixture();
    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();

    let before_tgt = sess
        .logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    let before_prot = sess
        .logit_diff(
            "beta alpha",
            DlaTarget::Text("beta".into()),
            DlaTarget::Text("gamma".into()),
        )
        .unwrap();

    // Ask closed-form solver to shift target probe by +0.15 logits (feasible inside d=8 RMSNorm
    // sphere) while holding protected probe at exact 0.0 drift using L1 heads 0..Q_HEADS!
    let targets = vec![SolveTargetConstraint {
        id: "TGT_FIX".into(),
        prompt: "alpha beta gamma".into(),
        target_a: DlaTarget::Text("gamma".into()),
        target_b: DlaTarget::Text("alpha".into()),
        target_margin: Some(before_tgt.logit_diff + 0.15),
        max_margin: None,
        target_delta: None,
    }];
    let protected = vec![SolveProtectedConstraint {
        id: "PROT_HOLD".into(),
        prompt: "beta alpha".into(),
        target_a: DlaTarget::Text("beta".into()),
        target_b: DlaTarget::Text("gamma".into()),
    }];
    let opts = SolveHeadDeltaOptions {
        heads: (0..Q_HEADS).map(|h| (1, h)).collect(),
        ffn_columns: Vec::new(),
        ridge: 1e-4,
        protected_ridge: 1e-6,
        ffn_weight: None,
        ffn_ridge: None,
        ffn_auto_balance: false,
        max_delta_norm: None,
        max_attn_norm: None,
        max_ffn_norm: None,
        max_column_norm: None,
        steps: 3,
        tol: 0.005,
        zero_ballast: true,
        dry_run: false,
        nullspace_traces: Vec::new(),
        nullspace_token_weights: Vec::new(),
        nullspace_rel_lam: 0.02,
        nullspace_block_diagonal: false,
        ffn_diagonal_nullspace: false,
        projector_path: None,
        save_projector_path: None,
    };

    let rep = sess.solve_head_delta(&targets, &protected, &opts).unwrap();
    assert!(rep.applied);
    assert!(rep.edit_frobenius_norm > 0.0);
    assert_eq!(rep.applied_delta_norm, rep.edit_frobenius_norm);
    assert_eq!(rep.max_ballast_drift, 0.0);
    assert_eq!(rep.targets.len(), 1);
    assert_eq!(rep.targets[0].id, "TGT_FIX");
    assert!(rep.targets[0].satisfied);
    assert!((rep.targets[0].target - (before_tgt.logit_diff + 0.15)).abs() < 1e-5);
    assert_eq!(rep.protected.len(), 1);
    assert_eq!(rep.protected[0].id, "PROT_HOLD");
    assert!(rep.protected[0].delta.abs() < 0.01);
    assert!(
        rep.max_target_residual < 0.01,
        "expected tight target convergence, got residual {}",
        rep.max_target_residual
    );
    assert!(
        rep.max_protected_drift < 0.01,
        "expected near-zero protected drift, got {}",
        rep.max_protected_drift
    );

    // Live session logits must match the reported post-edit logits bit-for-bit!
    let after_tgt = sess
        .logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    let after_prot = sess
        .logit_diff(
            "beta alpha",
            DlaTarget::Text("beta".into()),
            DlaTarget::Text("gamma".into()),
        )
        .unwrap();
    assert!((after_tgt.logit_diff - (before_tgt.logit_diff + 0.15)).abs() < 0.01);
    assert!((after_prot.logit_diff - before_prot.logit_diff).abs() < 0.01);
    assert!((after_tgt.logit_diff - rep.probes[0].after_logit_diff).abs() < 1e-4);

    // Verify `max_margin` upper-bound constraint pushes logit diff DOWNWARD cleanly!
    let down_targets = vec![SolveTargetConstraint {
        id: "TGT_CAP".into(),
        prompt: "alpha beta gamma".into(),
        target_a: DlaTarget::Text("gamma".into()),
        target_b: DlaTarget::Text("alpha".into()),
        target_margin: None,
        max_margin: Some(after_tgt.logit_diff - 0.20),
        target_delta: None,
    }];
    let down_rep = sess
        .solve_head_delta(&down_targets, &protected, &opts)
        .unwrap();
    assert!(down_rep.applied);
    assert!(down_rep.applied_delta_norm > 0.0);
    assert!(down_rep.targets[0].satisfied);
    assert!(
        down_rep.targets[0].after <= after_tgt.logit_diff - 0.19,
        "max_margin must drive margin down, got after={} vs before={}",
        down_rep.targets[0].after,
        after_tgt.logit_diff
    );
    assert!(down_rep.protected[0].delta.abs() < 0.01);

    // Must export cleanly to verified safetensors with 1 overridden tensor!
    let exp_dir = dir.path().join("solved_export");
    let exp = sess
        .export_safetensors(&exp_dir.display().to_string(), None)
        .unwrap();
    assert!(exp.verified);
    assert_eq!(exp.live_overridden_tensors, 1);
}

#[test]
fn solve_head_delta_nullspace_hits_target_while_preserving_unseen_protected_trace() {
    use larql_lql::operations::{
        NullspaceProjectOptions, SolveHeadDeltaOptions, SolveTargetConstraint,
    };

    let (dir, vindex) = build_lfm3_fixture();
    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();

    let before_tgt = sess
        .logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    let before_prot = sess
        .logit_diff(
            "beta alpha",
            DlaTarget::Text("beta".into()),
            DlaTarget::Text("gamma".into()),
        )
        .unwrap();

    // 1. Nullspace-constrained solve with NO explicit `protected_probes` — ONLY `nullspace_traces`!
    //    Must hit 100% of the target margin (`residual < 0.01`) while keeping the protected trace
    //    drift tiny (`nullspace_protected_rms` small) and zero ballast drift!
    let targets = vec![SolveTargetConstraint {
        id: "TGT_NS".into(),
        prompt: "alpha beta gamma".into(),
        target_a: DlaTarget::Text("gamma".into()),
        target_b: DlaTarget::Text("alpha".into()),
        target_margin: Some(before_tgt.logit_diff + 0.15),
        max_margin: None,
        target_delta: None,
    }];
    let ns_opts = SolveHeadDeltaOptions {
        heads: (0..Q_HEADS).map(|h| (1, h)).collect(),
        ffn_columns: Vec::new(),
        ridge: 1e-5,
        protected_ridge: 1e-6,
        ffn_weight: None,
        ffn_ridge: None,
        ffn_auto_balance: false,
        max_delta_norm: None,
        max_attn_norm: None,
        max_ffn_norm: None,
        max_column_norm: None,
        steps: 3,
        tol: 0.005,
        zero_ballast: true,
        dry_run: false,
        nullspace_traces: vec!["beta alpha".into()],
        nullspace_token_weights: Vec::new(),
        nullspace_rel_lam: 1e-3,
        nullspace_block_diagonal: false,
        ffn_diagonal_nullspace: false,
        projector_path: None,
        save_projector_path: None,
    };
    let rep = sess.solve_head_delta(&targets, &[], &ns_opts).unwrap();
    assert!(rep.applied);
    assert!(rep.nullspace_active);
    assert!(rep.nullspace_tokens_collected >= 2);
    assert!(rep.nullspace_protected_rms.is_some());
    assert_eq!(rep.max_ballast_drift, 0.0);
    assert!(
        rep.max_target_residual < 0.01,
        "nullspace solve must still hit 100% target margin, got residual {}",
        rep.max_target_residual
    );
    let after_prot_ns = sess
        .logit_diff(
            "beta alpha",
            DlaTarget::Text("beta".into()),
            DlaTarget::Text("gamma".into()),
        )
        .unwrap();
    let drift_ns = (after_prot_ns.logit_diff - before_prot.logit_diff).abs();
    assert!(
        drift_ns < 0.015,
        "nullspace trace should stay near-invariant without explicit protected_probes, got drift {drift_ns}"
    );

    // 2. Verify loading a pre-exported `.safetensors` projector via `projector_path`!
    sess.execute(&parse("OVERLAY CLEAR;").unwrap()).unwrap();
    let proj_file = dir.path().join("o_proj_projector.safetensors");
    sess.nullspace_project_overlay(&NullspaceProjectOptions {
        protected_traces: vec!["beta alpha".into()],
        token_weights: Vec::new(),
        layers: Some(vec![1]),
        modules: vec!["o_proj".into()],
        rel_lam: 1e-3,
        zero_ballast: true,
        apply_to_overlay: false,
        projector_out: Some(proj_file.display().to_string()),
    })
    .unwrap();
    let loaded_opts = SolveHeadDeltaOptions {
        nullspace_traces: Vec::new(),
        projector_path: Some(proj_file.display().to_string()),
        ..ns_opts
    };
    let rep2 = sess.solve_head_delta(&targets, &[], &loaded_opts).unwrap();
    assert!(rep2.applied);
    assert!(rep2.nullspace_active);
    assert_eq!(rep2.max_ballast_drift, 0.0);
    assert!(
        rep2.max_target_residual < 0.01,
        "projector_path solve must hit target margin, got residual {}",
        rep2.max_target_residual
    );
    let after_prot_file = sess
        .logit_diff(
            "beta alpha",
            DlaTarget::Text("beta".into()),
            DlaTarget::Text("gamma".into()),
        )
        .unwrap();
    assert!(
        (after_prot_file.logit_diff - before_prot.logit_diff).abs() < 0.015,
        "loaded projector must match live nullspace protection"
    );
}

#[test]
fn solve_w2_ffn_columns_and_joint_head_nullspace_solve() {
    use larql_lql::operations::{
        SolveHeadDeltaOptions, SolveProtectedConstraint, SolveTargetConstraint,
    };

    let (dir, vindex) = build_lfm3_fixture();
    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();

    let before_tgt = sess
        .logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap();
    let before_prot = sess
        .logit_diff(
            "beta alpha",
            DlaTarget::Text("beta".into()),
            DlaTarget::Text("gamma".into()),
        )
        .unwrap();

    // 1. Pure existing-FFN `w2` column strike (`heads = []`, `ffn_columns = L1 cols 0..4`)!
    let targets = vec![SolveTargetConstraint {
        id: "TGT_W2".into(),
        prompt: "alpha beta gamma".into(),
        target_a: DlaTarget::Text("gamma".into()),
        target_b: DlaTarget::Text("alpha".into()),
        target_margin: Some(before_tgt.logit_diff + 0.15),
        max_margin: None,
        target_delta: None,
    }];
    let protected = vec![SolveProtectedConstraint {
        id: "PROT_W2".into(),
        prompt: "beta alpha".into(),
        target_a: DlaTarget::Text("beta".into()),
        target_b: DlaTarget::Text("gamma".into()),
    }];
    let w2_opts = SolveHeadDeltaOptions {
        heads: Vec::new(),
        ffn_columns: vec![(1, 0), (1, 1), (1, 2), (1, 3)],
        ridge: 1e-4,
        protected_ridge: 1e-6,
        ffn_weight: None,
        ffn_ridge: None,
        ffn_auto_balance: false,
        max_delta_norm: None,
        max_attn_norm: None,
        max_ffn_norm: None,
        max_column_norm: None,
        steps: 3,
        tol: 0.005,
        zero_ballast: true,
        dry_run: false,
        nullspace_traces: Vec::new(),
        nullspace_token_weights: Vec::new(),
        nullspace_rel_lam: 0.02,
        nullspace_block_diagonal: false,
        ffn_diagonal_nullspace: false,
        projector_path: None,
        save_projector_path: None,
    };

    let rep = sess
        .solve_head_delta(&targets, &protected, &w2_opts)
        .unwrap();
    assert!(rep.applied);
    assert!(rep.heads_edited.is_empty());
    assert_eq!(rep.ffn_columns_edited.len(), 4);
    assert_eq!(rep.per_column_norms.len(), 4);
    assert!(rep.applied_delta_norm > 0.0);
    assert_eq!(rep.max_ballast_drift, 0.0);
    assert!(rep.targets[0].satisfied);
    assert!(
        rep.max_target_residual < 0.01,
        "w2 column strike should converge tightly, got residual {}",
        rep.max_target_residual
    );
    assert!(
        rep.max_protected_drift < 0.01,
        "w2 column strike should preserve protected probe, got drift {}",
        rep.max_protected_drift
    );

    // Export must show exactly 1 overridden tensor (`1.feed_forward.w2.weight`)!
    let exp_dir = dir.path().join("w2_export");
    let exp = sess
        .export_safetensors(&exp_dir.display().to_string(), None)
        .unwrap();
    assert!(exp.verified);
    assert_eq!(exp.live_overridden_tensors, 1);

    // 2. Joint `(heads + ffn_columns)` solve WITH live `nullspace_traces`!
    sess.execute(&parse("OVERLAY CLEAR;").unwrap()).unwrap();
    let joint_opts = SolveHeadDeltaOptions {
        heads: vec![(1, 0), (1, 1)],
        ffn_columns: vec![(1, 0), (1, 1), (1, 2), (1, 3)],
        ridge: 1e-5,
        protected_ridge: 1e-6,
        ffn_weight: Some(25.0),
        ffn_ridge: None,
        ffn_auto_balance: false,
        max_delta_norm: None,
        max_attn_norm: None,
        max_ffn_norm: None,
        max_column_norm: None,
        steps: 3,
        tol: 0.005,
        zero_ballast: true,
        dry_run: false,
        nullspace_traces: vec!["beta alpha".into()],
        nullspace_token_weights: Vec::new(),
        nullspace_rel_lam: 1e-3,
        nullspace_block_diagonal: false,
        ffn_diagonal_nullspace: false,
        projector_path: None,
        save_projector_path: None,
    };
    let rep_joint = sess.solve_head_delta(&targets, &[], &joint_opts).unwrap();
    assert!(rep_joint.applied);
    assert!((rep_joint.effective_ffn_weight - 25.0).abs() < 1e-6);
    assert!(rep_joint.nullspace_active);
    assert!(rep_joint.nullspace_protected_rms.is_some());
    assert_eq!(rep_joint.heads_edited.len(), 2);
    assert_eq!(rep_joint.ffn_columns_edited.len(), 4);
    assert_eq!(rep_joint.max_ballast_drift, 0.0);
    assert!(
        rep_joint.max_target_residual < 0.01,
        "joint nullspace solve should hit target margin, got residual {}",
        rep_joint.max_target_residual
    );
    let after_prot = sess
        .logit_diff(
            "beta alpha",
            DlaTarget::Text("beta".into()),
            DlaTarget::Text("gamma".into()),
        )
        .unwrap();
    assert!(
        (after_prot.logit_diff - before_prot.logit_diff).abs() < 0.015,
        "joint nullspace solve should protect unseen trace, got drift {}",
        (after_prot.logit_diff - before_prot.logit_diff).abs()
    );
}

#[test]
fn solve_head_delta_dual_qp_does_not_pull_back_overshooting_inequalities() {
    use larql_lql::operations::{SolveHeadDeltaOptions, SolveTargetConstraint};

    let (_dir, vindex) = build_lfm3_fixture();
    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();

    let before = sess
        .logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap()
        .logit_diff;

    // Two one-sided lower-bound inequalities on the exact same direction:
    // TGT_STRONG wants >= before + 0.16, while TGT_SLACK only wants >= before + 0.04.
    // An equality solver would fight itself (infeasible contradiction); the dual QP leaves
    // TGT_SLACK inactive (α=0) and lets it overshoot cleanly to before + 0.16 with 0 violation!
    let targets = vec![
        SolveTargetConstraint {
            id: "TGT_STRONG".into(),
            prompt: "alpha beta gamma".into(),
            target_a: DlaTarget::Text("gamma".into()),
            target_b: DlaTarget::Text("alpha".into()),
            target_margin: Some(before + 0.16),
            max_margin: None,
            target_delta: None,
        },
        SolveTargetConstraint {
            id: "TGT_SLACK".into(),
            prompt: "alpha beta gamma".into(),
            target_a: DlaTarget::Text("gamma".into()),
            target_b: DlaTarget::Text("alpha".into()),
            target_margin: Some(before + 0.04),
            max_margin: None,
            target_delta: None,
        },
    ];
    let opts = SolveHeadDeltaOptions {
        heads: (0..Q_HEADS).map(|h| (1, h)).collect(),
        ffn_columns: Vec::new(),
        ridge: 1e-4,
        protected_ridge: 1e-6,
        ffn_weight: None,
        ffn_ridge: None,
        ffn_auto_balance: false,
        max_delta_norm: None,
        max_attn_norm: None,
        max_ffn_norm: None,
        max_column_norm: None,
        steps: 3,
        tol: 0.005,
        zero_ballast: true,
        dry_run: false,
        nullspace_traces: Vec::new(),
        nullspace_token_weights: Vec::new(),
        nullspace_rel_lam: 0.02,
        nullspace_block_diagonal: false,
        ffn_diagonal_nullspace: false,
        projector_path: None,
        save_projector_path: None,
    };

    let rep = sess.solve_head_delta(&targets, &[], &opts).unwrap();
    assert!(rep.applied);
    assert_eq!(
        rep.unique_prompts_observed, 1,
        "2 probes sharing 1 prompt must dedup to 1 forward"
    );
    assert!(rep.targets.iter().all(|t| t.satisfied));
    assert!(
        rep.max_target_residual < 0.01,
        "dual QP must satisfy both inequalities with 0 violation on overshooting TGT_SLACK, got {}",
        rep.max_target_residual
    );
    assert!(
        rep.targets[0].after >= before + 0.15,
        "TGT_STRONG must hit +0.16, got after={} vs before={}",
        rep.targets[0].after,
        before
    );
    assert_eq!(
        rep.targets[1].residual, 0.0,
        "overshooting inequality TGT_SLACK must report 0.0 violation"
    );

    // Also test block-diagonal per-head nullspace projector + token weighting + `save_projector_path` -> reload!
    sess.execute(&parse("OVERLAY CLEAR;").unwrap()).unwrap();
    let saved_proj = _dir.path().join("block_diag_proj.safetensors");
    let bd_opts = SolveHeadDeltaOptions {
        nullspace_traces: vec![larql_lql::operations::NullspaceTraceSpec {
            text: "beta alpha".into(),
            weight: 2.0,
        }],
        nullspace_token_weights: vec![larql_lql::operations::NullspaceTokenWeightRule {
            contains_any: vec!["beta".into()],
            weight: 40.0,
        }],
        nullspace_rel_lam: 1e-3,
        nullspace_block_diagonal: true,
        save_projector_path: Some(saved_proj.display().to_string()),
        ..opts.clone()
    };
    let rep_bd = sess.solve_head_delta(&targets, &[], &bd_opts).unwrap();
    assert!(rep_bd.applied);
    assert!(rep_bd.saved_projector_path.is_some());
    assert!(saved_proj.is_file());
    assert!(rep_bd.max_target_residual < 0.01);

    // Reload saved per-head block-diagonal projector in a fresh sweep (0 trace forwards!)
    sess.execute(&parse("OVERLAY CLEAR;").unwrap()).unwrap();
    let reload_opts = SolveHeadDeltaOptions {
        nullspace_traces: Vec::new(),
        nullspace_block_diagonal: true,
        projector_path: Some(saved_proj.display().to_string()),
        save_projector_path: None,
        ..opts
    };
    let rep_reload = sess.solve_head_delta(&targets, &[], &reload_opts).unwrap();
    assert!(rep_reload.applied);
    assert!(rep_reload.nullspace_active);
    assert!(
        (rep_reload.targets[0].after - rep_bd.targets[0].after).abs() < 1e-3,
        "reloaded block-diagonal projector must match live solve: {} vs {}",
        rep_reload.targets[0].after,
        rep_bd.targets[0].after
    );
}

#[test]
fn profile_nullspace_snr_ranks_heads_and_profiles_ffn_columns() {
    use larql_lql::operations::{
        NullspaceTokenWeightRule, NullspaceTraceSpec, ProfileNullspaceSnrOptions,
    };
    use std::collections::BTreeMap;

    let (dir, vindex) = build_lfm3_fixture();
    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();

    let stats_file = dir.path().join("prot_stats.safetensors");
    let mut target_groups = BTreeMap::new();
    target_groups.insert(
        "wart1".to_string(),
        vec!["alpha beta gamma".into(), "alpha beta".into()],
    );
    target_groups.insert("wart2".to_string(), vec!["gamma beta alpha".into()]);

    let rep = sess
        .profile_nullspace_snr(&ProfileNullspaceSnrOptions {
            target_prompts: Vec::new(),
            target_groups: target_groups.clone(),
            contrast_prompts: vec!["beta alpha".into()],
            nullspace_traces: vec![NullspaceTraceSpec {
                text: "beta alpha".into(),
                weight: 1.5,
            }],
            token_weights: vec![NullspaceTokenWeightRule {
                contains_any: vec!["beta".into()],
                weight: 20.0,
            }],
            layers: Some(vec![1]),
            ffn_columns: vec![(1, 0), (1, 2)],
            top_k: 4,
            rel_lam: 0.02,
            save_protected_stats: Some(stats_file.display().to_string()),
            protected_stats_path: None,
        })
        .unwrap();

    assert!(!rep.loaded_from_cache);
    assert!(stats_file.is_file());
    assert_eq!(rep.groups.len(), 2);
    assert_eq!(rep.contrast_prompts_count, 1);
    assert!(rep.protected_tokens_collected >= 2);
    assert_eq!(rep.top_heads.len(), Q_HEADS.min(4));
    assert!(
        rep.top_heads
            .windows(2)
            .all(|w| w[0].nullspace_snr >= w[1].nullspace_snr),
        "top_heads must be sorted descending by nullspace_snr"
    );
    assert!(rep.requested_ffn_columns[0].contrast_ratio.is_some());
    assert!(rep.requested_ffn_columns[0].target_act_std >= 0.0);

    // Reload cached protected stats (`0` trace forwards!) -> must match live SNR bit-closely!
    let rep_cached = sess
        .profile_nullspace_snr(&ProfileNullspaceSnrOptions {
            target_prompts: Vec::new(),
            target_groups,
            contrast_prompts: vec!["beta alpha".into()],
            nullspace_traces: Vec::new(),
            token_weights: Vec::new(),
            layers: Some(vec![1]),
            ffn_columns: vec![(1, 0), (1, 2)],
            top_k: 4,
            rel_lam: 0.02,
            save_protected_stats: None,
            protected_stats_path: Some(stats_file.display().to_string()),
        })
        .unwrap();
    assert!(rep_cached.loaded_from_cache);
    assert_eq!(
        rep_cached.protected_tokens_collected,
        rep.protected_tokens_collected
    );
    assert!(
        (rep_cached.groups["wart1"].top_heads[0].nullspace_snr
            - rep.groups["wart1"].top_heads[0].nullspace_snr)
            .abs()
            < 1e-3,
        "cached protected stats must match live head SNR"
    );
    assert!(
        (rep_cached.groups["wart2"].requested_ffn_columns[0].protected_rms
            - rep.groups["wart2"].requested_ffn_columns[0].protected_rms)
            .abs()
            < 1e-5,
        "cached protected stats must match live FFN protected_rms"
    );
}

#[test]
fn restore_ref_overlay_snapshots_and_cached_ref_diff_seq_kl_work_in_ram() {
    use larql_lql::operations::{OverlayTargetSpec, SeqKlTeacher};

    let (dir, vindex) = build_lfm3_fixture();
    let ref_ckpt = dir.path().join("ref_ckpt");
    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    sess.stage_weight_delta("1.self_attn.o_proj.weight", 0, &[0], 0.08)
        .unwrap();
    sess.export_safetensors(&ref_ckpt.display().to_string(), None)
        .unwrap();
    sess.discard_weight_edits().unwrap();

    // Mount `ref_ckpt` as Ref, restore Candidate directly from Ref (`< 1ms`), snapshot, mutate,
    // verify 1st diff_seq_kl populates Ref cache & 2nd diff_seq_kl hits `ref_cached=true` bit-identically!
    sess.set_ref_overlay(&ref_ckpt.display().to_string())
        .unwrap();
    let restored = sess.restore_ref_overlay().unwrap();
    assert_eq!(restored.overlaid_tensors, 1);
    sess.snapshot_overlay("champ").unwrap();

    // Mutate Candidate at L1.o_proj -> diff_seq_kl #1 (cold Ref cache, warms Ref logits + L1 ckpt).
    sess.scale_delta(
        &[OverlayTargetSpec {
            layer: Some(1),
            head: Some(0),
            ..Default::default()
        }],
        0.5,
    )
    .unwrap();
    let kl1 = sess
        .diff_seq_kl(
            "alpha beta gamma",
            None,
            None,
            SeqKlTeacher::Reference,
            5,
            3,
            2,
            false,
        )
        .unwrap();
    assert!(!kl1.ref_cached);
    assert_eq!(kl1.resume_layer, Some(1));
    assert!(kl1.mean_kl > 0.0);

    // Restore Ref in RAM -> mutate identically -> diff_seq_kl #2 MUST hit `ref_cached=true` & match bit-for-bit!
    sess.restore_ref_overlay().unwrap();
    sess.scale_delta(
        &[OverlayTargetSpec {
            layer: Some(1),
            head: Some(0),
            ..Default::default()
        }],
        0.5,
    )
    .unwrap();
    let kl2 = sess
        .diff_seq_kl(
            "alpha beta gamma",
            None,
            None,
            SeqKlTeacher::Reference,
            5,
            3,
            2,
            false,
        )
        .unwrap();
    assert!(
        kl2.ref_cached,
        "second diff_seq_kl must hit cached Ref logits"
    );
    assert_eq!(kl2.resume_layer, Some(1));
    assert_eq!(kl2.mean_kl.to_bits(), kl1.mean_kl.to_bits());
    assert_eq!(kl2.max_kl.to_bits(), kl1.max_kl.to_bits());

    // Restore named snapshot -> KL vs Ref must drop back to exact 0.0!
    sess.restore_overlay("champ").unwrap();
    let kl0 = sess
        .diff_seq_kl(
            "alpha beta gamma",
            None,
            None,
            SeqKlTeacher::Reference,
            5,
            3,
            2,
            false,
        )
        .unwrap();
    assert!(kl0.ref_cached);
    assert!(kl0.mean_kl < 1e-7);
}

#[test]
fn generate_greedy_batches_short_rollouts_with_stop_tokens_in_ram() {
    use larql_lql::operations::{GreedyPromptSpec, GreedyStopToken};

    let (_dir, vindex) = build_lfm3_fixture();
    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();

    let prompts = vec![
        GreedyPromptSpec {
            id: "p0".into(),
            prompt: "alpha beta".into(),
        },
        GreedyPromptSpec {
            id: "p1".into(),
            prompt: "beta gamma".into(),
        },
    ];
    let rep = sess.generate_greedy(&prompts, 4, &[]).unwrap();
    assert_eq!(rep.items.len(), 2);
    assert_eq!(rep.items[0].id, "p0");
    assert_eq!(rep.items[0].generated_ids.len(), 4);
    assert_eq!(rep.items[0].stopped_reason, "max_new_tokens");
    assert_eq!(rep.total_tokens_generated, 8);

    // Stopping on the first generated token ID must terminate immediately with 0 emitted tokens!
    let first_id = rep.items[0].generated_ids[0];
    let rep_stop = sess
        .generate_greedy(&prompts[..1], 4, &[GreedyStopToken::Id(first_id)])
        .unwrap();
    assert_eq!(rep_stop.items[0].generated_ids.len(), 0);
    assert_eq!(rep_stop.items[0].stopped_reason, "stop_token");
}

#[test]
fn solve_head_delta_per_group_norm_caps_diagonal_ffn_and_snr_stats_reuse() {
    use larql_lql::operations::{
        ProfileNullspaceSnrOptions, SolveHeadDeltaOptions, SolveTargetConstraint,
    };
    use std::collections::BTreeMap;

    let (dir, vindex) = build_lfm3_fixture();
    let mut sess = Session::new();
    sess.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();

    let before_tgt = sess
        .logit_diff(
            "alpha beta gamma",
            DlaTarget::Text("gamma".into()),
            DlaTarget::Text("alpha".into()),
        )
        .unwrap()
        .logit_diff;
    let targets = vec![SolveTargetConstraint {
        id: "TGT_CAPS".into(),
        prompt: "alpha beta gamma".into(),
        target_a: DlaTarget::Text("gamma".into()),
        target_b: DlaTarget::Text("alpha".into()),
        target_margin: Some(before_tgt + 0.25),
        max_margin: None,
        target_delta: None,
    }];

    // 1. Live `ffn_diagonal_nullspace: true` + tight `max_column_norm`, `max_ffn_norm`, `max_attn_norm`!
    let opts = SolveHeadDeltaOptions {
        heads: vec![(1, 0), (1, 1)],
        ffn_columns: vec![(1, 0), (1, 1), (1, 2), (1, 3)],
        ridge: 1e-5,
        protected_ridge: 1e-6,
        ffn_weight: None,
        ffn_ridge: None,
        ffn_auto_balance: true,
        max_delta_norm: None,
        max_attn_norm: Some(0.05),
        max_ffn_norm: Some(0.04),
        max_column_norm: Some(0.02),
        steps: 2,
        tol: 0.005,
        zero_ballast: true,
        dry_run: false,
        nullspace_traces: vec!["beta alpha".into()],
        nullspace_token_weights: Vec::new(),
        nullspace_rel_lam: 0.02,
        nullspace_block_diagonal: true,
        ffn_diagonal_nullspace: true,
        projector_path: None,
        save_projector_path: None,
    };
    let rep = sess.solve_head_delta(&targets, &[], &opts).unwrap();
    assert!(rep.applied);
    assert!(rep.nullspace_active);
    assert!(
        rep.attn_delta_norm <= 0.05 + 1e-6,
        "attn_delta_norm {} exceeded max_attn_norm 0.05",
        rep.attn_delta_norm
    );
    assert!(
        rep.ffn_delta_norm <= 0.04 + 1e-6,
        "ffn_delta_norm {} exceeded max_ffn_norm 0.04",
        rep.ffn_delta_norm
    );
    assert!(
        rep.max_ffn_column_norm <= 0.02 + 1e-6,
        "max_ffn_column_norm {} exceeded max_column_norm 0.02",
        rep.max_ffn_column_norm
    );

    // 2. Direct zero-forward-pass reuse of `profile_nullspace_snr` protected stats file!
    sess.execute(&parse("OVERLAY CLEAR;").unwrap()).unwrap();
    let stats_file = dir.path().join("snr_stats_for_solver.safetensors");
    sess.profile_nullspace_snr(&ProfileNullspaceSnrOptions {
        target_prompts: vec!["alpha beta gamma".into()],
        target_groups: BTreeMap::new(),
        contrast_prompts: Vec::new(),
        nullspace_traces: vec!["beta alpha".into()],
        token_weights: Vec::new(),
        layers: Some(vec![1]),
        ffn_columns: Vec::new(),
        rel_lam: 0.02,
        top_k: 4,
        save_protected_stats: Some(stats_file.display().to_string()),
        protected_stats_path: None,
    })
    .unwrap();
    let stats_opts = SolveHeadDeltaOptions {
        nullspace_traces: Vec::new(),
        projector_path: Some(stats_file.display().to_string()),
        max_attn_norm: None,
        max_ffn_norm: None,
        max_column_norm: None,
        steps: 3,
        ..opts
    };
    let rep_stats = sess.solve_head_delta(&targets, &[], &stats_opts).unwrap();
    assert!(rep_stats.applied);
    assert!(rep_stats.nullspace_active);
    assert!(
        rep_stats.max_target_residual < 0.01,
        "solve_head_delta reusing SNR protected stats should converge tightly, got residual {}",
        rep_stats.max_target_residual
    );
}

fn bytemuck_f32_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}
