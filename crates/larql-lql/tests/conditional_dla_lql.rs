//! Integration tests for single-pass conditional DLA (`WITH DLA IF <op> <thresh>`) on
//! `LOGIT DIFF` and `DIFF LOGIT DIFF`, including parser coverage, non-trigger zero-DLA
//! behavior, ephemeral Stage-1 layer-input tap reuse, prefix-trie KV stacking, `MAX_OTHER`,
//! and bit-for-bit parity against standalone `DLA` / `DIFF DLA`.

use std::path::Path;

use larql_lql::ast::{Statement, ThresholdOp};
use larql_lql::operations::{CaptureLayers, ConditionalDlaSpec, DlaTarget};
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

fn build_4layer_hybrid_fixture() -> (tempfile::TempDir, std::path::PathBuf) {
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
        let tok = match id {
            0 => "<bos>".to_string(),
            other => format!("t{other}"),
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

fn write_w2_overlay(dir: &Path, name: &str, layer: usize, seed: u64) -> std::path::PathBuf {
    let ov_dir = dir.join(name);
    std::fs::create_dir_all(&ov_dir).unwrap();
    let mut shard = ShardBuilder::new();
    push_bf16(
        &mut shard,
        &format!("model.layers.{layer}.feed_forward.w2.weight"),
        &[HIDDEN, INTERMEDIATE],
        &lcg_values(HIDDEN * INTERMEDIATE, seed),
    );
    shard.write(&ov_dir);
    ov_dir
}

#[test]
fn parses_conditional_dla_clauses_on_logit_diff_and_diff_logit_diff() {
    let stmt = parse(
        r#"LOGIT DIFF "t1 t2" FOR "t3" VS "t4" WITH DLA IF > -2.5 AT LAYERS (2, 3) TOP 8 NEURONS TOP 2 HEADS;"#,
    )
    .expect("parses LOGIT DIFF WITH DLA IF");
    match stmt {
        Statement::LogitDiff {
            conditional_dla: Some(spec),
            ..
        } => {
            assert_eq!(spec.op, ThresholdOp::Gt);
            assert!((spec.threshold - (-2.5)).abs() < 1e-6);
            assert_eq!(spec.layers, Some(CaptureLayers::Many(vec![2, 3])));
            assert_eq!(spec.top_columns, Some(8));
            assert_eq!(spec.top_heads, Some(2));
        }
        other => panic!("unexpected AST: {other:?}"),
    }

    let stmt2 = parse(
        r#"DIFF LOGIT DIFF "t1 t2" FOR MAX_OTHER EXCEPT ("t4") VS "t4" WITH DLA IF OUTSIDE BASE TOL 0.15 AT LAYER 3 TOP 4 HEADS;"#,
    )
    .expect("parses DIFF LOGIT DIFF WITH DLA IF OUTSIDE BASE TOL");
    match stmt2 {
        Statement::DiffLogitDiff {
            conditional_dla: Some(spec),
            ..
        } => {
            assert_eq!(spec.op, ThresholdOp::OutsideBaseBand);
            assert_eq!(spec.band_tol, Some(0.15));
            assert_eq!(spec.layers, Some(CaptureLayers::One(3)));
            assert_eq!(spec.top_heads, Some(4));
        }
        other => panic!("unexpected AST: {other:?}"),
    }
}

#[test]
fn conditional_dla_reuses_stage1_residuals_and_matches_standalone_dla_bit_for_bit() {
    let (dir, vindex) = build_4layer_hybrid_fixture();
    let ov_l2_prime = write_w2_overlay(dir.path(), "ov_l2_prime", 2, 7000);
    let ov_l2 = write_w2_overlay(dir.path(), "ov_l2", 2, 7001);
    let base_cache = dir.path().join("base_cache");

    // Standalone reference session (cold, no base cache, no prefix plan)
    let mut ref_sess = Session::new();
    ref_sess
        .execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    ref_sess
        .execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l2))).unwrap())
        .unwrap();

    let standalone_prompt = "t1 t2 t3 t4 t5 t6";
    let expected_ld = ref_sess
        .logit_diff(
            standalone_prompt,
            DlaTarget::MaxOther {
                except: vec![DlaTarget::Text("t9".into())],
            },
            "t9",
        )
        .unwrap();
    let expected_dla = ref_sess
        .dla(
            standalone_prompt,
            DlaTarget::Id(expected_ld.token_id_a),
            DlaTarget::Id(expected_ld.token_id_b),
            Some(&CaptureLayers::Many(vec![3])),
            Some(8),
            Some(2),
            None,
        )
        .unwrap();
    let expected_diff_dla = ref_sess
        .diff_dla(
            standalone_prompt,
            DlaTarget::Id(expected_ld.token_id_a),
            DlaTarget::Id(expected_ld.token_id_b),
            Some(&CaptureLayers::Many(vec![3])),
            Some(8),
            Some(2),
            None,
        )
        .unwrap();

    // Hot session priming --base-cache L2 using an earlier checkpoint (`ov_l2_prime`)
    let mut s = Session::new();
    s.set_base_cache_dir(Some(base_cache.clone()));
    s.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    s.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l2_prime))).unwrap())
        .unwrap();

    // 1. Non-triggering threshold -> `dla` stays None (also primes L2 on disk)
    let no_trigger = ConditionalDlaSpec {
        op: ThresholdOp::Lt,
        threshold: -1e6,
        band_tol: None,
        layers: Some(CaptureLayers::Many(vec![3])),
        top_columns: Some(8),
        top_heads: Some(2),
        top_channels: None,
    };
    let res_skip = s
        .logit_diff_with_conditional_dla(
            standalone_prompt,
            DlaTarget::MaxOther {
                except: vec![DlaTarget::Text("t9".into())],
            },
            "t9",
            Some(&no_trigger),
        )
        .unwrap();
    assert!(res_skip.dla.is_none());

    // 2. Fresh session mounting new checkpoint `ov_l2` with warm base-cache L2 + triggering threshold ->
    //    Stage 1 resumes at L2, taps L3 ephemerally at zero extra FLOPs, and conditional DLA
    //    resumes directly at L3 with bit-exact parity!
    let mut s2 = Session::new();
    s2.set_base_cache_dir(Some(base_cache));
    s2.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    s2.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l2))).unwrap())
        .unwrap();

    let trigger = ConditionalDlaSpec {
        op: ThresholdOp::Gt,
        threshold: f64::from(expected_ld.logit_diff) - 1.0,
        band_tol: None,
        layers: Some(CaptureLayers::Many(vec![3])),
        top_columns: Some(8),
        top_heads: Some(2),
        top_channels: None,
    };
    let res_hit = s2
        .logit_diff_with_conditional_dla(
            standalone_prompt,
            DlaTarget::MaxOther {
                except: vec![DlaTarget::Text("t9".into())],
            },
            "t9",
            Some(&trigger),
        )
        .unwrap();
    assert_eq!(res_hit.resume_layer, Some(2));
    let dla = res_hit
        .dla
        .as_ref()
        .expect("conditional DLA should trigger");
    assert_eq!(
        dla.resume_layer,
        Some(3),
        "conditional DLA should reuse Stage-1 ephemeral L3 tap"
    );
    assert_eq!(
        dla.exact_logit_diff.to_bits(),
        expected_dla.exact_logit_diff.to_bits()
    );
    assert_eq!(
        dla.embedding_dla.to_bits(),
        expected_dla.embedding_dla.to_bits()
    );
    assert_eq!(dla.total_dla.to_bits(), expected_dla.total_dla.to_bits());
    assert_eq!(dla.layers, expected_dla.layers);
    assert_eq!(dla.top_columns, expected_dla.top_columns);
    assert_eq!(dla.top_heads, expected_dla.top_heads);

    // 3. DIFF LOGIT DIFF WITH DLA IF (via LQL JSON runner) matches standalone diff_dla bit-for-bit
    let out = run_batch_json_in(
        &mut s2,
        &format!(
            r#"DIFF LOGIT DIFF "{standalone_prompt}" FOR MAX_OTHER EXCEPT ("t9") VS "t9" WITH DLA IF > {} AT LAYER 3 TOP 8 NEURONS TOP 2 HEADS;"#,
            expected_ld.logit_diff - 1.0
        ),
    );
    assert_eq!(out.errors, 0, "results: {:?}", out.results);
    let data = &out.results[0]["data"];
    let ddla = data["dla"].as_object().expect("DIFF DLA should trigger");
    assert_eq!(
        (ddla["delta_logit_diff"].as_f64().unwrap() as f32).to_bits(),
        expected_diff_dla.delta_logit_diff.to_bits()
    );
    assert_eq!(
        ddla["head_deltas"].as_array().unwrap().len(),
        expected_diff_dla.head_deltas.len()
    );
    assert_eq!(
        ddla["column_deltas"].as_array().unwrap().len(),
        expected_diff_dla.column_deltas.len()
    );
}

#[test]
fn conditional_dla_stacks_with_prefix_trie_resumed_kv_bit_for_bit() {
    let (dir, vindex) = build_4layer_hybrid_fixture();
    let ov_l2_prime = write_w2_overlay(dir.path(), "ov_l2_prime", 2, 7008);
    let ov_l2 = write_w2_overlay(dir.path(), "ov_l2", 2, 7009);
    let base_cache = dir.path().join("base_cache");

    let shared = "t1 t2 t3 t4 t5 t6 t7 t8";
    let p_a = format!("{shared} t9 t10");
    let p_b = format!("{shared} t11 t12 t13");

    // Cold reference DLA on both prompts
    let mut ref_sess = Session::new();
    ref_sess
        .execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    ref_sess
        .execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l2))).unwrap())
        .unwrap();
    let exp_a = ref_sess
        .dla(
            &p_a,
            "t14",
            "t15",
            Some(&CaptureLayers::Many(vec![2, 3])),
            Some(6),
            Some(2),
            None,
        )
        .unwrap();
    let exp_b = ref_sess
        .dla(
            &p_b,
            "t14",
            "t15",
            Some(&CaptureLayers::Many(vec![2, 3])),
            Some(6),
            Some(2),
            None,
        )
        .unwrap();

    // Prime L2 base cache on both prompts using an earlier checkpoint (`ov_l2_prime`)
    let mut s = Session::new();
    s.set_base_cache_dir(Some(base_cache.clone()));
    s.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    s.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l2_prime))).unwrap())
        .unwrap();
    let _ = s.logit_diff(&p_a, "t14", "t15").unwrap();
    let _ = s.logit_diff(&p_b, "t14", "t15").unwrap();

    // Fresh session with warm L2 disk cache + planned prefix trie + triggering conditional DLA
    let mut s2 = Session::new();
    s2.set_base_cache_dir(Some(base_cache));
    s2.execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    s2.execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l2))).unwrap())
        .unwrap();
    let plan = s2.plan_batch_prefix_trie(&[&p_a, &p_b]).unwrap();
    assert_eq!(plan.shared_prefixes.len(), 1);
    s2.set_planned_prefixes(plan.shared_prefixes.into_iter().map(|(p, _)| p).collect());

    let always_trigger = ConditionalDlaSpec {
        op: ThresholdOp::Gt,
        threshold: -1e6,
        band_tol: None,
        layers: Some(CaptureLayers::Many(vec![2, 3])),
        top_columns: Some(6),
        top_heads: Some(2),
        top_channels: None,
    };
    let ra = s2
        .logit_diff_with_conditional_dla(&p_a, "t14", "t15", Some(&always_trigger))
        .unwrap();
    let rb = s2
        .logit_diff_with_conditional_dla(&p_b, "t14", "t15", Some(&always_trigger))
        .unwrap();
    assert_eq!(ra.resume_layer, Some(2));
    assert_eq!(rb.resume_layer, Some(2));
    let da = ra.dla.as_ref().unwrap();
    let db = rb.dla.as_ref().unwrap();
    assert_eq!(da.resume_layer, Some(2));
    assert_eq!(db.resume_layer, Some(2));
    assert_eq!(
        da.exact_logit_diff.to_bits(),
        exp_a.exact_logit_diff.to_bits()
    );
    assert_eq!(da.layers, exp_a.layers);
    assert_eq!(da.top_columns, exp_a.top_columns);
    assert_eq!(da.top_heads, exp_a.top_heads);
    assert_eq!(
        db.exact_logit_diff.to_bits(),
        exp_b.exact_logit_diff.to_bits()
    );
    assert_eq!(db.layers, exp_b.layers);
    assert_eq!(db.top_columns, exp_b.top_columns);
    assert_eq!(db.top_heads, exp_b.top_heads);
}

#[test]
fn prefix_trie_child_preserves_deeper_ephemeral_tap_and_exact_dla() {
    let (_tmp, vindex) = build_4layer_hybrid_fixture();
    let dir = tempfile::tempdir().unwrap();
    let base_cache = dir.path().join("base_cache");

    // Overlay editing L1+L3 so `resume_layer = 1`, while conditional DLA targets only `L3`.
    // Prompt A has NO conditional DLA (like `TOOL_PATH_ROOT_GUARD`), snapshotting the shared
    // prefix KV at `start_layer = 1`. Prompt B shares the prefix (`prefix_len > 0`) and MUST
    // capture the `L3` suffix ephemeral tap (`SuffixWithKv`) so triggered DLA resumes at `L3`
    // (NOT `L1`) with bit-exact parity!
    let mut ov1_shard = ShardBuilder::new();
    push_bf16(
        &mut ov1_shard,
        "model.layers.1.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &lcg_values(HIDDEN * INTERMEDIATE, 8111),
    );
    push_bf16(
        &mut ov1_shard,
        "model.layers.3.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &lcg_values(HIDDEN * INTERMEDIATE, 8222),
    );
    let ov_l1 = dir.path().join("ov_l1");
    std::fs::create_dir_all(&ov_l1).unwrap();
    ov1_shard.write(&ov_l1);
    let ov_prime = write_w2_overlay(dir.path(), "ov_prime", 1, 8333);

    let p_a = "t1 t2 t3 t4 t5 t6 t7 t8 t9".to_string();
    let p_b = "t1 t2 t3 t4 t5 t6 t7 t8 t10 t11".to_string();

    // Standalone exact ground truth for p_b on L3 (plain DLA and DIFF DLA).
    let mut ref_sess = Session::new();
    ref_sess
        .execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    ref_sess
        .execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l1))).unwrap())
        .unwrap();
    let exp_plain = ref_sess
        .dla(
            &p_b,
            "t14",
            "t15",
            Some(&CaptureLayers::One(3)),
            Some(6),
            Some(4),
            None,
        )
        .unwrap();
    let exp_diff = ref_sess
        .diff_dla(
            &p_b,
            "t14",
            "t15",
            Some(&CaptureLayers::One(3)),
            Some(6),
            Some(4),
            None,
        )
        .unwrap();

    // Prime L1 base disk cache.
    let mut primer = Session::new();
    primer.set_base_cache_dir(Some(base_cache.clone()));
    primer
        .execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    primer
        .execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_prime))).unwrap())
        .unwrap();
    let _ = primer.logit_diff(&p_a, "t14", "t15").unwrap();
    let _ = primer.logit_diff(&p_b, "t14", "t15").unwrap();

    let trig_l3 = ConditionalDlaSpec {
        op: ThresholdOp::Gt,
        threshold: -1e6,
        band_tol: None,
        layers: Some(CaptureLayers::One(3)),
        top_columns: Some(6),
        top_heads: Some(4),
        top_channels: None,
    };

    // 1. Plain `logit_diff` with warm L1 resume + prefix_len > 0 child hitting L3 ephemeral tap.
    let mut s_plain = Session::new();
    s_plain.set_base_cache_dir(Some(base_cache.clone()));
    s_plain
        .execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    s_plain
        .execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l1))).unwrap())
        .unwrap();
    let plan = s_plain.plan_batch_prefix_trie(&[&p_a, &p_b]).unwrap();
    s_plain.set_planned_prefixes(plan.shared_prefixes.into_iter().map(|(p, _)| p).collect());
    let _ = s_plain.logit_diff(&p_a, "t14", "t15").unwrap();
    let rb = s_plain
        .logit_diff_with_conditional_dla(&p_b, "t14", "t15", Some(&trig_l3))
        .unwrap();
    assert_eq!(rb.resume_layer, Some(1));
    let db = rb.dla.as_ref().expect("L3 conditional DLA must trigger");
    assert_eq!(
        db.resume_layer,
        Some(3),
        "prefix_len > 0 child must resume DLA at tapped L3, not fall back to L1"
    );
    assert_eq!(
        db.exact_logit_diff.to_bits(),
        exp_plain.exact_logit_diff.to_bits()
    );
    assert_eq!(db.layers, exp_plain.layers);
    assert_eq!(db.top_columns, exp_plain.top_columns);
    assert_eq!(db.top_heads, exp_plain.top_heads);

    // 2. `diff_logit_diff` on a fresh ref_cache (so `ov_l1` isn't already `candidate_cached`
    //    from Part 1) sharing the warm L1 `base_cache` + prefix_len > 0 child hitting L3 tap.
    let ref_cache_diff = dir.path().join("ref_cache_diff");
    let mut s_diff = Session::new();
    s_diff.set_base_cache_dir(Some(base_cache));
    s_diff.set_ref_cache_dir(Some(ref_cache_diff));
    s_diff
        .execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    s_diff
        .execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_l1))).unwrap())
        .unwrap();
    let plan = s_diff.plan_batch_prefix_trie(&[&p_a, &p_b]).unwrap();
    s_diff.set_planned_prefixes(plan.shared_prefixes.into_iter().map(|(p, _)| p).collect());
    let _ = s_diff.diff_logit_diff(&p_a, "t14", "t15").unwrap();
    let rdb = s_diff
        .diff_logit_diff_with_conditional_dla(&p_b, "t14", "t15", Some(&trig_l3))
        .unwrap();
    assert_eq!(rdb.resume_layer, Some(1));
    let ddb = rdb
        .dla
        .as_ref()
        .expect("L3 conditional DIFF DLA must trigger");
    assert_eq!(
        ddb.resume_layer,
        Some(3),
        "prefix_len > 0 child in DIFF LOGIT DIFF must resume Cand DLA at tapped L3"
    );
    assert_eq!(
        ddb.candidate_logit_diff.to_bits(),
        exp_diff.candidate_logit_diff.to_bits()
    );
    assert_eq!(ddb.layer_deltas, exp_diff.layer_deltas);
    assert_eq!(ddb.head_deltas, exp_diff.head_deltas);
    assert_eq!(ddb.column_deltas, exp_diff.column_deltas);
}
