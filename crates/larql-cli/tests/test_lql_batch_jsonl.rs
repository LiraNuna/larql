//! Integration test for `larql lql --json` and `larql lql --prompts-jsonl <file>` through the real binary.

use std::process::Command;

use larql_vindex::format::vindex3::encode::checkpoint::encode_checkpoint;
use larql_vindex::format::vindex3::fixtures::{lcg_values, norm_values, ShardBuilder};

const HIDDEN: usize = 16;
const INTERMEDIATE: usize = 24;
const VOCAB: usize = 32;
const Q_HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 4;
const CONV_L_CACHE: usize = 3;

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
fn lql_json_flag_and_prompts_jsonl_run_raw_probes_without_escaping() {
    let (dir, vindex) = build_fixture();
    let jsonl = dir.path().join("probes.jsonl");
    let lines = [
        serde_json::json!({
            "id": "p_dla",
            "op": "dla",
            "prompt": "alpha \"quoted\"\nbeta",
            "for": "gamma",
            "vs": 1,
            "layers": "0..2",
            "top_heads": 2,
            "top_neurons": 4
        })
        .to_string(),
        serde_json::json!({
            "id": "p_diff",
            "op": "diff_dla",
            "prompt": "alpha beta",
            "for": 3,
            "vs": 1,
            "layers": [0, 1],
            "top_heads": 2
        })
        .to_string(),
        serde_json::json!({
            "id": "p_infer",
            "op": "infer",
            "prompt": "alpha beta",
            "top": 3
        })
        .to_string(),
    ];
    std::fs::write(&jsonl, lines.join("\n")).unwrap();

    let setup = format!(
        r#"USE "{}";"#,
        vindex.display().to_string().replace('\\', "\\\\")
    );

    // 1. Test --json shorthand flag on regular LQL statement
    let out_json = Command::new(env!("CARGO_BIN_EXE_larql"))
        .env("LARQL_VERIFIER", "")
        .args([
            "lql",
            "--json",
            &format!(r#"{setup} INFER "alpha beta" TOP 3;"#),
        ])
        .output()
        .expect("runs larql --json");
    assert_eq!(out_json.status.code(), Some(0));
    let parsed_json: serde_json::Value = serde_json::from_slice(&out_json.stdout).unwrap();
    assert_eq!(parsed_json["ok"], serde_json::json!(true));
    assert_eq!(
        parsed_json["results"][1]["statement"],
        serde_json::json!("INFER")
    );

    // 2. Test --prompts-jsonl batch execution
    let out_batch = Command::new(env!("CARGO_BIN_EXE_larql"))
        .env("LARQL_VERIFIER", "")
        .args(["lql", "--prompts-jsonl", jsonl.to_str().unwrap(), &setup])
        .output()
        .expect("runs larql --prompts-jsonl");
    assert_eq!(
        out_batch.status.code(),
        Some(0),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out_batch.stdout),
        String::from_utf8_lossy(&out_batch.stderr)
    );
    let doc: serde_json::Value = serde_json::from_slice(&out_batch.stdout).unwrap();
    assert_eq!(doc["ok"], serde_json::json!(true));
    let probes = doc["probes"].as_array().unwrap();
    assert_eq!(probes.len(), 3);
    assert_eq!(probes[0]["id"], serde_json::json!("p_dla"));
    assert_eq!(probes[0]["data"]["top_heads"].as_array().unwrap().len(), 2);
    assert_eq!(probes[1]["id"], serde_json::json!("p_diff"));
    assert_eq!(
        probes[1]["data"]["delta_logit_diff"],
        serde_json::json!(0.0)
    );
    assert_eq!(probes[2]["id"], serde_json::json!("p_infer"));
    assert_eq!(probes[2]["data"]["top"].as_array().unwrap().len(), 3);
    let stderr_str = String::from_utf8_lossy(&out_batch.stderr);
    assert!(
        stderr_str.contains("[larql 1/3] p_dla (dla)"),
        "expected stderr progress line, got: {stderr_str}"
    );
    assert!(
        stderr_str.contains("[larql 2/3] p_diff (diff_dla)"),
        "expected stderr progress line 2, got: {stderr_str}"
    );
    assert!(
        stderr_str.contains("[larql 3/3] p_infer (infer)"),
        "expected stderr progress line 3, got: {stderr_str}"
    );

    // 3. Test --base-cache + in-memory restore_from_base / scale_delta / reset_patches end-to-end
    let ov_dir = dir.path().join("ov_l1");
    std::fs::create_dir_all(&ov_dir).unwrap();
    let mut ov = ShardBuilder::new();
    push_bf16(
        &mut ov,
        "model.layers.1.self_attn.o_proj.weight",
        &[HIDDEN, Q_HEADS * HEAD_DIM],
        &lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, 5555),
    );
    ov.write(&ov_dir);

    let cache_dir = dir.path().join("base_cache");
    let jsonl2 = dir.path().join("counterfactual.jsonl");
    let cf_lines = [
        serde_json::json!({
            "id": "mount",
            "op": "overlay_safetensors",
            "path": ov_dir.to_str().unwrap()
        })
        .to_string(),
        serde_json::json!({
            "id": "orig_diff",
            "op": "diff_logit_diff",
            "prompt": "alpha beta",
            "for": "gamma",
            "vs": "alpha"
        })
        .to_string(),
        serde_json::json!({
            "id": "scale_h0",
            "op": "scale_delta",
            "scale": 0.5,
            "layer": 1,
            "head": 0
        })
        .to_string(),
        serde_json::json!({
            "id": "restore_all",
            "op": "restore_from_base",
            "layer": 1,
            "heads": [0, 1, 2, 3]
        })
        .to_string(),
        serde_json::json!({
            "id": "at_base",
            "op": "diff_logit_diff",
            "prompt": "alpha beta",
            "for": "gamma",
            "vs": "alpha"
        })
        .to_string(),
        serde_json::json!({
            "id": "reset",
            "op": "reset_patches"
        })
        .to_string(),
        serde_json::json!({
            "id": "after_reset",
            "op": "diff_logit_diff",
            "prompt": "alpha beta",
            "for": "gamma",
            "vs": "alpha"
        })
        .to_string(),
    ];
    std::fs::write(&jsonl2, cf_lines.join("\n")).unwrap();

    // Run 1 populates --base-cache
    let run1 = Command::new(env!("CARGO_BIN_EXE_larql"))
        .env("LARQL_VERIFIER", "")
        .args([
            "lql",
            "--base-cache",
            cache_dir.to_str().unwrap(),
            "--prompts-jsonl",
            jsonl2.to_str().unwrap(),
            &setup,
        ])
        .output()
        .expect("runs larql run1");
    assert_eq!(
        run1.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&run1.stderr)
    );
    let doc1: serde_json::Value = serde_json::from_slice(&run1.stdout).unwrap();
    assert_eq!(doc1["ok"], serde_json::json!(true));
    let p1 = doc1["probes"].as_array().unwrap();
    assert_eq!(p1[1]["data"]["base_cached"], serde_json::json!(false));
    assert_eq!(p1[1]["data"]["resume_layer"], serde_json::json!(1));
    assert_eq!(
        p1[3]["data"]["overlaid_tensors_remaining"],
        serde_json::json!(0)
    );
    assert_eq!(p1[4]["data"]["delta_logit_diff"], serde_json::json!(0.0));
    assert_eq!(p1[5]["data"]["reset"], serde_json::json!(true));
    assert_eq!(
        p1[6]["data"]["candidate_logit_diff"],
        p1[1]["data"]["candidate_logit_diff"]
    );

    // Run 2 hits --base-cache across separate CLI process!
    let run2 = Command::new(env!("CARGO_BIN_EXE_larql"))
        .env("LARQL_VERIFIER", "")
        .args([
            "lql",
            "--base-cache",
            cache_dir.to_str().unwrap(),
            "--prompts-jsonl",
            jsonl2.to_str().unwrap(),
            &setup,
        ])
        .output()
        .expect("runs larql run2");
    assert_eq!(run2.status.code(), Some(0));
    let doc2: serde_json::Value = serde_json::from_slice(&run2.stdout).unwrap();
    let p2 = doc2["probes"].as_array().unwrap();
    assert_eq!(p2[1]["data"]["base_cached"], serde_json::json!(true));
    assert_eq!(p2[1]["data"]["candidate_cached"], serde_json::json!(true));
    assert_eq!(
        p2[1]["data"]["candidate_logit_diff"],
        p1[1]["data"]["candidate_logit_diff"]
    );
}

#[test]
fn prompts_jsonl_plans_prefix_trie_within_segments_and_preserves_output_order() {
    let (dir, vindex) = build_fixture();
    let ov_dir = dir.path().join("ov_trie");
    std::fs::create_dir_all(&ov_dir).unwrap();
    let mut ov = ShardBuilder::new();
    push_bf16(
        &mut ov,
        "model.layers.1.self_attn.o_proj.weight",
        &[HIDDEN, Q_HEADS * HEAD_DIM],
        &lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, 6666),
    );
    ov.write(&ov_dir);

    let p_a1 = "alpha beta gamma tok4 tok5 tok6 tok10 tok11";
    let p_other = "tok20 tok21 tok22 tok23";
    let p_a2 = "alpha beta gamma tok4 tok5 tok6 tok12 tok13";

    let jsonl = dir.path().join("trie_batch.jsonl");
    let lines = [
        serde_json::json!({
            "id": "base_a1", "op": "logit_diff", "prompt": p_a1, "for": "gamma", "vs": "alpha"
        })
        .to_string(),
        serde_json::json!({
            "id": "base_other", "op": "logit_diff", "prompt": p_other, "for": "gamma", "vs": "alpha"
        })
        .to_string(),
        serde_json::json!({
            "id": "base_a2", "op": "logit_diff", "prompt": p_a2, "for": "gamma", "vs": "alpha"
        })
        .to_string(),
        serde_json::json!({
            "id": "mount_ov", "op": "overlay_safetensors", "path": ov_dir.to_str().unwrap()
        })
        .to_string(),
        serde_json::json!({
            "id": "ov_a1", "op": "logit_diff", "prompt": p_a1, "for": "gamma", "vs": "alpha"
        })
        .to_string(),
        serde_json::json!({
            "id": "ov_other", "op": "logit_diff", "prompt": p_other, "for": "gamma", "vs": "alpha"
        })
        .to_string(),
        serde_json::json!({
            "id": "ov_a2", "op": "logit_diff", "prompt": p_a2, "for": "gamma", "vs": "alpha"
        })
        .to_string(),
    ];
    std::fs::write(&jsonl, lines.join("\n")).unwrap();

    let setup = format!(
        r#"USE "{}";"#,
        vindex.display().to_string().replace('\\', "\\\\")
    );
    let out = Command::new(env!("CARGO_BIN_EXE_larql"))
        .env("LARQL_VERIFIER", "")
        .args(["lql", "--prompts-jsonl", jsonl.to_str().unwrap(), &setup])
        .output()
        .expect("runs larql trie batch");
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr_str = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr_str.contains("[larql trie] planned 3 probes -> 1 shared LCP node(s)"),
        "expected upfront prefix-trie planning stderr log, got: {stderr_str}"
    );
    let doc: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(doc["ok"], serde_json::json!(true));
    let probes = doc["probes"].as_array().unwrap();
    let ids: Vec<&str> = probes.iter().map(|p| p["id"].as_str().unwrap()).collect();
    assert_eq!(
        ids,
        vec![
            "base_a1",
            "base_other",
            "base_a2",
            "mount_ov",
            "ov_a1",
            "ov_other",
            "ov_a2"
        ],
        "output order must match original JSONL order across barrier"
    );
    // Barrier respected: pre-mount probes ran on Base, post-mount probes ran on Overlay!
    assert_eq!(
        probes[0]["data"]["executes_patched"],
        serde_json::json!(false)
    );
    assert_eq!(
        probes[2]["data"]["executes_patched"],
        serde_json::json!(false)
    );
    assert_eq!(
        probes[4]["data"]["executes_patched"],
        serde_json::json!(true)
    );
    assert_eq!(
        probes[6]["data"]["executes_patched"],
        serde_json::json!(true)
    );
    assert_ne!(
        probes[0]["data"]["logit_diff"],
        probes[4]["data"]["logit_diff"]
    );
}

#[test]
fn prompts_jsonl_conditional_dla_triggers_only_on_breach() {
    let (dir, vindex) = build_fixture();
    let jsonl = dir.path().join("cond_dla.jsonl");
    let lines = [
        serde_json::json!({
            "id": "skip_probe",
            "op": "logit_diff",
            "prompt": "alpha beta",
            "for": "gamma",
            "vs": "alpha",
            "dla_if": {
                "op": "lt",
                "threshold": -1000.0,
                "layers": [1],
                "top_heads": 2,
                "top_neurons": 4
            }
        })
        .to_string(),
        serde_json::json!({
            "id": "hit_probe",
            "op": "logit_diff",
            "prompt": "alpha beta",
            "for": "gamma",
            "vs": "alpha",
            "dla_if": {
                "op": "gt",
                "threshold": -1000.0,
                "layers": [1],
                "top_heads": 2,
                "top_neurons": 4
            }
        })
        .to_string(),
    ];
    std::fs::write(&jsonl, lines.join("\n")).unwrap();
    let setup = format!(
        r#"USE "{}";"#,
        vindex.display().to_string().replace('\\', "\\\\")
    );
    let out = Command::new(env!("CARGO_BIN_EXE_larql"))
        .env("LARQL_VERIFIER", "")
        .args(["lql", "--prompts-jsonl", jsonl.to_str().unwrap(), &setup])
        .output()
        .expect("runs larql --prompts-jsonl with dla_if");
    assert_eq!(
        out.status.code(),
        Some(0),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let doc: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(doc["ok"], serde_json::json!(true));
    let probes = doc["probes"].as_array().unwrap();
    assert_eq!(probes.len(), 2);
    assert!(probes[0]["data"].get("dla").is_none());
    let dla = probes[1]["data"]["dla"]
        .as_object()
        .expect("hit_probe should include inline dla payload");
    assert_eq!(dla["top_heads"].as_array().unwrap().len(), 2);
    assert_eq!(dla["top_columns"].as_array().unwrap().len(), 4);
    let stderr_str = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr_str.contains("dla=triggered"),
        "expected dla=triggered in stderr progress, got: {stderr_str}"
    );
}

#[test]
fn prompts_jsonl_overlay_safetensors_attaches_inline_assert_frozen_telemetry() {
    let (dir, vindex) = build_fixture();
    let ov_dir = dir.path().join("ov_l1");
    std::fs::create_dir_all(&ov_dir).unwrap();
    let mut shard = ShardBuilder::new();
    let bytes = larql_models::quant::half::encode_bf16(&lcg_values(HIDDEN * INTERMEDIATE, 4444));
    shard.push_bytes(
        "model.layers.1.feed_forward.w2.weight",
        "BF16",
        &[HIDDEN, INTERMEDIATE],
        &bytes,
    );
    shard.write(&ov_dir);

    let jsonl = dir.path().join("frozen.jsonl");
    let lines = [
        serde_json::json!({
            "id": "mount_pass",
            "op": "overlay_safetensors",
            "path": ov_dir.to_str().unwrap(),
            "assert_frozen": {
                "layers": [0],
                "embeddings": true,
                "norms": true,
                "ballast": true
            }
        })
        .to_string(),
        serde_json::json!({
            "id": "check_fail",
            "op": "assert_frozen",
            "assert_frozen": {
                "ffn_layers": [1]
            }
        })
        .to_string(),
    ];
    std::fs::write(&jsonl, lines.join("\n")).unwrap();
    let setup = format!(
        r#"USE "{}";"#,
        vindex.display().to_string().replace('\\', "\\\\")
    );
    let out = Command::new(env!("CARGO_BIN_EXE_larql"))
        .env("LARQL_VERIFIER", "")
        .args(["lql", "--prompts-jsonl", jsonl.to_str().unwrap(), &setup])
        .output()
        .expect("runs larql --prompts-jsonl with assert_frozen");
    assert_eq!(
        out.status.code(),
        Some(0),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let doc: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(doc["ok"], serde_json::json!(true));
    let probes = doc["probes"].as_array().unwrap();
    assert_eq!(probes[0]["data"]["frozen_ok"], serde_json::json!(true));
    assert_eq!(
        probes[0]["data"]["frozen_violations"]
            .as_array()
            .unwrap()
            .len(),
        0
    );
    assert!(
        probes[0]["data"]["per_tensor_norms"]
            .as_object()
            .unwrap()
            .len()
            == 1
    );
    assert_eq!(probes[1]["data"]["ok"], serde_json::json!(false));
    assert_eq!(
        probes[1]["data"]["violations"][0]["category"],
        serde_json::json!("ffn")
    );
}

#[test]
fn prompts_jsonl_diff_attn_reports_named_span_masses() {
    let (dir, vindex) = build_fixture();
    let jsonl = dir.path().join("attn_spans.jsonl");
    let lines = [serde_json::json!({
        "id": "attn_cwd",
        "op": "diff_attn",
        "prompt": "alpha beta gamma alpha",
        "layer": 1,
        "heads": [0],
        "position": -1,
        "top_k": 3,
        "spans": [
            {"name": "cwd", "start": 0, "end": 2},
            {"name": "tail", "start": 2, "end": 4}
        ]
    })
    .to_string()];
    std::fs::write(&jsonl, lines.join("\n")).unwrap();
    let setup = format!(
        r#"USE "{}";"#,
        vindex.display().to_string().replace('\\', "\\\\")
    );
    let out = Command::new(env!("CARGO_BIN_EXE_larql"))
        .env("LARQL_VERIFIER", "")
        .args(["lql", "--prompts-jsonl", jsonl.to_str().unwrap(), &setup])
        .output()
        .expect("runs larql --prompts-jsonl diff_attn with spans");
    assert_eq!(
        out.status.code(),
        Some(0),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let doc: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(doc["ok"], serde_json::json!(true));
    let spans = doc["probes"][0]["data"]["heads"][0]["span_masses"]
        .as_array()
        .expect("span_masses array");
    assert_eq!(spans.len(), 2);
    assert_eq!(spans[0]["name"], serde_json::json!("cwd"));
    let sum = spans[0]["ref_mass"].as_f64().unwrap() + spans[1]["ref_mass"].as_f64().unwrap();
    assert!(
        (sum - 1.0).abs() < 1e-4,
        "expected partition mass ~1.0, got {sum}"
    );
}
