//! Integration tests for `larql lql --prompts-jsonl --batch-workers <N>` parallel
//! independent prefix-trie subtree execution.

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

    let ov_dir = dir.path().join("ov_l1");
    std::fs::create_dir_all(&ov_dir).unwrap();
    let mut ov = ShardBuilder::new();
    push_bf16(
        &mut ov,
        "model.layers.1.self_attn.o_proj.weight",
        &[HIDDEN, Q_HEADS * HEAD_DIM],
        &lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, 7777),
    );
    ov.write(&ov_dir);
    (dir, vindex, ov_dir)
}

#[test]
fn batch_workers_matches_serial_bit_for_bit_and_preserves_order_and_streaming() {
    let (dir, vindex, ov_dir) = build_fixture();
    let jsonl = dir.path().join("parallel_probes.jsonl");

    let p_a1 = "alpha beta gamma tok4 tok5 tok6 tok10 tok11";
    let p_a2 = "alpha beta gamma tok4 tok5 tok6 tok12 tok13";
    let p_b1 = "tok14 tok15 tok16 tok17 tok18 tok19 tok20";
    let p_c1 = "tok21 tok22 tok23 tok24 tok25";

    let lines = [
        serde_json::json!({
            "id": "mount_ov", "op": "overlay_safetensors", "path": ov_dir.to_str().unwrap()
        })
        .to_string(),
        serde_json::json!({
            "id": "p_a1",
            "op": "diff_logit_diff",
            "prompt": p_a1,
            "for": "gamma",
            "vs": "alpha",
            "attn_spans": {
                "layer": 1,
                "heads": [0],
                "top_k": 4,
                "spans": [{"name": "prefix", "start": 0, "end": 4}]
            }
        })
        .to_string(),
        serde_json::json!({
            "id": "p_b1",
            "op": "diff_logit_diff",
            "prompt": p_b1,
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
        serde_json::json!({
            "id": "p_a2",
            "op": "diff_logit_diff",
            "prompt": p_a2,
            "for": "gamma",
            "vs": "alpha"
        })
        .to_string(),
        serde_json::json!({
            "id": "p_c1",
            "op": "logit_diff",
            "prompt": p_c1,
            "for": "gamma",
            "vs": "alpha"
        })
        .to_string(),
    ];
    std::fs::write(&jsonl, lines.join("\n")).unwrap();

    let setup = format!(
        r#"USE "{}";"#,
        vindex.display().to_string().replace('\\', "\\\\")
    );
    let cache_dir = dir.path().join("base_cache");

    // 1. Serial baseline (`--batch-workers 1`).
    let out_serial = Command::new(env!("CARGO_BIN_EXE_larql"))
        .env("LARQL_VERIFIER", "")
        .args([
            "lql",
            "--batch-workers",
            "1",
            "--prompts-jsonl",
            jsonl.to_str().unwrap(),
            &setup,
        ])
        .output()
        .expect("runs serial batch");
    assert_eq!(out_serial.status.code(), Some(0));
    let doc_serial: serde_json::Value = serde_json::from_slice(&out_serial.stdout).unwrap();

    // 2. Parallel (`--batch-workers 3`) with persistent `--base-cache`.
    let out_par = Command::new(env!("CARGO_BIN_EXE_larql"))
        .env("LARQL_VERIFIER", "")
        .args([
            "lql",
            "--batch-workers",
            "3",
            "--base-cache",
            cache_dir.to_str().unwrap(),
            "--prompts-jsonl",
            jsonl.to_str().unwrap(),
            &setup,
        ])
        .output()
        .expect("runs parallel batch");
    assert_eq!(
        out_par.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out_par.stderr)
    );
    let stderr_par = String::from_utf8_lossy(&out_par.stderr);
    assert!(
        stderr_par.contains("3 subtrees (workers=3)"),
        "expected parallel subtree log in stderr, got: {stderr_par}"
    );
    let doc_par: serde_json::Value = serde_json::from_slice(&out_par.stdout).unwrap();
    assert_eq!(doc_par["ok"], serde_json::json!(true));

    let ps = doc_serial["probes"].as_array().unwrap();
    let pp = doc_par["probes"].as_array().unwrap();
    assert_eq!(ps.len(), pp.len());
    for i in 0..ps.len() {
        assert_eq!(pp[i]["id"], ps[i]["id"], "output order changed at {i}");
        if (1..=3).contains(&i) {
            assert_eq!(
                pp[i]["data"]["candidate_logit_diff"], ps[i]["data"]["candidate_logit_diff"],
                "candidate_logit_diff mismatch at {i}"
            );
            assert_eq!(
                pp[i]["data"]["base_logit_diff"], ps[i]["data"]["base_logit_diff"],
                "base_logit_diff mismatch at {i}"
            );
        }
    }
    assert_eq!(
        pp[1]["data"]["attn"]["heads"][0]["span_masses"][0]["candidate_mass"],
        ps[1]["data"]["attn"]["heads"][0]["span_masses"][0]["candidate_mass"]
    );
    assert_eq!(
        pp[2]["data"]["dla"]["delta_logit_diff"],
        ps[2]["data"]["dla"]["delta_logit_diff"]
    );
    assert_eq!(pp[4]["data"]["logit_diff"], ps[4]["data"]["logit_diff"]);

    // 3. Streaming mode (`--stream-jsonl --batch-workers 3`) emits clean NDJSON lines + summary.
    let out_stream = Command::new(env!("CARGO_BIN_EXE_larql"))
        .env("LARQL_VERIFIER", "")
        .args([
            "lql",
            "--stream-jsonl",
            "--batch-workers",
            "3",
            "--base-cache",
            cache_dir.to_str().unwrap(),
            "--prompts-jsonl",
            jsonl.to_str().unwrap(),
            &setup,
        ])
        .output()
        .expect("runs parallel stream batch");
    assert_eq!(out_stream.status.code(), Some(0));
    let stream_lines: Vec<serde_json::Value> = String::from_utf8_lossy(&out_stream.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("valid NDJSON line"))
        .collect();
    // 5 probe items + 1 trailing `_summary` line = 6 lines.
    assert_eq!(stream_lines.len(), 6);
    assert_eq!(stream_lines[5]["_summary"], serde_json::json!(true));
    assert_eq!(stream_lines[5]["ok"], serde_json::json!(true));
    assert_eq!(stream_lines[5]["errors"], serde_json::json!(0));

    // 4. Adjacent non-parallel op (`infer`) must NOT disable parallelism on preceding probes.
    let mixed_jsonl = dir.path().join("mixed_parallel.jsonl");
    let mixed_lines = [
        serde_json::json!({
            "id": "m1", "op": "logit_diff", "prompt": p_a1, "for": "gamma", "vs": "alpha"
        })
        .to_string(),
        serde_json::json!({
            "id": "m2", "op": "logit_diff", "prompt": p_b1, "for": "gamma", "vs": "alpha"
        })
        .to_string(),
        serde_json::json!({
            "id": "m3", "op": "infer", "prompt": p_c1, "top": 2
        })
        .to_string(),
    ];
    std::fs::write(&mixed_jsonl, mixed_lines.join("\n")).unwrap();
    let out_mixed = Command::new(env!("CARGO_BIN_EXE_larql"))
        .env("LARQL_VERIFIER", "")
        .args([
            "lql",
            "--batch-workers",
            "2",
            "--prompts-jsonl",
            mixed_jsonl.to_str().unwrap(),
            &setup,
        ])
        .output()
        .expect("runs mixed parallel batch");
    assert_eq!(out_mixed.status.code(), Some(0));
    let mixed_stderr = String::from_utf8_lossy(&out_mixed.stderr);
    assert!(
        mixed_stderr.contains("2 subtrees (workers=2)"),
        "expected mixed segment to keep logit_diff parallel, got: {mixed_stderr}"
    );

    // 5. Invalid `--batch-workers 0` must fail closed at CLI parsing.
    let out_zero = Command::new(env!("CARGO_BIN_EXE_larql"))
        .env("LARQL_VERIFIER", "")
        .args([
            "lql",
            "--batch-workers",
            "0",
            "--prompts-jsonl",
            mixed_jsonl.to_str().unwrap(),
            &setup,
        ])
        .output()
        .expect("runs invalid batch-workers 0");
    assert_ne!(out_zero.status.code(), Some(0));
}
