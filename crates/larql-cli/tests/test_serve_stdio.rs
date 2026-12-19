//! End-to-end tests for `larql serve-stdio` persistent stdin/stdout JSON-RPC 2.0 / NDJSON worker.

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

use larql_vindex::format::vindex3::encode::checkpoint::encode_checkpoint;
use larql_vindex::format::vindex3::fixtures::{lcg_values, norm_values, ShardBuilder};
use serde_json::{json, Value};

const HIDDEN: usize = 16;
const INTERMEDIATE: usize = 24;
const VOCAB: usize = 32;
const Q_HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 4;

fn push_bf16(shard: &mut ShardBuilder, name: &str, shape: &[usize], values: &[f32]) {
    let bytes = larql_models::quant::half::encode_bf16(values);
    shard.push_bytes(name, "BF16", shape, &bytes);
}

fn build_fixture() -> (tempfile::TempDir, std::path::PathBuf, std::path::PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let ckpt = dir.path().join("ckpt");
    std::fs::create_dir_all(&ckpt).unwrap();

    let config = json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "torch_dtype": "bfloat16",
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": 2,
        "num_attention_heads": Q_HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "vocab_size": VOCAB,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": true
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
        "model.norm.weight",
        &[HIDDEN],
        &norm_values(HIDDEN, 2),
    );
    for l in 0..2 {
        let p = format!("model.layers.{l}");
        let seed = (l as u64 + 1) * 100;
        push_bf16(
            &mut shard,
            &format!("{p}.input_layernorm.weight"),
            &[HIDDEN],
            &norm_values(HIDDEN, seed + 1),
        );
        push_bf16(
            &mut shard,
            &format!("{p}.post_attention_layernorm.weight"),
            &[HIDDEN],
            &norm_values(HIDDEN, seed + 2),
        );
        push_bf16(
            &mut shard,
            &format!("{p}.self_attn.q_proj.weight"),
            &[Q_HEADS * HEAD_DIM, HIDDEN],
            &lcg_values(Q_HEADS * HEAD_DIM * HIDDEN, seed + 3),
        );
        push_bf16(
            &mut shard,
            &format!("{p}.self_attn.k_proj.weight"),
            &[KV_HEADS * HEAD_DIM, HIDDEN],
            &lcg_values(KV_HEADS * HEAD_DIM * HIDDEN, seed + 4),
        );
        push_bf16(
            &mut shard,
            &format!("{p}.self_attn.v_proj.weight"),
            &[KV_HEADS * HEAD_DIM, HIDDEN],
            &lcg_values(KV_HEADS * HEAD_DIM * HIDDEN, seed + 5),
        );
        push_bf16(
            &mut shard,
            &format!("{p}.self_attn.o_proj.weight"),
            &[HIDDEN, Q_HEADS * HEAD_DIM],
            &lcg_values(HIDDEN * Q_HEADS * HEAD_DIM, seed + 6),
        );
        push_bf16(
            &mut shard,
            &format!("{p}.mlp.gate_proj.weight"),
            &[INTERMEDIATE, HIDDEN],
            &lcg_values(INTERMEDIATE * HIDDEN, seed + 7),
        );
        push_bf16(
            &mut shard,
            &format!("{p}.mlp.up_proj.weight"),
            &[INTERMEDIATE, HIDDEN],
            &lcg_values(INTERMEDIATE * HIDDEN, seed + 8),
        );
        push_bf16(
            &mut shard,
            &format!("{p}.mlp.down_proj.weight"),
            &[HIDDEN, INTERMEDIATE],
            &lcg_values(HIDDEN * INTERMEDIATE, seed + 9),
        );
    }
    shard.write(&ckpt);

    let mut vocab = serde_json::Map::new();
    for id in 0..VOCAB {
        let tok = match id {
            0 => "<bos>".to_string(),
            other => format!("w{other}"),
        };
        vocab.insert(tok, json!(id));
    }
    let tokenizer = json!({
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

    // Also build a 1-tensor layer-1 overlay
    let ov_dir = dir.path().join("ov_l1");
    std::fs::create_dir_all(&ov_dir).unwrap();
    let mut ov_shard = ShardBuilder::new();
    push_bf16(
        &mut ov_shard,
        "model.layers.1.mlp.down_proj.weight",
        &[HIDDEN, INTERMEDIATE],
        &lcg_values(HIDDEN * INTERMEDIATE, 9999),
    );
    ov_shard.write(&ov_dir);

    (dir, vindex, ov_dir)
}

#[test]
fn serve_stdio_handles_rpc_batch_shorthand_config_errors_and_shutdown() {
    let (dir, vindex, ov_dir) = build_fixture();
    let base_cache = dir.path().join("base_cache");

    let mut child = Command::new(env!("CARGO_BIN_EXE_larql"))
        .env("LARQL_VERIFIER", "")
        .args([
            "serve-stdio",
            vindex.to_str().unwrap(),
            "--representation-source",
            "stored",
            "--base-cache",
            base_cache.to_str().unwrap(),
            "--batch-workers",
            "2",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn larql serve-stdio");

    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    let send_recv = |stdin: &mut std::process::ChildStdin,
                     stdout: &mut BufReader<std::process::ChildStdout>,
                     line: &str|
     -> Value {
        writeln!(stdin, "{line}").unwrap();
        stdin.flush().unwrap();
        let mut resp = String::new();
        let n = stdout.read_line(&mut resp).unwrap();
        assert!(n > 0, "worker closed stdout unexpectedly");
        serde_json::from_str(&resp).unwrap_or_else(|e| panic!("non-JSON stdout line `{resp}`: {e}"))
    };

    // 1. JSON-RPC ping
    let r = send_recv(
        &mut stdin,
        &mut stdout,
        &json!({"jsonrpc": "2.0", "id": 1, "method": "ping"}).to_string(),
    );
    assert_eq!(r["id"], json!(1));
    assert_eq!(r["result"]["ok"], json!(true));
    assert_eq!(r["result"]["sim_bf16"], json!(false));
    assert_eq!(r["result"]["batch_workers"], json!(2));

    // 2. Malformed JSON -> -32700 error, worker survives!
    let r = send_recv(&mut stdin, &mut stdout, "{not valid json");
    assert_eq!(r["error"]["code"], json!(-32700));

    // 3. Unknown method -> -32601 error, worker survives!
    let r = send_recv(
        &mut stdin,
        &mut stdout,
        &json!({"jsonrpc": "2.0", "id": 2, "method": "nope"}).to_string(),
    );
    assert_eq!(r["id"], json!(2));
    assert_eq!(r["error"]["code"], json!(-32601));

    // 4. Shorthand ProbeRecord (Base logit_diff)
    let r_base = send_recv(
        &mut stdin,
        &mut stdout,
        &json!({
            "id": "sh_base",
            "op": "logit_diff",
            "prompt": "w1 w2 w3 w4 w5 w6 w7",
            "for": "w8",
            "vs": "w9"
        })
        .to_string(),
    );
    assert_eq!(r_base["ok"], json!(true));
    assert_eq!(r_base["id"], json!("sh_base"));
    let base_diff = r_base["data"]["logit_diff"].as_f64().unwrap();

    // 5. JSON-RPC batch: mount overlay + 2 shared-prefix probes (with upfront trie planning) + overlay_clear
    let r_batch = send_recv(
        &mut stdin,
        &mut stdout,
        &json!({
            "jsonrpc": "2.0",
            "id": "b1",
            "method": "batch",
            "params": {
                "probes": [
                    {"id": "ov", "op": "overlay_safetensors", "path": ov_dir.to_str().unwrap()},
                    {"id": "p1", "op": "logit_diff", "prompt": "w1 w2 w3 w4 w5 w6 w7", "for": "w8", "vs": "w9"},
                    {"id": "p2", "op": "logit_diff", "prompt": "w1 w2 w3 w4 w5 w10 w11", "for": "w8", "vs": "w9"},
                    {"id": "clr", "op": "overlay_clear"}
                ]
            }
        })
        .to_string(),
    );
    assert_eq!(r_batch["id"], json!("b1"));
    assert_eq!(r_batch["result"]["ok"], json!(true));
    let probes = r_batch["result"]["probes"].as_array().unwrap();
    assert_eq!(probes.len(), 4);
    assert_eq!(probes[0]["data"]["overlaid_tensors"], json!(1));
    assert_eq!(probes[1]["data"]["executes_patched"], json!(true));
    assert_ne!(probes[1]["data"]["logit_diff"].as_f64().unwrap(), base_diff);

    // 5b. Parallel multi-subtree `batch` with explicit `workers: 2` matches `workers: 1` bit-for-bit!
    let multi_probes = json!([
        {"id": "ov2", "op": "overlay_safetensors", "path": ov_dir.to_str().unwrap()},
        {"id": "a1", "op": "diff_logit_diff", "prompt": "w1 w2 w3 w4 w5 w6 w7", "for": "w8", "vs": "w9"},
        {"id": "b1", "op": "diff_logit_diff", "prompt": "w12 w13 w14 w15 w16 w17", "for": "w8", "vs": "w9"},
        {"id": "a2", "op": "diff_logit_diff", "prompt": "w1 w2 w3 w4 w5 w10 w11", "for": "w8", "vs": "w9"},
        {"id": "clr2", "op": "overlay_clear"}
    ]);
    let r_ser = send_recv(
        &mut stdin,
        &mut stdout,
        &json!({
            "jsonrpc": "2.0",
            "id": "b_ser",
            "method": "batch",
            "params": {"workers": 1, "probes": multi_probes}
        })
        .to_string(),
    );
    let r_par = send_recv(
        &mut stdin,
        &mut stdout,
        &json!({
            "jsonrpc": "2.0",
            "id": "b_par",
            "method": "batch",
            "params": {"workers": 2, "probes": multi_probes}
        })
        .to_string(),
    );
    assert_eq!(r_ser["result"]["ok"], json!(true));
    assert_eq!(r_par["result"]["ok"], json!(true));
    for i in 1..=3 {
        assert_eq!(
            r_par["result"]["probes"][i]["id"],
            r_ser["result"]["probes"][i]["id"]
        );
        assert_eq!(
            r_par["result"]["probes"][i]["data"]["candidate_logit_diff"],
            r_ser["result"]["probes"][i]["data"]["candidate_logit_diff"]
        );
    }

    // 5c. Invalid `workers: 0` rejected with -32602 without crashing worker.
    let r_bad_w = send_recv(
        &mut stdin,
        &mut stdout,
        &json!({
            "jsonrpc": "2.0",
            "id": "b_badw",
            "method": "batch",
            "params": {"workers": 0, "probes": []}
        })
        .to_string(),
    );
    assert_eq!(r_bad_w["error"]["code"], json!(-32602));

    // 6. Toggle live config (`sim_bf16 = true`, `batch_workers = 3`) and verify via `ping` + `lql`
    let r_cfg = send_recv(
        &mut stdin,
        &mut stdout,
        &json!({"jsonrpc": "2.0", "id": 3, "method": "config", "params": {"sim_bf16": true, "batch_workers": 3}})
            .to_string(),
    );
    assert_eq!(r_cfg["result"]["sim_bf16"], json!(true));
    assert_eq!(r_cfg["result"]["batch_workers"], json!(3));

    // 6b. Invalid config RPC must fail atomically without applying partial mutations!
    let r_bad_cfg = send_recv(
        &mut stdin,
        &mut stdout,
        &json!({
            "jsonrpc": "2.0",
            "id": 31,
            "method": "config",
            "params": {"sim_bf16": false, "batch_workers": 0}
        })
        .to_string(),
    );
    assert_eq!(r_bad_cfg["error"]["code"], json!(-32602));
    let r_ping_after = send_recv(
        &mut stdin,
        &mut stdout,
        &json!({"jsonrpc": "2.0", "id": 32, "method": "ping"}).to_string(),
    );
    assert_eq!(
        r_ping_after["result"]["sim_bf16"],
        json!(true),
        "failed config RPC must not partially mutate sim_bf16"
    );
    assert_eq!(
        r_ping_after["result"]["batch_workers"],
        json!(3),
        "failed config RPC must not partially mutate batch_workers"
    );

    let r_lql = send_recv(
        &mut stdin,
        &mut stdout,
        &json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "lql",
            "params": {"statement": r#"LOGIT DIFF "w1 w2 w3" FOR "w8" VS "w9";"#}
        })
        .to_string(),
    );
    assert_eq!(r_lql["result"]["ok"], json!(true));

    // 7. Clean shutdown
    let r_bye = send_recv(
        &mut stdin,
        &mut stdout,
        &json!({"jsonrpc": "2.0", "id": 99, "method": "shutdown"}).to_string(),
    );
    assert_eq!(r_bye["result"]["shutdown"], json!(true));
    drop(stdin);

    let output = child.wait_with_output().unwrap();
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr_str = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr_str.contains("[larql trie] planned 2 probes -> 1 shared LCP node(s)"),
        "expected prefix-trie log on stderr during batch RPC, got: {stderr_str}"
    );
    assert!(
        stderr_str.contains("2 subtrees (workers=2)"),
        "expected parallel 2-worker subtree log on stderr, got: {stderr_str}"
    );
}
