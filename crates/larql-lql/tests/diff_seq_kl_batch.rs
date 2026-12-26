//! Integration tests for parallel `diff_seq_kl_batch` (5-language micro-canary pattern),
//! verifying thread-local `sim_bf16` propagation across worker threads, `first_dirty_layer`
//! resume, and persistent `--base-cache` / `--ref-cache` disk reuse across sessions.

use std::path::Path;

use larql_lql::operations::{DiffSeqKlBatchOptions, SeqKlBatchItem, SeqKlTeacher};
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

fn write_l2_overlay(dir: &Path, name: &str, seed: u64) -> std::path::PathBuf {
    let ov = dir.join(name);
    std::fs::create_dir_all(&ov).unwrap();
    let mut shard = ShardBuilder::new();
    push_bf16(
        &mut shard,
        "model.layers.2.feed_forward.w2.weight",
        &[HIDDEN, INTERMEDIATE],
        &lcg_values(HIDDEN * INTERMEDIATE, seed),
    );
    shard.write(&ov);
    ov
}

#[test]
fn diff_seq_kl_batch_propagates_sim_bf16_to_workers_and_resumes_from_disk_cache() {
    let (dir, vindex) = build_4layer_hybrid_fixture();
    let ov_a = write_l2_overlay(dir.path(), "ov_a", 8101);
    let ov_b = write_l2_overlay(dir.path(), "ov_b", 8102);
    let cache_bf16 = dir.path().join("cache_bf16");

    let items = vec![
        SeqKlBatchItem {
            id: "rust".into(),
            prompt: "t1 t2 t3 t4 t5 t6 t7 t8".into(),
            start_pos: Some(3),
            end_pos: None,
        },
        SeqKlBatchItem {
            id: "go".into(),
            prompt: "t2 t3 t4 t5 t6 t7 t8 t9".into(),
            start_pos: Some(3),
            end_pos: None,
        },
        SeqKlBatchItem {
            id: "js".into(),
            prompt: "t3 t4 t5 t6 t7 t8 t9 t10".into(),
            start_pos: Some(3),
            end_pos: None,
        },
        SeqKlBatchItem {
            id: "cpp".into(),
            prompt: "t4 t5 t6 t7 t8 t9 t10 t11".into(),
            start_pos: Some(3),
            end_pos: None,
        },
        SeqKlBatchItem {
            id: "bash".into(),
            prompt: "t5 t6 t7 t8 t9 t10 t11 t12".into(),
            start_pos: Some(3),
            end_pos: None,
        },
    ];
    let opts = DiffSeqKlBatchOptions {
        items: items.clone(),
        teacher_side: SeqKlTeacher::Reference,
        top_k: 2,
        top_tokens: 2,
        buckets: 2,
        include_per_token: false,
        workers: 4,
        ..Default::default()
    };

    // 1. Run parallel workers=4 with sim_bf16=true on ov_a, populating disk cache
    let mut s_bf16 = Session::new();
    s_bf16.set_sim_bf16(true);
    s_bf16.set_base_cache_dir(Some(cache_bf16.clone()));
    s_bf16
        .execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    s_bf16
        .execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_a))).unwrap())
        .unwrap();
    let batch_bf16 = s_bf16.diff_seq_kl_batch(&opts).unwrap();
    assert_eq!(batch_bf16.items_scored, 5);
    assert_eq!(batch_bf16.workers_used, 4);
    for entry in &batch_bf16.results {
        assert_eq!(entry.report.resume_layer, Some(2));
    }

    // 2. Compare against sequential single-item diff_seq_kl with sim_bf16=true: bit-exact!
    let mut s_seq = Session::new();
    s_seq.set_sim_bf16(true);
    s_seq
        .execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    s_seq
        .execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_a))).unwrap())
        .unwrap();
    for (item, entry) in items.iter().zip(&batch_bf16.results) {
        let single = s_seq
            .diff_seq_kl(
                &item.prompt,
                item.start_pos,
                item.end_pos,
                SeqKlTeacher::Reference,
                2,
                2,
                2,
                false,
            )
            .unwrap();
        assert_eq!(
            entry.report.mean_kl.to_bits(),
            single.mean_kl.to_bits(),
            "worker sim_bf16 KL must match sequential diff_seq_kl bit-for-bit on {}",
            item.id
        );
        assert_eq!(
            entry.report.max_kl.to_bits(),
            single.max_kl.to_bits(),
            "worker sim_bf16 max_kl must match on {}",
            item.id
        );
    }

    // 3. Compare against sim_bf16=false: rounding must produce a measurably different KL
    let mut s_f32 = Session::new();
    s_f32.set_sim_bf16(false);
    s_f32
        .execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    s_f32
        .execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_a))).unwrap())
        .unwrap();
    let batch_f32 = s_f32.diff_seq_kl_batch(&opts).unwrap();
    assert_ne!(
        batch_bf16.mean_kl_weighted.to_bits(),
        batch_f32.mean_kl_weighted.to_bits(),
        "sim_bf16 must propagate to diff_seq_kl_batch worker threads"
    );

    // 4. Fresh session on new checkpoint ov_b hits all 5 cached Ref entries from disk!
    let mut s_disk = Session::new();
    s_disk.set_sim_bf16(true);
    s_disk.set_base_cache_dir(Some(cache_bf16));
    s_disk
        .execute(&parse(&format!(r#"USE "{}";"#, q(&vindex))).unwrap())
        .unwrap();
    s_disk
        .execute(&parse(&format!(r#"OVERLAY SAFETENSORS "{}";"#, q(&ov_b))).unwrap())
        .unwrap();
    let batch_disk = s_disk.diff_seq_kl_batch(&opts).unwrap();
    assert_eq!(
        batch_disk.ref_disk_hits, 5,
        "all 5 language traces should hit Base disk cache on second checkpoint"
    );
    for entry in &batch_disk.results {
        assert_eq!(entry.report.resume_layer, Some(2));
        assert!(entry.report.max_abs_logit_diff >= entry.report.p99_abs_logit_diff);
        assert!(entry.report.p99_abs_logit_diff >= 0.0);
        assert!(entry.report.bf16_ulp_exceed_count <= entry.report.positions_scored);
    }
    assert!(batch_disk.max_abs_logit_diff >= batch_disk.p99_abs_logit_diff);
    assert!(batch_disk.max_abs_logit_diff > 0.0);
    assert_eq!(
        batch_disk.total_bf16_ulp_exceed,
        batch_disk
            .results
            .iter()
            .map(|e| e.report.bf16_ulp_exceed_count)
            .sum::<usize>()
    );
}
