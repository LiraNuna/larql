//! Integration tests for plain `LOGIT DIFF` / `DLA` `first_dirty_layer` + `--base-cache`
//! layer-checkpoint resume, automatic `L<rl> -> L<dl>` cache upgrades, and persistent
//! on-disk `dirty_prefix_kv` reuse across separate sessions.

use std::path::Path;

use larql_lql::operations::{CaptureLayers, DiffRolloutOptions, GreedyPromptSpec};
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
        &lcg_values(VOCAB * HIDDEN, 1),
    );
    push_bf16(
        &mut shard,
        "model.embedding_norm.weight",
        &[HIDDEN],
        &norm_values(HIDDEN, 2),
    );

    let layer_kinds = ["conv", "sliding_attention", "conv", "full_attention"];
    for (layer, &kind) in layer_kinds.iter().enumerate() {
        let seed = 100 + layer as u64 * 30;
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
            &format!("{p}.feed_forward.w2.weight"),
            &[HIDDEN, INTERMEDIATE],
            &lcg_values(HIDDEN * INTERMEDIATE, seed + 12),
        );
        push_bf16(
            &mut shard,
            &format!("{p}.feed_forward.w3.weight"),
            &[INTERMEDIATE, HIDDEN],
            &lcg_values(INTERMEDIATE * HIDDEN, seed + 13),
        );
    }
    shard.write(&ckpt);

    let container = dir.path().join("base.vindex3");
    encode_checkpoint(&ckpt, &container).unwrap();

    let vocab: serde_json::Map<String, serde_json::Value> =
        (0..VOCAB).map(|i| (format!("[{i}]"), i.into())).collect();
    let tokenizer = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "WhitespaceSplit"}, "post_processor": null,
        "decoder": null,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[0]"}
    });
    std::fs::write(container.join("tokenizer.json"), tokenizer.to_string()).unwrap();
    (dir, container)
}

fn write_w2_overlay(dir: &Path, name: &str, layer: usize, seed: u64) -> std::path::PathBuf {
    let out = dir.path_or_self(name);
    std::fs::create_dir_all(&out).unwrap();
    let mut shard = ShardBuilder::new();
    push_bf16(
        &mut shard,
        &format!("model.layers.{layer}.feed_forward.w2.weight"),
        &[HIDDEN, INTERMEDIATE],
        &lcg_values(HIDDEN * INTERMEDIATE, seed),
    );
    shard.write(&out);
    out
}

trait PathExt {
    fn path_or_self(&self, child: &str) -> std::path::PathBuf;
}
impl PathExt for Path {
    fn path_or_self(&self, child: &str) -> std::path::PathBuf {
        self.join(child)
    }
}

fn open_session(container: &Path, base_cache: Option<&Path>, overlay: Option<&Path>) -> Session {
    let mut s = Session::new();
    if let Some(bc) = base_cache {
        s.set_base_cache_dir(Some(bc.to_path_buf()));
    }
    s.execute(&parse(&format!("USE \"{}\";", q(container))).unwrap())
        .unwrap();
    if let Some(ov) = overlay {
        s.execute(&parse(&format!("OVERLAY SAFETENSORS \"{}\";", q(ov))).unwrap())
            .unwrap();
    }
    s
}

#[test]
fn plain_logit_diff_and_dla_resume_from_base_cache_and_upgrade_depth_bit_for_bit() {
    let (dir, container) = build_4layer_hybrid_fixture();
    let cache_dir = dir.path().join("base_cache");
    let ov_l2_a = write_w2_overlay(dir.path(), "ov_l2_a", 2, 7001);
    let ov_l2_b = write_w2_overlay(dir.path(), "ov_l2_b", 2, 7002);
    let ov_l3_a = write_w2_overlay(dir.path(), "ov_l3_a", 3, 7003);
    let ov_l3_b = write_w2_overlay(dir.path(), "ov_l3_b", 3, 7004);
    let prompt = "[1] [2] [3] [4] [5] [6] [7]";

    // 1. Cold plain LOGIT DIFF on L2-edited overlay writes layer_*_L2.bin to --base-cache.
    let s1 = open_session(&container, Some(&cache_dir), Some(&ov_l2_a));
    let r1 = s1.logit_diff(prompt, 5u32, 12u32).unwrap();
    assert_eq!(r1.resume_layer, None);
    let layer_files: Vec<String> = std::fs::read_dir(&cache_dir)
        .unwrap()
        .filter_map(|e| e.ok().and_then(|e| e.file_name().into_string().ok()))
        .filter(|n| n.starts_with("layer_") && n.ends_with("_L2.bin"))
        .collect();
    assert_eq!(
        layer_files.len(),
        1,
        "expected plain LOGIT DIFF to persist Base L2 checkpoint"
    );

    // 2. Fresh session with DIFFERENT L2 overlay resumes at L2 from disk, matching cold bit-for-bit.
    let s2 = open_session(&container, Some(&cache_dir), Some(&ov_l2_b));
    let r2 = s2.logit_diff(prompt, 5u32, 12u32).unwrap();
    assert_eq!(r2.resume_layer, Some(2));
    let cold_l2_b = open_session(&container, None, Some(&ov_l2_b))
        .logit_diff(prompt, 5u32, 12u32)
        .unwrap();
    assert_eq!(r2.logit_diff.to_bits(), cold_l2_b.logit_diff.to_bits());
    assert_eq!(r2.logit_a.to_bits(), cold_l2_b.logit_a.to_bits());
    assert_eq!(r2.logit_b.to_bits(), cold_l2_b.logit_b.to_bits());

    // 3. Plain DLA in a fresh session with L2 overlay ALSO resumes at L2 and matches cold bit-for-bit!
    let s_dla = open_session(&container, Some(&cache_dir), Some(&ov_l2_b));
    let layers_23 = CaptureLayers::Many(vec![2, 3]);
    let dla_resumed = s_dla
        .dla(
            prompt,
            5u32,
            12u32,
            Some(&layers_23),
            Some(8),
            Some(4),
            Some(8),
        )
        .unwrap();
    assert_eq!(dla_resumed.resume_layer, Some(2));
    let dla_cold = open_session(&container, None, Some(&ov_l2_b))
        .dla(
            prompt,
            5u32,
            12u32,
            Some(&layers_23),
            Some(8),
            Some(4),
            Some(8),
        )
        .unwrap();
    assert_eq!(
        dla_resumed.exact_logit_diff.to_bits(),
        dla_cold.exact_logit_diff.to_bits()
    );
    assert_eq!(
        dla_resumed.total_dla.to_bits(),
        dla_cold.total_dla.to_bits()
    );
    assert_eq!(dla_resumed.top_columns, dla_cold.top_columns);
    assert_eq!(dla_resumed.top_heads, dla_cold.top_heads);
    assert_eq!(dla_resumed.top_channels, dla_cold.top_channels);

    // 4. Plain LOGIT DIFF on L3-only overlay resumes at L2 AND upgrades disk cache to L3!
    let s3 = open_session(&container, Some(&cache_dir), Some(&ov_l3_a));
    let r3 = s3.logit_diff(prompt, 5u32, 12u32).unwrap();
    assert_eq!(r3.resume_layer, Some(2));
    let l3_files: Vec<String> = std::fs::read_dir(&cache_dir)
        .unwrap()
        .filter_map(|e| e.ok().and_then(|e| e.file_name().into_string().ok()))
        .filter(|n| n.starts_with("layer_") && n.ends_with("_L3.bin"))
        .collect();
    assert_eq!(
        l3_files.len(),
        1,
        "expected L2->L3 cache upgrade on L3-only overlay"
    );

    // 5. Next L3-only overlay immediately resumes at L3 and matches cold bit-for-bit!
    let s4 = open_session(&container, Some(&cache_dir), Some(&ov_l3_b));
    let r4 = s4.logit_diff(prompt, 5u32, 12u32).unwrap();
    assert_eq!(r4.resume_layer, Some(3));
    let cold_l3_b = open_session(&container, None, Some(&ov_l3_b))
        .logit_diff(prompt, 5u32, 12u32)
        .unwrap();
    assert_eq!(r4.logit_diff.to_bits(), cold_l3_b.logit_diff.to_bits());

    // 6. Plain multi-pair logit_diff_multi on a fresh L3 overlay resumes from L3 disk checkpoint.
    let ov_l3_c = write_w2_overlay(dir.path(), "ov_l3_c", 3, 7005);
    let s_multi = open_session(&container, Some(&cache_dir), Some(&ov_l3_c));
    let multi = s_multi
        .logit_diff_multi(
            prompt,
            &[(5u32.into(), 12u32.into()), (3u32.into(), 8u32.into())],
            None,
        )
        .unwrap();
    assert_eq!(multi.resume_layer, Some(3));
    let cold_l3_c = open_session(&container, None, Some(&ov_l3_c))
        .logit_diff(prompt, 5u32, 12u32)
        .unwrap();
    assert_eq!(
        multi.entries[0].logit_diff.to_bits(),
        cold_l3_c.logit_diff.to_bits()
    );
}

#[test]
fn dirty_prefix_kv_persists_to_base_cache_across_fresh_sessions() {
    let (dir, container) = build_4layer_hybrid_fixture();
    let cache_dir = dir.path().join("base_cache");
    let ov_l2_a = write_w2_overlay(dir.path(), "ov_kv_a", 2, 8101);
    let ov_l2_b = write_w2_overlay(dir.path(), "ov_kv_b", 2, 8102);
    let prompt = "[1] [2] [3] [4] [5] [6] [7]";

    let opts = DiffRolloutOptions {
        prompts: vec![GreedyPromptSpec {
            id: "p0".into(),
            prompt: prompt.into(),
        }],
        max_new_tokens: 6,
        workers: 1,
        ..Default::default()
    };

    // Session 1: runs diff_rollout on ov_l2_a, persisting dirtykv_*_L2.bin to --base-cache.
    let s1 = open_session(&container, Some(&cache_dir), Some(&ov_l2_a));
    let ro1 = s1.diff_rollout(&opts).unwrap();
    assert_eq!(ro1.items.len(), 1);
    let dirtykv_files: Vec<String> = std::fs::read_dir(&cache_dir)
        .unwrap()
        .filter_map(|e| e.ok().and_then(|e| e.file_name().into_string().ok()))
        .filter(|n| n.starts_with("dirtykv_") && n.ends_with("_L2.bin"))
        .collect();
    assert_eq!(
        dirtykv_files.len(),
        1,
        "expected dirty_prefix_kv snapshot persisted on disk"
    );

    // Session 2 (brand new process state, empty RAM): DIFFERENT L2 overlay hits disk dirtykv!
    let s2 = open_session(&container, Some(&cache_dir), Some(&ov_l2_b));
    let ro2 = s2.diff_rollout(&opts).unwrap();
    assert!(
        ro2.items[0].prefill_resumed,
        "fresh session must resume dirty_prefix_kv from --base-cache"
    );

    // Must match cold uncached diff_rollout token-for-token!
    let cold = open_session(&container, None, Some(&ov_l2_b))
        .diff_rollout(&opts)
        .unwrap();
    assert_eq!(ro2.items[0].cand_tokens, cold.items[0].cand_tokens);
    assert_eq!(ro2.items[0].ref_tokens, cold.items[0].ref_tokens);
}

#[test]
fn sim_bf16_isolates_disk_and_ram_caches_on_plain_logit_diff() {
    let (dir, container) = build_4layer_hybrid_fixture();
    let cache_dir = dir.path().join("base_cache");
    let prompt = "[1] [2] [3] [4] [5]";

    let mut s = open_session(&container, Some(&cache_dir), None);
    let r_f32 = s.logit_diff(prompt, 5u32, 12u32).unwrap();
    s.set_sim_bf16(true);
    let r_bf16 = s.logit_diff(prompt, 5u32, 12u32).unwrap();

    // Separate disk hidden files must exist for f32 vs sim_bf16 fingerprints.
    let hidden_files: Vec<String> = std::fs::read_dir(&cache_dir)
        .unwrap()
        .filter_map(|e| e.ok().and_then(|e| e.file_name().into_string().ok()))
        .filter(|n| n.starts_with("hidden_"))
        .collect();
    assert_eq!(
        hidden_files.len(),
        2,
        "expected distinct f32 and sim_bf16 hidden cache entries"
    );

    // Cold sim_bf16 session must match r_bf16 bit-for-bit.
    let mut cold_bf16 = open_session(&container, None, None);
    cold_bf16.set_sim_bf16(true);
    let expected_bf16 = cold_bf16.logit_diff(prompt, 5u32, 12u32).unwrap();
    assert_eq!(
        r_bf16.logit_diff.to_bits(),
        expected_bf16.logit_diff.to_bits()
    );
    // Ensure f32 and bf16 actually ran distinct paths (different rounding on non-trivial weights).
    assert_ne!(r_f32.logit_diff.to_bits(), r_bf16.logit_diff.to_bits());
}

#[test]
fn changing_rep_source_after_use_does_not_poison_disk_cache_fingerprint() {
    use larql_lql::RepresentationSource;

    let (dir, container) = build_4layer_hybrid_fixture();
    let cache_dir = dir.path().join("base_cache");
    let prompt = "[1] [2] [3] [4] [5]";

    let mut s = open_session(&container, Some(&cache_dir), None);
    let _ = s.logit_diff(prompt, 5u32, 12u32).unwrap();
    let files_before: Vec<String> = std::fs::read_dir(&cache_dir)
        .unwrap()
        .filter_map(|e| e.ok().and_then(|e| e.file_name().into_string().ok()))
        .collect();

    // Changing pending representation_source after USE without re-binding must NOT re-key
    // disk_cache under the unbound representation source.
    s.set_representation_source(RepresentationSource::Auto);
    s.set_base_cache_dir(Some(cache_dir.clone()));
    let _ = s.logit_diff(prompt, 5u32, 12u32).unwrap();
    let files_after: Vec<String> = std::fs::read_dir(&cache_dir)
        .unwrap()
        .filter_map(|e| e.ok().and_then(|e| e.file_name().into_string().ok()))
        .collect();
    assert_eq!(
        files_before, files_after,
        "unbound rep_source change must not write under a new fingerprint"
    );
}

#[test]
fn corrupt_mismatched_seq_len_layer_cache_degrades_to_miss_without_panicking() {
    let (dir, container) = build_4layer_hybrid_fixture();
    let cache_dir = dir.path().join("base_cache");
    let ov_l2_a = write_w2_overlay(dir.path(), "ov_corrupt_a", 2, 9101);
    let ov_l2_b = write_w2_overlay(dir.path(), "ov_corrupt_b", 2, 9102);
    let prompt = "[1] [2] [3] [4] [5] [6]";

    // Prime L2 checkpoint on disk.
    let s1 = open_session(&container, Some(&cache_dir), Some(&ov_l2_a));
    let _ = s1.logit_diff(prompt, 5u32, 12u32).unwrap();

    // Overwrite the cached layer_L2 file with a syntactically valid header claiming seq_len=1.
    let layer_path = std::fs::read_dir(&cache_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("layer_") && n.ends_with("_L2.bin"))
        })
        .expect("layer_L2 file must exist");
    let mut bad = Vec::new();
    bad.extend_from_slice(b"LQLC0001");
    bad.extend_from_slice(&1u32.to_le_bytes()); // seq_len = 1 (prompt has 6 tokens!)
    bad.extend_from_slice(&16u32.to_le_bytes()); // hidden = 16
    bad.push(0); // has_emb = false
    bad.extend_from_slice(&0u32.to_le_bytes()); // n_prefix = 0
    bad.extend_from_slice(&[0u8; 16 * 4]);
    std::fs::write(&layer_path, bad).unwrap();

    // Fresh session must reject the mismatched seq_len without panicking and match cold bit-for-bit.
    let s2 = open_session(&container, Some(&cache_dir), Some(&ov_l2_b));
    let r2 = s2.logit_diff(prompt, 5u32, 12u32).unwrap();
    let cold = open_session(&container, None, Some(&ov_l2_b))
        .logit_diff(prompt, 5u32, 12u32)
        .unwrap();
    assert_eq!(r2.logit_diff.to_bits(), cold.logit_diff.to_bits());
}

#[test]
fn resume_overlay_skips_parent_layers_while_comparing_against_raw_base_bit_for_bit() {
    let (dir, container) = build_4layer_hybrid_fixture();
    let base_cache = dir.path().join("base_cache");
    let ref_cache = dir.path().join("ref_cache");
    let prompt = "[1] [2] [3] [4] [5] [6]";

    // Parent overlay modifies L2; child A and child B keep L2 IDENTICAL to parent and modify L3.
    let ov_parent = write_w2_overlay(dir.path(), "ov_parent_l2", 2, 3001);
    let write_l2_l3 = |name: &str, seed_l3: u64| -> std::path::PathBuf {
        let out = dir.path().join(name);
        std::fs::create_dir_all(&out).unwrap();
        let mut shard = ShardBuilder::new();
        push_bf16(
            &mut shard,
            "model.layers.2.feed_forward.w2.weight",
            &[HIDDEN, INTERMEDIATE],
            &lcg_values(HIDDEN * INTERMEDIATE, 3001),
        );
        push_bf16(
            &mut shard,
            "model.layers.3.feed_forward.w2.weight",
            &[HIDDEN, INTERMEDIATE],
            &lcg_values(HIDDEN * INTERMEDIATE, seed_l3),
        );
        shard.write(&out);
        out
    };
    let ov_child_a = write_l2_l3("ov_child_a", 4001);
    let ov_child_b = write_l2_l3("ov_child_b", 4002);

    // Cold exact reference: child_b compared directly against RAW_BASE.
    let cold_ld = open_session(&container, None, Some(&ov_child_b))
        .diff_logit_diff(prompt, 5u32, 12u32)
        .unwrap();
    let cold_kl = open_session(&container, None, Some(&ov_child_b))
        .diff_seq_kl(
            prompt,
            Some(2),
            None,
            larql_lql::operations::SeqKlTeacher::Reference,
            2,
            2,
            2,
            false,
        )
        .unwrap();

    // Session 1: mount ov_parent via lightweight set_resume_overlay (zero Q8 lowering) + child A.
    // Compares against RAW_BASE (ref_source == None), warms Base@L2 + upgrades to Parent@L3!
    let mut s1 = open_session(&container, Some(&base_cache), Some(&ov_child_a));
    s1.set_ref_cache_dir(Some(ref_cache.clone()));
    s1.set_resume_overlay(&ov_parent.display().to_string())
        .unwrap();
    let r_a = s1.diff_logit_diff(prompt, 5u32, 12u32).unwrap();
    assert!(r_a.ref_source.is_none(), "must compare against RAW_BASE");
    let _ = s1
        .diff_seq_kl(
            prompt,
            Some(2),
            None,
            larql_lql::operations::SeqKlTeacher::Reference,
            2,
            2,
            2,
            false,
        )
        .unwrap();

    // Session 2 (fresh RAM, warm --base-cache + --ref-cache): child B immediately resumes at L3
    // in BOTH diff_logit_diff and diff_seq_kl while comparing bit-for-bit against RAW_BASE!
    let mut s2 = open_session(&container, Some(&base_cache), Some(&ov_child_b));
    s2.set_ref_cache_dir(Some(ref_cache));
    s2.set_resume_overlay(&ov_parent.display().to_string())
        .unwrap();
    let r_b = s2.diff_logit_diff(prompt, 5u32, 12u32).unwrap();
    assert!(r_b.ref_source.is_none(), "must still compare vs RAW_BASE");
    assert_eq!(r_b.resume_layer, Some(3), "must resume at parent L3!");
    assert_eq!(
        r_b.base_logit_diff.to_bits(),
        cold_ld.base_logit_diff.to_bits()
    );
    assert_eq!(
        r_b.candidate_logit_diff.to_bits(),
        cold_ld.candidate_logit_diff.to_bits()
    );

    let kl_b = s2
        .diff_seq_kl(
            prompt,
            Some(2),
            None,
            larql_lql::operations::SeqKlTeacher::Reference,
            2,
            2,
            2,
            false,
        )
        .unwrap();
    assert!(kl_b.ref_source.is_none());
    assert_eq!(kl_b.resume_layer, Some(3), "diff_seq_kl must resume at L3!");
    assert_eq!(kl_b.mean_kl.to_bits(), cold_kl.mean_kl.to_bits());

    // Regression: when cand == resume_overlay, first_dirty_layer == plan.layers.len() (4).
    // Caching layer_L4.bin and resuming diff_seq_kl at layer == plan.layers.len() must not crash!
    let cold_parent_kl = open_session(&container, None, Some(&ov_parent))
        .diff_seq_kl(
            prompt,
            Some(2),
            None,
            larql_lql::operations::SeqKlTeacher::Reference,
            2,
            2,
            2,
            false,
        )
        .unwrap();
    let mut s3 = open_session(&container, Some(&base_cache), Some(&ov_parent));
    s3.set_ref_cache_dir(Some(dir.path().join("ref_cache_parent")));
    s3.set_resume_overlay(&ov_parent.display().to_string())
        .unwrap();
    let _ = s3.diff_logit_diff(prompt, 5u32, 12u32).unwrap();
    let kl_p1 = s3
        .diff_seq_kl(
            prompt,
            Some(2),
            None,
            larql_lql::operations::SeqKlTeacher::Reference,
            2,
            2,
            2,
            false,
        )
        .unwrap();
    // Second run hits cached layer_L4.bin directly at layer == plan.layers.len()!
    let mut s4 = open_session(&container, Some(&base_cache), Some(&ov_parent));
    s4.set_ref_cache_dir(Some(dir.path().join("ref_cache_parent")));
    s4.set_resume_overlay(&ov_parent.display().to_string())
        .unwrap();
    let kl_p2 = s4
        .diff_seq_kl(
            prompt,
            Some(2),
            None,
            larql_lql::operations::SeqKlTeacher::Reference,
            2,
            2,
            2,
            false,
        )
        .unwrap();
    assert_eq!(kl_p1.mean_kl.to_bits(), cold_parent_kl.mean_kl.to_bits());
    assert_eq!(kl_p2.mean_kl.to_bits(), cold_parent_kl.mean_kl.to_bits());
    assert!(s2.clear_resume_overlay().unwrap());
}

#[test]
fn warm_resume_layer_and_ref_base_resume_avoid_cold_l3_fallback() {
    let (dir, container) = build_4layer_hybrid_fixture();
    let base_cache = dir.path().join("base_cache");
    let ref_cache = dir.path().join("ref_cache");
    let p1 = "[1] [2] [3] [4] [5] [6]".to_string();
    let p2 = "[1] [2] [3] [4] [5] [7] [8]".to_string();

    let ov_parent = write_w2_overlay(dir.path(), "ov_parent_l2", 2, 7001);
    let ov_child = {
        let out = dir.path().join("ov_child_l3");
        std::fs::create_dir_all(&out).unwrap();
        let mut shard = ShardBuilder::new();
        push_bf16(
            &mut shard,
            "model.layers.2.feed_forward.w2.weight",
            &[HIDDEN, INTERMEDIATE],
            &lcg_values(HIDDEN * INTERMEDIATE, 7001),
        );
        push_bf16(
            &mut shard,
            "model.layers.3.feed_forward.w2.weight",
            &[HIDDEN, INTERMEDIATE],
            &lcg_values(HIDDEN * INTERMEDIATE, 7002),
        );
        shard.write(&out);
        out
    };

    // Prime Base@L2 on p1 and p2.
    let primer_ov = write_w2_overlay(dir.path(), "ov_primer_l2", 2, 7009);
    let primer = open_session(&container, Some(&base_cache), Some(&primer_ov));
    let _ = primer.logit_diff(&p1, 5u32, 12u32).unwrap();
    let _ = primer.logit_diff(&p2, 5u32, 12u32).unwrap();

    // Exact ground truth for child vs parent Ref.
    let mut cold = open_session(&container, None, Some(&ov_child));
    cold.set_ref_overlay(&ov_parent.display().to_string())
        .unwrap();
    let exp_p1 = cold.diff_logit_diff(&p1, 5u32, 12u32).unwrap();
    let exp_p2 = cold.diff_logit_diff(&p2, 5u32, 12u32).unwrap();

    // 1. warm_resume_layer upgrades Base@L2 -> Parent@L3 cleanly and caches on disk.
    let mut s_warm = open_session(&container, Some(&base_cache), None);
    s_warm.set_ref_cache_dir(Some(ref_cache.clone()));
    s_warm
        .set_resume_overlay(&ov_parent.display().to_string())
        .unwrap();
    let w1 = s_warm
        .warm_resume_layer(&[p1.clone(), p2.clone()], Some(3))
        .unwrap();
    assert_eq!(w1.target_layer, 3);
    assert_eq!(w1.warmed, 2);
    assert_eq!(w1.already_cached, 0);
    assert_eq!(w1.resumed_from_layers, vec![Some(2), Some(2)]);

    // Second warm call hits 100% cache!
    let w2 = s_warm
        .warm_resume_layer(&[p1.clone(), p2.clone()], Some(3))
        .unwrap();
    assert_eq!(w2.warmed, 0);
    assert_eq!(w2.already_cached, 2);

    // 2. Fresh session running child vs parent Ref IMMEDIATELY hits `base_cached = true` AND
    //    `resume_layer = Some(3)` (never falls back to L2!) with bit-exact parity.
    let mut s_cand = open_session(&container, Some(&base_cache), Some(&ov_child));
    s_cand.set_ref_cache_dir(Some(ref_cache));
    s_cand
        .set_ref_overlay(&ov_parent.display().to_string())
        .unwrap();
    let r1 = s_cand.diff_logit_diff(&p1, 5u32, 12u32).unwrap();
    let r2 = s_cand.diff_logit_diff(&p2, 5u32, 12u32).unwrap();
    assert!(r1.base_cached && r2.base_cached);
    assert_eq!(r1.resume_layer, Some(3));
    assert_eq!(r2.resume_layer, Some(3));
    assert_eq!(
        r1.base_logit_diff.to_bits(),
        exp_p1.base_logit_diff.to_bits()
    );
    assert_eq!(
        r1.candidate_logit_diff.to_bits(),
        exp_p1.candidate_logit_diff.to_bits()
    );
    assert_eq!(
        r2.base_logit_diff.to_bits(),
        exp_p2.base_logit_diff.to_bits()
    );
    assert_eq!(
        r2.candidate_logit_diff.to_bits(),
        exp_p2.candidate_logit_diff.to_bits()
    );

    // 3. Fresh ref_cache without warm_resume_layer: diff_logit_diff's Ref pass resumes from
    //    Base@L2 and upgrades to Parent@L3 so Cand STILL immediately resumes at L3!
    let ref_cache_cold = dir.path().join("ref_cache_cold");
    let mut s_ref = open_session(&container, Some(&base_cache), Some(&ov_child));
    s_ref.set_ref_cache_dir(Some(ref_cache_cold));
    s_ref
        .set_ref_overlay(&ov_parent.display().to_string())
        .unwrap();
    let rc1 = s_ref.diff_logit_diff(&p1, 5u32, 12u32).unwrap();
    assert!(!rc1.base_cached);
    assert_eq!(rc1.resume_layer, Some(3));
    assert_eq!(
        rc1.candidate_logit_diff.to_bits(),
        exp_p1.candidate_logit_diff.to_bits()
    );
}
