//! Greedy generation over the session's program: the one path `INFER … GENERATE` and `CAPTURE … GENERATE` both
//! run, so the tokens a capture is taken along are the tokens INFER prints.

use std::collections::HashSet;
use std::path::Path;

use larql_inference::layer_graph::generate::detok::Detokenizer;
use larql_inference::layer_graph::generate::{resolve_stop_ids, StopIdsError};
use larql_inference::vindex3::{
    continue_session, LogitsSession, SessionGeneration, Vindex3Session,
};
use larql_inference::{EosConfig, SamplingConfig};
use larql_vindex::format::vindex3::knowledge::KnowledgeOverlay;
use larql_vindex::format::vindex3::opplan::exec::kv::KvState;
use larql_vindex::format::vindex3::opplan::exec::{prefill_prepared, prefill_prepared_embeds};
use larql_vindex::tokenizers::Tokenizer;
use serde::Serialize;

use super::{
    encode_raw_prompt, prefix_cache, prepared_operands_for_session, v3_continuation, PreparedCache,
    V3Runtime,
};
use crate::error::LqlError;
use crate::executor::Session;

/// One prompt input for [`Session::generate_greedy`].
#[derive(Debug, Clone)]
pub struct GreedyPromptSpec {
    pub id: String,
    pub prompt: String,
}

/// Stop criterion for [`Session::generate_greedy`]: either an exact token ID or a stop string.
#[derive(Debug, Clone)]
pub enum GreedyStopToken {
    Id(u32),
    Text(String),
}

/// Verbatim greedy rollout result for one prompt.
#[derive(Debug, Clone, Serialize)]
pub struct GreedyPromptResult {
    pub id: String,
    pub prompt_tokens: usize,
    pub generated_ids: Vec<u32>,
    pub text: String,
    pub stopped_reason: &'static str,
    pub elapsed_ms: f64,
}

/// Batched output of [`Session::generate_greedy`].
#[derive(Debug, Clone, Serialize)]
pub struct GreedyBatchReport {
    pub max_new_tokens: usize,
    pub total_tokens_generated: usize,
    pub items: Vec<GreedyPromptResult>,
    pub elapsed_ms: f64,
}

/// The tokens a generation stops before, and what a reader must know about them.
pub(crate) struct DeclaredStops {
    /// The stop ids alone. The decode loop compares ids and never a token's text, so a stop left as a string
    /// would stop nothing.
    pub(crate) eos: EosConfig,
    /// Set where the container declares no stop, or one the loop cannot honour.
    pub(crate) note: Option<String>,
}

/// The stops the container at `path` declares, as the ids its tokenizer gives them. A container that declares
/// none generates the full count, and the note says so; a tokenizer that does not load is an error.
pub(crate) fn declared_stops(path: &Path) -> Result<DeclaredStops, LqlError> {
    let stops = match resolve_stop_ids(path) {
        Ok(stops) => stops,
        // Not the error's own text: it names the container's path, and a capture's provenance and a server's
        // answer carry this note to clients that are not told where the container is.
        Err(StopIdsError::NoStops { .. }) => {
            return Ok(DeclaredStops {
                eos: EosConfig::empty(),
                note: Some(
                    "note: generation runs to the full count: the container declares no \
                     end-of-sequence token its tokenizer has"
                        .into(),
                ),
            })
        }
        Err(e @ StopIdsError::Tokenizer { .. }) => {
            return Err(LqlError::exec("failed to resolve the stop tokens", e))
        }
    };
    let note = (!stops.unresolved.is_empty()).then(|| {
        format!(
            "note: declared stop(s) not honoured, because none is a single token of the tokenizer: {}",
            stops.unresolved.join(", ")
        )
    });
    let eos = stops
        .ids
        .into_iter()
        .fold(EosConfig::empty(), EosConfig::with_eos_id);
    Ok(DeclaredStops { eos, note })
}

/// Batch-prefill `prompt_ids` into a continuation (reusing any cached shared prefix and active
/// soft-prompt prefix), then continue greedily for up to `max_new` tokens, stopping before a
/// token of `eos`. Returns the generated ids and their decoded text.
pub(crate) fn greedy_generate(
    runtime: &V3Runtime,
    overlay: &KnowledgeOverlay,
    prepared_cache: &PreparedCache,
    tokenizer: &Tokenizer,
    prompt_ids: &[u32],
    max_new: usize,
    eos: &EosConfig,
) -> Result<(SessionGeneration, String), LqlError> {
    let (ops, overrides, cache_key) =
        prepared_operands_for_session(runtime, overlay, prepared_cache)?;
    super::confirm_patched_weights_ran(overrides.as_ref())?;
    let soft_prompt = prepared_cache.soft_prompt();
    let (mut kv, prefill_logits): (Box<dyn KvState>, Vec<f32>) = if let Some(ref wkey) = cache_key
        .filter(|_| !prompt_ids.is_empty() && prefix_cache::plan_supports_prefix_cache(runtime))
    {
        let pkey = prepared_cache.prefix_key(wkey.clone());
        let (state, logits) = prefix_cache::prefill_for_generate_cached(
            runtime,
            &ops,
            prepared_cache.prefix(),
            &pkey,
            soft_prompt.as_deref(),
            prompt_ids,
        )?;
        (Box::new(state), logits)
    } else {
        let mut kv = v3_continuation(runtime)?.build();
        if let Some(ref sp) = soft_prompt {
            prefill_prepared_embeds(
                runtime.plan(),
                &ops,
                &sp.embeds,
                runtime.backend(),
                &mut *kv,
            )
            .map_err(|e| LqlError::exec("soft-prompt prefix prefill failed", e))?;
        }
        let logits = prefill_prepared(
            runtime.plan(),
            &ops,
            prompt_ids,
            runtime.backend(),
            &mut *kv,
        )
        .map_err(|e| LqlError::exec("v3 prefill failed", e))?
        .logits
        .ok_or_else(|| LqlError::Execution("v3 prefill produced no logits".into()))?;
        (kv, logits)
    };
    let mut session =
        Vindex3Session::over_prepared(runtime.plan(), &ops, runtime.backend(), &mut *kv)
            .map_err(|e| LqlError::exec("v3 session failed", e))?;
    let mut detok = Detokenizer::new(tokenizer);
    detok.seed(prompt_ids);
    let mut text = String::new();
    let result = continue_session(
        &mut session,
        prefill_logits,
        max_new,
        SamplingConfig::greedy(),
        eos,
        |id| text.push_str(&detok.push(id)),
    )
    .map_err(|e| LqlError::exec("v3 decode failed", e))?;
    Ok((result, text))
}

impl Session {
    /// Run short greedy rollouts (`max_new_tokens`, e.g. 16..32) across a batch of prompts in RAM
    /// using the active overlay / soft prompt and shared prefix KV cache (`0 MB GPU`).
    pub fn generate_greedy(
        &self,
        prompts: &[GreedyPromptSpec],
        max_new_tokens: usize,
        stop_tokens: &[GreedyStopToken],
    ) -> Result<GreedyBatchReport, LqlError> {
        if prompts.is_empty() {
            return Err(LqlError::Execution(
                "generate_greedy requires at least one prompt".into(),
            ));
        }
        let start = std::time::Instant::now();
        let (runtime, tokenizer, overlay, bos_token, prepared_cache) =
            self.v3_text_program("GENERATE GREEDY")?;
        let (ops, _, cache_key) = prepared_operands_for_session(runtime, overlay, prepared_cache)?;
        let soft_prompt = prepared_cache.soft_prompt();

        // Build exact token-ID and decoded-string stop sets (including built-in chat EOS tokens).
        let mut stop_ids: HashSet<u32> = HashSet::new();
        let mut stop_strings: Vec<String> = Vec::new();
        for builtin in EosConfig::builtin().stop_strings {
            if let Some(id) = tokenizer.token_to_id(&builtin) {
                stop_ids.insert(id);
            }
            stop_strings.push(builtin);
        }
        for st in stop_tokens {
            match st {
                GreedyStopToken::Id(id) => {
                    stop_ids.insert(*id);
                }
                GreedyStopToken::Text(s) if !s.is_empty() => {
                    if let Some(id) = tokenizer.token_to_id(s) {
                        stop_ids.insert(id);
                    }
                    stop_strings.push(s.clone());
                }
                GreedyStopToken::Text(_) => {}
            }
        }

        let mut items = Vec::with_capacity(prompts.len());
        let mut total_tokens_generated = 0usize;

        for spec in prompts {
            let p_start = std::time::Instant::now();
            let prompt_ids = encode_raw_prompt(tokenizer, &spec.prompt, bos_token)?;
            if prompt_ids.is_empty() {
                return Err(LqlError::Execution(format!(
                    "generate_greedy: prompt `{}` encoded to zero tokens",
                    spec.id
                )));
            }
            let (mut kv, mut logits): (Box<dyn KvState>, Vec<f32>) = if let Some(wkey) = cache_key
                .as_ref()
                .filter(|_| prefix_cache::plan_supports_prefix_cache(runtime))
            {
                let pkey = prepared_cache.prefix_key(wkey.clone());
                let (state, l) = prefix_cache::prefill_for_generate_cached(
                    runtime,
                    &ops,
                    prepared_cache.prefix(),
                    &pkey,
                    soft_prompt.as_deref(),
                    &prompt_ids,
                )?;
                (Box::new(state), l)
            } else {
                let mut kv = v3_continuation(runtime)?.build();
                if let Some(ref sp) = soft_prompt {
                    prefill_prepared_embeds(
                        runtime.plan(),
                        &ops,
                        &sp.embeds,
                        runtime.backend(),
                        &mut *kv,
                    )
                    .map_err(|e| LqlError::exec("soft-prompt prefix prefill failed", e))?;
                }
                let l = prefill_prepared(
                    runtime.plan(),
                    &ops,
                    &prompt_ids,
                    runtime.backend(),
                    &mut *kv,
                )
                .map_err(|e| LqlError::exec("generate_greedy prefill failed", e))?
                .logits
                .ok_or_else(|| LqlError::Execution("component carries no output head".into()))?;
                (kv, l)
            };

            let mut v3_sess =
                Vindex3Session::over_prepared(runtime.plan(), &ops, runtime.backend(), &mut *kv)
                    .map_err(|e| LqlError::exec("generate_greedy session failed", e))?;
            let mut detok = Detokenizer::new(tokenizer);
            detok.seed(&prompt_ids);
            let mut generated_ids: Vec<u32> = Vec::with_capacity(max_new_tokens);
            let mut text = String::new();
            let mut stopped_reason = "max_new_tokens";

            for step in 0..max_new_tokens {
                let next_id = argmax_f32(&logits)?;
                if stop_ids.contains(&next_id) {
                    stopped_reason = "stop_token";
                    break;
                }
                generated_ids.push(next_id);
                text.push_str(&detok.push(next_id));
                if let Some(pos) = stop_strings
                    .iter()
                    .filter_map(|s| text.find(s.as_str()))
                    .min()
                {
                    text.truncate(pos);
                    stopped_reason = "stop_string";
                    break;
                }
                if step + 1 < max_new_tokens {
                    logits = v3_sess
                        .step(next_id)
                        .map_err(|e| LqlError::exec("generate_greedy step failed", e))?;
                }
            }
            total_tokens_generated += generated_ids.len();
            items.push(GreedyPromptResult {
                id: spec.id.clone(),
                prompt_tokens: prompt_ids.len(),
                generated_ids,
                text,
                stopped_reason,
                elapsed_ms: p_start.elapsed().as_secs_f64() * 1000.0,
            });
        }

        Ok(GreedyBatchReport {
            max_new_tokens,
            total_tokens_generated,
            items,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

fn argmax_f32(logits: &[f32]) -> Result<u32, LqlError> {
    let mut best_idx = None;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > best_val {
            best_val = v;
            best_idx = Some(i as u32);
        }
    }
    best_idx.ok_or_else(|| LqlError::Execution("generate_greedy: non-finite logits".into()))
}
