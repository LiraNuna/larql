//! Run: execute the bound model on a prompt.

use crate::help::entry::{GroupHelp, Need, StatementHelp};
use crate::help::topic::HelpGroup;
use crate::live_scope::executed_by;

pub(super) static GROUP: GroupHelp = GroupHelp {
    name: "RUN",
    aliases: &["INFERENCE", "EXECUTE"],
    title: "Run the model",
    intro: &[
        concat!("These run the bound model with the session's edits. ", executed_by!(), " compute with pending"),
        "stored-weight ops (UPDATE WEIGHTS, REMOVE DIRECTION, ADD LOW RANK, or a patch applied with",
        "APPLY PATCH) as a container compiled from them would, or are refused with the reason: they",
        "never run the stored weights while such an op is pending. Knowledge edits (INSERT, DELETE,",
        "UPDATE EDGES) are seen too, but not together with stored-weight ops: that mix is refused.",
        "WALK reads the stored weights.",
    ],
};

pub(super) static INFER: StatementHelp = StatementHelp {
    name: "INFER",
    aliases: &[],
    group: HelpGroup::Run,
    syntax: &[
        "INFER \"<prompt>\" [TOP <n>] [GENERATE <n>] [COMPARE] [ROUTE VERIFY [FALLBACK] [TOPK <n>] [EXIT]];",
    ],
    does: &[
        "Runs a full forward pass and prints the top next-token predictions. GENERATE <n> continues",
        "greedily for <n> tokens (VINDEX3 containers only). ROUTE VERIFY selects the checked router",
        "for facts stored by INSERT ... MODE KNN.",
    ],
    examples: &[
        "INFER \"The capital of France is\" TOP 5;",
        "INFER \"The capital of France is\" GENERATE 16;",
    ],
    needs: &[
        Need::Backend,
        Need::Tokenizer,
        Need::Other("On a VINDEX2 vindex: model weights (EXTRACT ... WITH INFERENCE or WITH ALL)."),
    ],
    effect: &[
        "Read-only. It computes with the bound container's weights and the session's edits. A pending",
        "stored-weight op (UPDATE WEIGHTS, REMOVE DIRECTION, ADD LOW RANK, or one a patch applied)",
        "is executed: the tensors it edits are computed with as a container compiled from the op",
        "stores them. If the session cannot do that exactly, INFER is refused with the reason and",
        "does not run the stored weights in their place (HELP UPDATE WEIGHTS; lists when).",
    ],
    operands: &[],
    refusals: &[
        "The container carries no tokenizer.json. A prompt of token ids is refused too.",
        "GENERATE on anything but a VINDEX3 container.",
        "GENERATE above 32 under the PUBLIC_EXPLORER profile.",
    ],
    related: &["EXPLAIN", "TRACE", "COMPILE", "USE"],
};

pub(super) static WALK: StatementHelp = StatementHelp {
    name: "WALK",
    aliases: &[],
    group: HelpGroup::Run,
    syntax: &[
        "WALK \"<prompt>\" [TOP <n>] [LAYERS {<a>-<b> | ALL}] [MODE {HYBRID | PURE | DENSE}] [COMPARE];",
    ],
    does: &[
        "Scans which gate features fire for the prompt's last token embedding, per layer. It is a",
        "browse of the feature space, not inference: no attention runs.",
    ],
    examples: &["WALK \"France\" TOP 10;", "WALK \"The capital of France is\" TOP 5 LAYERS 24-33;"],
    needs: &[Need::Backend, Need::Tokenizer],
    effect: &["Read-only."],
    operands: &[],
    refusals: &["The container carries no tokenizer.json."],
    related: &["DESCRIBE", "EXPLAIN", "INFER"],
};

pub(super) static EXPLAIN: StatementHelp = StatementHelp {
    name: "EXPLAIN",
    aliases: &["EXPLAIN WALK", "EXPLAIN INFER"],
    group: HelpGroup::Run,
    syntax: &[
        "EXPLAIN {INFER | WALK} \"<prompt>\" [LAYERS <a>-<b>] [VERBOSE] [TOP <n>] [RELATIONS ONLY] [WITH ATTENTION] [SYNTAX | KNOWLEDGE | OUTPUT | ALL LAYERS];",
    ],
    does: &[
        "EXPLAIN WALK prints the per-layer feature trace of a WALK. EXPLAIN INFER on a VINDEX3",
        "container prints the executable plan without running a token: each layer's ops and the",
        "tensors they read. The part of a tensor after \"::\" is the name the weight-edit statements take.",
    ],
    examples: &["EXPLAIN INFER \"x\";", "EXPLAIN WALK \"The capital of France is\" TOP 3;"],
    needs: &[
        Need::Backend,
        Need::Other("EXPLAIN WALK needs a tokenizer. EXPLAIN INFER on a VINDEX3 container needs none."),
    ],
    effect: &["Read-only."],
    operands: &[],
    refusals: &["EXPLAIN WALK when the container carries no tokenizer.json."],
    related: &["INFER", "WALK", "UPDATE WEIGHTS"],
};

pub(super) static TRACE: StatementHelp = StatementHelp {
    name: "TRACE",
    aliases: &[],
    group: HelpGroup::Run,
    syntax: &[
        "TRACE \"<prompt>\" [FOR \"<token>\"] [DECOMPOSE] [LAYERS <a>-<b>] [POSITIONS {LAST | ALL}] [SAVE \"<file>\"];",
    ],
    does: &[
        "Runs the model and reports the residual stream layer by layer. FOR tracks one answer token;",
        "DECOMPOSE splits attention from FFN; SAVE writes the trace to a file.",
    ],
    examples: &[
        "TRACE \"The capital of France is\";",
        "TRACE \"The capital of France is\" FOR \"Paris\";",
        "TRACE \"The capital of France is\" SAVE \"france.trace\";",
    ],
    needs: &[
        Need::Backend,
        Need::Tokenizer,
        Need::Other("On a VINDEX2 vindex: model weights (EXTRACT ... WITH ALL)."),
    ],
    effect: &[
        "Read-only unless SAVE is given.",
        concat!(executed_by!(), " run the same program: TRACE computes with pending stored-weight ops, or is"),
        "refused, exactly as INFER is.",
    ],
    operands: &[],
    refusals: &[
        "The container carries no tokenizer.json.",
        "Any clause (FOR, DECOMPOSE, LAYERS, POSITIONS, SAVE) on a VINDEX3 container: only the plain form runs there.",
        "SAVE in a batch after any earlier statement failed (HELP BATCH;).",
    ],
    related: &["INFER", "EXPLAIN"],
};

pub(super) static CAPTURE: StatementHelp = StatementHelp {
    name: "CAPTURE",
    aliases: &["ACTIVATIONS"],
    group: HelpGroup::Run,
    syntax: &[
        "CAPTURE <site> [AT LAYER <n> | AT LAYERS (<n>, ...) | AT LAYERS <lo>-<hi>] FOR \"<prompt>\"",
        "        [CONTINUE \"<text>\" | CONTINUE TOKENS (<id>, ...) | GENERATE <n>]",
        "        [POSITIONS {PROMPT_END | REPLY | ALL | LAST | (<p>, ...)}] TO \"<file>.npy\";",
        "CAPTURE (<site1>, <site2>, ...) [AT LAYER <n> | AT LAYERS (<n>, ...) | AT LAYERS <lo>-<hi>]",
        "        FOR \"<prompt>\" [CONTINUE ... | GENERATE <n>] [POSITIONS ...] TO \"<dir>\";",
    ],
    does: &[
        "Runs the bound program over a sequence, as INFER runs it, and writes the values it computed",
        "at one site to a NumPy .npy file (float32, format 1.0) with a sidecar <file>.npy.json.",
        "Nothing is recomputed outside the executor: every value is one the run produced.",
        "Sites inside a layer, which need AT LAYER or AT LAYERS:",
        "  residual             the residual after the layer",
        "  post_attention       the residual after the layer's attention/mixer, before its FFN",
        "  attn.head_out        softmax per-head output before o_proj ([num_q_heads * head_dim], gated; softmax layers only)",
        "  attn.weights         softmax per-head attention probability distributions ([n_layers, n_q_heads, seq_len] at LAST; softmax layers only)",
        "  short_conv.gate_b    ShortConv input gate B (ShortConv layers only)",
        "  short_conv.gate_c    ShortConv output gate C (ShortConv layers only)",
        "  short_conv.conv_out  ShortConv causal depthwise conv1d output conv(B * x) (ShortConv layers only)",
        "  short_conv.gated_y   ShortConv output-gated pre-out_proj activation C * conv(B * x) (ShortConv layers only)",
        "  ffn.input            the FFN's normed input (what its first projections multiply)",
        "  ffn.down_input       the input of the FFN's down projection",
        "  ffn.down_output      the down projection's output, before any post-FFN norm (dense FFN only)",
        "Sites after the last layer, which take no layer: final (the final-normed hidden state the",
        "output head reads) and logits (the whole vocabulary).",
        "The sequence is the prompt, encoded exactly as INFER encodes it (no chat template), then",
        "the continuation: CONTINUE \"<text>\" appends the text's tokens with no special tokens added,",
        "CONTINUE TOKENS appends the ids given, and GENERATE <n> appends the tokens INFER ... GENERATE",
        "<n> produces for the prompt. Positions count from 0 over the whole sequence. PROMPT_END is",
        "the prompt's last position, whose logits predict the first token after it; REPLY is every",
        "position from PROMPT_END to the second-to-last; LAST, the default, is the last position.",
        "The array is [positions, width], or [layers, positions, width] with AT LAYERS.",
        "At the last position, logits are the vector INFER ranks for the same tokens, bit for bit.",
        "Every site — including ffn.down_input, ffn.down_output and short_conv.* — is captured",
        "directly from INFER's one-shot batch prefill pass, with zero redundant decode passes.",
        "The sidecar records the statement, the container and the SHA-256 of its index.json, the",
        "model, the site, layers and positions (with the token at each and the token it predicts),",
        "every token id of the sequence and how many are the prompt's, \"executes\" (\"stored\" or",
        "\"patched\"), every patch in effect (its .vlp path and SHA-256 and each op's digest), the",
        "representation source and lowering, the dtype and shape, the SHA-256 of the .npy file and",
        "the LARQL version.",
    ],
    examples: &[
        "CAPTURE logits FOR \"The capital of France is\" TO \"logits.npy\";",
        "CAPTURE residual AT LAYER 1 FOR \"The capital of France is\" POSITIONS ALL TO \"residual.npy\";",
        "CAPTURE ffn.down_input AT LAYERS (0, 1) FOR \"The capital of France is\" CONTINUE \" Paris\" POSITIONS REPLY TO \"down_input.npy\";",
        "CAPTURE final FOR \"The capital of France is\" GENERATE 4 POSITIONS REPLY TO \"final.npy\";",
        "CAPTURE (post_attention, residual, logits) AT LAYERS 0-3 FOR \"The capital of France is\" TO \"cap_dir\";",
    ],
    needs: &[Need::Vindex3, Need::Tokenizer],
    effect: &[
        "Writes <file>.npy and <file>.npy.json and changes nothing in the session.",
        concat!(executed_by!(), " run the same program: CAPTURE computes with pending stored-weight ops,"),
        "or is refused, exactly as INFER is, and the sidecar names the ops it computed with.",
    ],
    operands: &[],
    refusals: &[
        "The session is bound to something other than a VINDEX3 container, or the container carries no tokenizer.json.",
        "An unknown site; AT LAYER missing on a site inside a layer, or given for final or logits; a layer the program does not have, or listed twice.",
        "A position outside the sequence or listed twice; POSITIONS REPLY with no continuation.",
        "A token id outside the embedding's vocabulary; a CONTINUE text that encodes to no tokens.",
        "ffn.down_output at a layer whose FFN is not dense; ffn.down_input where the backend does not serve it; short_conv.* at a non-ShortConv layer; attn.head_out / attn.weights at a non-softmax layer.",
        "Pending stored-weight ops the session cannot execute exactly (HELP UPDATE WEIGHTS; lists when).",
        "An output that does not end in .npy, or an output or sidecar that already exists: nothing is overwritten.",
        "After a failed statement in a batch (HELP BATCH;).",
    ],
    related: &["INFER", "TRACE", "DLA", "EXPORT WEIGHT", "APPLY PATCH", "BATCH"],
};

pub(super) static DLA: StatementHelp = StatementHelp {
    name: "DLA",
    aliases: &[],
    group: HelpGroup::Run,
    syntax: &[
        "DLA \"<prompt>\" FOR {\"<token_a>\" | ID <id_a>} VS {\"<token_b>\" | ID <id_b>} [LAYERS <lo>-<hi> | AT LAYER <n> | AT LAYERS (<n>, ...)] [TOP <k> [COLUMNS | NEURONS]] [TOP <m> HEADS] [TOP <c> CHANNELS];",
    ],
    does: &[
        "Computes exact Direct Logit Attribution for logit(token_a) - logit(token_b) at the prompt's",
        "final position in a single forward pass over the already-loaded VINDEX3 weights.",
        "Each target can be a single-token string literal or an explicit vocabulary token ID (ID <n>),",
        "avoiding multi-token ambiguity or leading-space confusion.",
        "Decomposes the pre-softcap logit difference additively into embedding + per-layer operator",
        "(attention or ShortConv/mixer) + per-layer FFN contributions using the linearized final norm.",
        "With TOP <k> COLUMNS (or TOP <k> NEURONS), linearizes each dense FFN's post-FFN norm (and",
        "residual/layer scale) to attribute each layer's FFN contribution down to individual W_down",
        "columns and prints the top <k> neurons ranked by |Col DLA| across the requested layers.",
        "With TOP <m> HEADS, linearizes each softmax layer's post-attention norm and slices o_proj by",
        "head to rank the top <m> attention heads by |Head DLA| across the requested softmax layers.",
        "With TOP <c> CHANNELS, linearizes each ShortConv layer's post-operator norm and attributes",
        "its operator contribution down to individual conv.out_proj channels (gated_y * (u · W_out)).",
    ],
    examples: &[
        "DLA \"The capital of France is\" FOR \" Paris\" VS \" London\";",
        "DLA \"The capital of France is\" FOR \" Paris\" VS \" London\" LAYERS 0-23 TOP 12 NEURONS;",
        "DLA \"The capital of France is\" FOR ID 4741 VS ID 4595 AT LAYERS (20, 22) TOP 8 HEADS;",
        "DLA \"The capital of France is\" FOR ID 4741 VS ID 4595 LAYERS 0-23 TOP 8 CHANNELS;",
    ],
    needs: &[Need::Vindex3, Need::Tokenizer],
    effect: &[
        "Read-only.",
        concat!(executed_by!(), " run the same program: DLA computes with pending stored-weight ops,"),
        "or is refused, exactly as INFER is.",
    ],
    operands: &[],
    refusals: &[
        "The session is bound to something other than a VINDEX3 container, or the container carries no tokenizer.json.",
        "FOR or VS encodes to zero or more than one token, or lies outside the vocabulary.",
        "A layer outside the program or listed twice, or TOP 0.",
        "A component without an output head, or with a non-single-stream residual topology.",
        "Pending stored-weight ops the session cannot execute exactly (HELP UPDATE WEIGHTS; lists when).",
    ],
    related: &["INFER", "CAPTURE", "TRACE", "LOGIT DIFF", "REMOVE DIRECTION", "UPDATE WEIGHTS"],
};

pub(super) static LOGIT_DIFF: StatementHelp = StatementHelp {
    name: "LOGIT DIFF",
    aliases: &["DIFF LOGIT DIFF"],
    group: HelpGroup::Run,
    syntax: &[
        "LOGIT DIFF \"<prompt>\" FOR {\"<token_a>\" | ID <id_a> | MAX_OTHER [EXCEPT (...)]} VS {\"<token_b>\" | ID <id_b> | MAX_OTHER [EXCEPT (...)]} [WITH DLA IF {< | <= | > | >=} <thresh> [AT LAYERS (...)] [TOP <k> NEURONS] [TOP <m> HEADS]];",
        "DIFF LOGIT DIFF \"<prompt>\" FOR {\"<token_a>\" | ID <id_a> | MAX_OTHER [EXCEPT (...)]} VS {\"<token_b>\" | ID <id_b> | MAX_OTHER [EXCEPT (...)]} [WITH DLA IF {< | <= | > | >=} <thresh> [AT LAYERS (...)] [TOP <k> NEURONS] [TOP <m> HEADS]];",
    ],
    does: &[
        "Fast forward-only computation of logit(token_a) - logit(token_b) at the prompt's final",
        "position. For concrete token pairs, skips all per-layer taps, weight dequantization, and",
        "the full vocabulary projection — evaluating ONLY the 2 target vocabulary rows with",
        "bit-exact parity to DLA. Passing MAX_OTHER [EXCEPT (\"<t1>\", ID <n>, ...)] on either FOR",
        "or VS contrasts against the highest-logit non-excluded vocabulary token.",
        "Appending WITH DLA IF <op> <thresh> triggers targeted DLA / DIFF DLA in the same hot",
        "session only when the condition holds, reusing Stage-1 layer residuals or prefix-trie KV.",
        "DIFF LOGIT DIFF compares the active session state (OVERLAY / SOFT_PROMPT / live edits)",
        "against the untouched bound Base container, caching Base final hidden states across",
        "subsequent overlays for rapid multi-checkpoint screening.",
    ],
    examples: &[
        "LOGIT DIFF \"The capital of France is\" FOR \" Paris\" VS \" London\";",
        "LOGIT DIFF \"The capital of France is\" FOR ID 4741 VS ID 4595;",
        "LOGIT DIFF \"The capital of France is\" FOR MAX_OTHER EXCEPT (\" London\") VS \" London\";",
    ],
    needs: &[Need::Vindex3, Need::Tokenizer],
    effect: &[
        "Read-only.",
        concat!(executed_by!(), " run the same program: LOGIT DIFF computes with pending stored-weight ops"),
        "and active overlays or soft prompts, or is refused, exactly as INFER is.",
    ],
    operands: &[],
    refusals: &[
        "The session is not bound to a VINDEX3 container, or the container carries no tokenizer.json.",
        "FOR or VS encodes to zero or more than one token, or lies outside the vocabulary.",
    ],
    related: &["DLA", "DIFF", "INFER", "OVERLAY", "LOAD SOFT_PROMPT"],
};
