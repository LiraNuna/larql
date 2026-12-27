//! The production `PlanBackend` impl.

use super::super::backend::{
    AttentionCall, AttentionOut, AttentionStepCall, AttentionStepOut, ExpertSlices, FfnCall,
    FfnManyCall, NormCall, PlanBackend, ProjectCall, RoutedFfnCall, WeightSlice,
};
use super::super::cpu::physical::{
    kquant_execution, project_matrix, project_matrix_many, ExecutorProjections,
};
use super::super::lowering::LoweringIdentity;
use super::super::observe::AttentionHeadRecord;
use super::super::prefetch;
use super::super::realization::{RepresentationFacts, Selection, SelectionRefusal};
use super::super::routing_trace;
use super::super::stages::{stage, Stage};
use super::super::timing::{timed, OpClass};
use crate::error::VindexError;
use crate::format::vindex3::opplan::planned::PlannedOperand;
use larql_compute::cpu::ops::moe::math::matmul_vec;
use larql_compute::residual::{layer_norm_eps, rms_norm_eps};
use larql_compute::MoeGateRule;
use larql_models::config::{GateUpBranch, NormType};

#[allow(unused_imports)]
use super::*;

impl PlanBackend for ProductionBackend {
    fn dense_projector(&self) -> &dyn super::super::gated_delta::DenseProjections {
        &ExecutorProjections
    }

    /// **The policy.** One decision per matrix, producing the resident
    /// form here and the kernel at [`project_rows`] — see
    /// [`PhysicalProjectionPlan`] and [`select_cpu`].
    fn select(
        &self,
        operand: &PlannedOperand,
        facts: &RepresentationFacts,
    ) -> Result<Selection, Box<SelectionRefusal>> {
        select_cpu_with(
            operand,
            facts,
            self.kquant.unwrap_or_else(kquant_execution),
            self.nvfp4,
        )
    }

    fn name(&self) -> &str {
        if self.is_q8k() {
            Q8K_NAME
        } else if self.is_nvfp4_q8() {
            NVFP4_Q8_NAME
        } else {
            NAME
        }
    }

    fn identity(&self) -> LoweringIdentity {
        if self.is_q8k() {
            LoweringIdentity::new(Q8K_IDENTITY_FAMILY, Q8K_IDENTITY_REVISION)
        } else if self.is_nvfp4_q8() {
            LoweringIdentity::new(NVFP4_Q8_IDENTITY_FAMILY, NVFP4_Q8_IDENTITY_REVISION)
        } else {
            LoweringIdentity::new(IDENTITY_FAMILY, IDENTITY_REVISION)
        }
    }

    fn identity_covers_settings(&self) -> bool {
        true
    }

    fn embed(&self, table: &[f32], hidden: usize, token: u32, scale: Option<f32>) -> Vec<f32> {
        let _t = timed(OpClass::Embed);
        let row = &table[token as usize * hidden..(token as usize + 1) * hidden];
        match scale {
            Some(scale) => row.iter().map(|v| v * scale).collect(),
            None => row.to_vec(),
        }
    }

    fn norm(&self, call: NormCall<'_>) -> Vec<f32> {
        let _t = timed(OpClass::Norm);
        let weight = (!call.weight.is_empty()).then(|| call.weight.to_vec());
        let normed = match call.kind {
            NormType::RmsNorm => rms_norm_eps(
                &as_row(call.x),
                weight.as_ref(),
                call.weight_offset,
                call.eps,
            ),
            // The production layer-norm kernel takes the bias itself.
            NormType::LayerNorm => layer_norm_eps(
                &as_row(call.x),
                weight.as_ref(),
                (!call.bias.is_empty()).then(|| call.bias.to_vec()).as_ref(),
                call.eps,
            ),
        };
        let mut out = from_row(normed);
        // RMSNorm has no bias in its kernel; a declared one is added after
        // the gain, as the reference does.
        if call.kind == NormType::RmsNorm && !call.bias.is_empty() {
            add_bias_in_place(&mut out, call.bias);
        }
        out
    }

    fn project(&self, call: ProjectCall<'_>) -> Result<Vec<f32>, VindexError> {
        project_matrix(&call.weight, call.x, call.out_dim, call.in_dim)
    }

    fn attention(&self, call: AttentionCall<'_>) -> Result<AttentionOut, VindexError> {
        let (out, _, _) = Self::attention_batched(&call, 0, false, false)?;
        Ok(out)
    }

    fn attention_last_row(&self, call: AttentionCall<'_>) -> Result<AttentionOut, VindexError> {
        let last = call.inputs.len().saturating_sub(1);
        let (out, _, _) = Self::attention_batched(&call, last, false, false)?;
        Ok(out)
    }

    fn serves_attn_head_out(&self) -> bool {
        true
    }

    fn serves_attn_weights(&self) -> bool {
        true
    }

    fn attention_observed(
        &self,
        call: AttentionCall<'_>,
        want_head_out: bool,
        want_weights: bool,
    ) -> Result<(AttentionOut, Option<Vec<Vec<f32>>>, Option<Vec<Vec<f32>>>), VindexError> {
        Self::attention_batched(&call, 0, want_head_out, want_weights)
    }

    fn attention_step(&self, step: AttentionStepCall<'_>) -> Result<AttentionStepOut, VindexError> {
        Self::attention_step_tapped(step, None, None)
    }

    fn attention_step_with_captures(
        &self,
        step: AttentionStepCall<'_>,
        want_head_out: bool,
        want_weights: bool,
    ) -> Result<(AttentionStepOut, Option<Vec<f32>>, Option<Vec<f32>>), VindexError> {
        Self::attention_step_capturing(step, want_head_out, want_weights)
    }

    fn serves_attention_heads(&self) -> bool {
        true
    }

    fn attention_step_observed(
        &self,
        step: AttentionStepCall<'_>,
        tap: &mut dyn FnMut(AttentionHeadRecord<'_>),
    ) -> Result<AttentionStepOut, VindexError> {
        Self::attention_step_tapped(step, Some(tap), None)
    }

    fn serves_head_intervention(&self) -> bool {
        true
    }

    fn attention_step_intervened(
        &self,
        step: AttentionStepCall<'_>,
        tap: Option<&mut dyn FnMut(AttentionHeadRecord<'_>)>,
        head_intervene: &mut super::super::backend::HeadIntervene<'_>,
    ) -> Result<AttentionStepOut, VindexError> {
        Self::attention_step_tapped(step, tap, Some(head_intervene))
    }

    fn serves_fixed_edge(&self) -> bool {
        true
    }

    fn attention_step_edged(
        &self,
        step: AttentionStepCall<'_>,
        edges: &[super::super::fixed_edge::ResolvedEdge],
        head_intervene: Option<&mut super::super::backend::HeadIntervene<'_>>,
    ) -> Result<(AttentionStepOut, Vec<super::super::fixed_edge::EdgeFiring>), VindexError> {
        Self::attention_step_edged_impl(step, edges, head_intervene)
    }

    fn ffn(&self, call: FfnCall<'_>) -> Result<Vec<f32>, VindexError> {
        self.ffn_observed(call, &mut |_| {})
    }

    fn serves_ffn_down_input(&self) -> bool {
        true
    }

    fn ffn_observed(
        &self,
        call: FfnCall<'_>,
        tap: &mut dyn FnMut(&[f32]),
    ) -> Result<Vec<f32>, VindexError> {
        require_executable_gate("production", call.gate_policy)?;
        refuse_gated_up_bias("production", call.gate.is_some(), call.up_bias)?;
        let mut up = project_matrix(&call.up, call.x, call.intermediate, call.hidden)?;
        if let Some(bias) = call.up_bias {
            add_bias_in_place(&mut up, bias);
        }
        let gate = match call.gate {
            Some(w) => Some(project_matrix(&w, call.x, call.intermediate, call.hidden)?),
            None => None,
        };
        let inner = ffn_activation(gate.as_deref(), &up, call.activation, call.gate_policy)?;
        tap(&inner);
        let mut out = project_matrix(&call.down, &inner, call.hidden, call.intermediate)?;
        if let Some(bias) = call.down_bias {
            add_bias_in_place(&mut out, bias);
        }
        Ok(out)
    }

    /// **CPU-7C2.** The dense FFN over several positions, with each
    /// projection taken as ONE weight traversal.
    ///
    /// The activation stays per position — it is elementwise, it is small
    /// against the projections, and grouping it would be a change to the
    /// arithmetic rather than to the schedule.
    ///
    /// Note what is NOT here: no `par_iter` over positions. Rows own the
    /// machine and positions live inside the row traversal. The previous
    /// shape ran positions in parallel and each of them re-entered the
    /// executor, where `caller_owns_the_machine` collapsed every
    /// projection to a single worker — CPU-7C1 measured that as
    /// `slabs/call` 5.03 -> 2.81 and a 42% loss against serial decode.
    fn ffn_many(&self, call: FfnManyCall<'_>) -> Result<Vec<Vec<f32>>, VindexError> {
        self.ffn_many_observed(call, &mut |_, _| {})
    }

    fn ffn_many_observed(
        &self,
        call: FfnManyCall<'_>,
        tap: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<Vec<Vec<f32>>, VindexError> {
        require_executable_gate("production", call.gate_policy)?;
        refuse_gated_up_bias("production", call.gate.is_some(), call.up_bias)?;
        let mut ups = project_matrix_many(&call.up, call.xs, call.intermediate, call.hidden)?;
        if let Some(bias) = call.up_bias {
            for up in ups.iter_mut() {
                add_bias_in_place(up, bias);
            }
        }
        let gates = match &call.gate {
            Some(w) => Some(project_matrix_many(
                w,
                call.xs,
                call.intermediate,
                call.hidden,
            )?),
            None => None,
        };
        let inners: Vec<Vec<f32>> = (0..call.xs.len())
            .map(|p| {
                ffn_activation(
                    gates.as_ref().map(|g| g[p].as_slice()),
                    &ups[p],
                    call.activation,
                    call.gate_policy,
                )
            })
            .collect::<Result<_, _>>()?;
        for (p, inner) in inners.iter().enumerate() {
            tap(p, inner);
        }
        let refs: Vec<&[f32]> = inners.iter().map(Vec::as_slice).collect();
        let mut outs = project_matrix_many(&call.down, &refs, call.hidden, call.intermediate)?;
        if let Some(bias) = call.down_bias {
            for out in outs.iter_mut() {
                add_bias_in_place(out, bias);
            }
        }
        Ok(outs)
    }

    fn routed_ffn(&self, call: RoutedFfnCall<'_>) -> Result<Vec<f32>, VindexError> {
        self.routed_ffn_impl(call, None)
    }
    fn routed_ffn_placed(
        &self,
        call: RoutedFfnCall<'_>,
        layer: usize,
        provider: &dyn super::super::routed_experts::RoutedExpertProvider,
    ) -> Result<Vec<f32>, VindexError> {
        self.routed_ffn_impl(call, Some((layer, provider)))
    }
    fn routed_ffn_placed_rows(
        &self,
        calls: &[RoutedFfnCall<'_>],
        layer: usize,
        provider: &dyn super::super::routed_experts::RoutedExpertProvider,
    ) -> Result<Vec<Vec<f32>>, VindexError> {
        use super::super::routed_experts::{reduce_rows, ExpertRow};
        if calls.is_empty() {
            return Err(VindexError::Parse(
                "multi-row routed call carries no row".into(),
            ));
        }
        let hidden = calls[0].hidden;
        if calls.iter().any(|call| call.hidden != hidden) {
            return Err(VindexError::Parse(
                "multi-row routed call mixes hidden widths".into(),
            ));
        }
        // Route every row exactly as the single-row path does, before any
        // expert runs: the provider only ever sees ids, never weights.
        let mut selected = Vec::with_capacity(calls.len());
        for (index, call) in calls.iter().enumerate() {
            let id = u32::try_from(index)
                .map_err(|_| VindexError::Parse("too many rows in one routed call".into()))?;
            let routed = self.route(call)?;
            routing_trace::record(&routed);
            selected.push((id, routed));
        }
        let ids: Vec<Vec<usize>> = selected
            .iter()
            .map(|(_, routed)| routed.iter().map(|(expert, _)| *expert).collect())
            .collect();
        let rows: Vec<ExpertRow<'_>> = calls
            .iter()
            .zip(&selected)
            .zip(&ids)
            .map(|((call, (id, _)), experts)| ExpertRow {
                id: *id,
                input: call.x,
                experts,
            })
            .collect();
        let outputs = provider.apply_rows(layer, &rows)?;
        reduce_rows(&selected, outputs, hidden)
    }
    fn expert_transform(
        &self,
        call: super::super::routed_experts::ExpertTransformCall<'_>,
    ) -> Result<Vec<f32>, VindexError> {
        use super::super::routed_experts::ExpertWeights;
        if call.hidden == 0
            || call.intermediate == 0
            || call.x.len() != call.hidden
            || call.x.iter().any(|v| !v.is_finite())
        {
            return Err(VindexError::Parse(
                "expert input dimensions or finiteness mismatch".into(),
            ));
        }
        match call.weights {
            ExpertWeights::Fused {
                gate_up,
                down,
                layout,
                gate_up_bias,
                down_bias,
            } => {
                let two_inter = call
                    .intermediate
                    .checked_mul(FUSED_BRANCHES)
                    .ok_or_else(|| VindexError::Parse("expert width overflow".into()))?;
                let g = gate_up.as_f32()?;
                let d = down.as_f32()?;
                if two_inter.checked_mul(call.hidden) != Some(g.len())
                    || call.hidden.checked_mul(call.intermediate) != Some(d.len())
                    || gate_up_bias.is_some_and(|b| b.len() != two_inter)
                    || down_bias.is_some_and(|b| b.len() != call.hidden)
                {
                    return Err(VindexError::Parse(
                        "expert projection or bias dimensions mismatch".into(),
                    ));
                }
                let mut fused = matmul_vec(call.x, g, two_inter, call.hidden);
                add_expert_bias(&mut fused, gate_up_bias, 0);
                let rule = MoeGateRule::from_arch(call.gate_policy, call.activation);
                let inner: Vec<f32> = (0..call.intermediate)
                    .map(|i| {
                        rule.combine(
                            fused[layout.row(GateUpBranch::Gate, i, call.intermediate)],
                            fused[layout.row(GateUpBranch::Up, i, call.intermediate)],
                        )
                    })
                    .collect();
                let mut out = matmul_vec(&inner, d, call.hidden, call.intermediate);
                add_expert_bias(&mut out, down_bias, 0);
                Ok(out)
            }
            ExpertWeights::Separate { gate, up, down } => {
                let g = project_matrix(&gate, call.x, call.intermediate, call.hidden)?;
                let u = project_matrix(&up, call.x, call.intermediate, call.hidden)?;
                let rule = MoeGateRule::from_arch(call.gate_policy, call.activation);
                let inner: Vec<f32> = g
                    .iter()
                    .zip(&u)
                    .map(|(g, u)| rule.combine(*g, *u))
                    .collect();
                project_matrix(&down, &inner, call.hidden, call.intermediate)
            }
        }
    }

    fn output_head(
        &self,
        projection: super::super::backend::WeightSlice<'_>,
        vocab: usize,
        hidden: usize,
        x: &[f32],
        multiplier: Option<f64>,
        softcapping: Option<f32>,
    ) -> Result<Vec<f32>, VindexError> {
        let mut logits = project_matrix(&projection, x, vocab, hidden)?;
        // The vocabulary pass only — 248320 elements of multiplier and
        // softcap, which is real work and nothing to do with the matmul
        // that produced them.
        let _t = timed(OpClass::Logits);
        for logit in &mut logits {
            if let Some(multiplier) = multiplier {
                *logit *= multiplier as f32;
            }
            if let Some(cap) = softcapping {
                *logit = cap * (*logit / cap).tanh();
            }
        }
        Ok(logits)
    }

    fn output_head_many(
        &self,
        projection: super::super::backend::WeightSlice<'_>,
        vocab: usize,
        hidden: usize,
        xs: &[&[f32]],
        multiplier: Option<f64>,
        softcapping: Option<f32>,
    ) -> Result<Vec<Vec<f32>>, VindexError> {
        let mut all = project_matrix_many(&projection, xs, vocab, hidden)?;
        let _t = timed(OpClass::Logits);
        if multiplier.is_some() || softcapping.is_some() {
            all.par_iter_mut().for_each(|logits| {
                for logit in logits {
                    if let Some(m) = multiplier {
                        *logit *= m as f32;
                    }
                    if let Some(cap) = softcapping {
                        *logit = cap * (*logit / cap).tanh();
                    }
                }
            });
        }
        Ok(all)
    }

    fn residual_add(&self, acc: &mut [f32], delta: &[f32]) {
        let _t = timed(OpClass::Residual);
        for (a, b) in acc.iter_mut().zip(delta) {
            *a += b;
        }
    }
}

impl ProductionBackend {
    /// Router projection and top-k selection for one row: `(expert, weight)`
    /// in production selection order. Shared by the single-row and multi-row
    /// paths so both select from identical arithmetic.
    fn route(&self, call: &RoutedFfnCall<'_>) -> Result<Vec<(usize, f32)>, VindexError> {
        let _stage = stage(Stage::Router);
        let routed_input = router_input(call)?;
        // The router's `k` is the width of what it READS, which is
        // not `call.hidden` once the experts run behind a bottleneck:
        // `call.hidden` is then the latent width, while the router
        // still projects from the block input. Taking it from the
        // vector itself keeps the two impossible to desync.
        let k = routed_input.len();
        let mut logits = matmul_vec(&routed_input, call.router, call.experts, k);
        select_experts(call, &mut logits)
    }

    pub(super) fn routed_ffn_impl(
        &self,
        call: RoutedFfnCall<'_>,
        placed: Option<(
            usize,
            &dyn super::super::routed_experts::RoutedExpertProvider,
        )>,
    ) -> Result<Vec<f32>, VindexError> {
        let started = super::super::profile::enabled().then(std::time::Instant::now);
        let selected = self.route(&call)?;
        let router_ns = started.map(|s| s.elapsed().as_nanos() as u64);
        routing_trace::record(&selected);
        if placed.is_none() {
            if let ExpertSlices::Separate {
                gate,
                up,
                down,
                access,
            } = &call.weights
            {
                // The selected experts' pages, ahead of the loop that reads
                // them — the access realization, timed apart from the loop
                // so a fault moved is a fault moved, not a fault removed.
                let _prefetch = stage(Stage::Prefetch);
                let ranges: Vec<prefetch::Range> = selected
                    .iter()
                    .flat_map(|(e, _)| [&gate[*e], &up[*e], &down[*e]])
                    .filter_map(|w| match w {
                        WeightSlice::Bf16(rows) => Some(prefetch::Range::of(rows)),
                        WeightSlice::F32(rows) => Some(prefetch::Range::of(rows)),
                        _ => None,
                    })
                    .collect();
                let parallelism = super::super::cpu::shared()
                    .map(|e| e.workers())
                    .unwrap_or(1);
                prefetch::prefetch(*access, &ranges, parallelism);
            }
        }
        let _stage = stage(Stage::RoutedExperts);
        let dispatch = started.map(|_| std::time::Instant::now());
        let mut local_expert_ns = 0u64;
        let rows = match placed {
            Some((layer, provider)) => {
                let ids: Vec<usize> = selected.iter().map(|(id, _)| *id).collect();
                provider.apply(layer, call.x, &ids)?
            }
            None => selected
                .iter()
                .map(|(expert, _)| {
                    let transform = started.map(|_| std::time::Instant::now());
                    let row = self.expert_transform(call.expert_transform(*expert)?)?;
                    if let Some(transform) = transform {
                        local_expert_ns += transform.elapsed().as_nanos() as u64;
                    }
                    Ok(super::super::routed_experts::ExpertOutput {
                        expert: *expert,
                        row,
                    })
                })
                .collect::<Result<Vec<_>, VindexError>>()?,
        };
        let dispatch_ns = dispatch.map(|s| s.elapsed().as_nanos() as u64);
        let reduction = started.map(|_| std::time::Instant::now());
        let result = super::super::routed_experts::reduce_selected(&selected, rows, call.hidden);
        if let (Some(started), Some(reduction)) = (started, reduction) {
            let reduction_ns = reduction.elapsed().as_nanos() as u64;
            super::super::profile::record_provider_call(serde_json::json!({
                "kind": "routed_ffn", "layer": super::super::profile::current_layer(),
                "remote": placed.is_some(), "selected_count": selected.len(),
                "router_ns": router_ns, "dispatch_ns": dispatch_ns,
                "local_expert_ns": placed.is_none().then_some(local_expert_ns),
                "reduction_ns": reduction_ns, "total_ns": started.elapsed().as_nanos() as u64,
                "complete": result.is_ok(),
            }));
        }
        result
    }

    /// Batched softmax attention using weight-stationary `project_matrix_many` across all
    /// `q_proj`, `k_proj`, `v_proj`, optional `gate_proj`, and `o_proj` projections when
    /// `call.inputs.len() >= 2` (exact bit-for-bit parity with the single-token path).
    #[allow(clippy::type_complexity)]
    fn attention_batched(
        call: &AttentionCall<'_>,
        first_output: usize,
        want_head_out: bool,
        want_weights: bool,
    ) -> Result<(AttentionOut, Option<Vec<Vec<f32>>>, Option<Vec<Vec<f32>>>), VindexError> {
        let seq = call.inputs.len();
        if seq <= 1 {
            let projected: Vec<ProjectedAttention> = call
                .inputs
                .iter()
                .enumerate()
                .map(|(position, pre)| Self::project_position(call, position, pre))
                .collect::<Result<_, VindexError>>()?;
            let mut queries = Vec::with_capacity(seq);
            let mut keys = Vec::with_capacity(seq);
            let mut values = Vec::with_capacity(seq);
            let mut gates: Vec<Option<Vec<f32>>> = Vec::with_capacity(seq);
            for ProjectedAttention {
                qkv: (q, k, v),
                gate,
            } in projected
            {
                queries.push(q);
                keys.push(k);
                values.push(v);
                gates.push(gate);
            }
            let out_len = seq.saturating_sub(first_output);
            let mut outputs = Vec::with_capacity(out_len);
            let mut head_outs = want_head_out.then(|| Vec::with_capacity(out_len));
            let mut weights = want_weights.then(|| Vec::with_capacity(out_len));
            for (position, query) in queries.iter().enumerate().skip(first_output) {
                let (out, ho, w) = Self::attend_position_observed(
                    call,
                    position,
                    query,
                    |p| keys[p].as_slice(),
                    |p| values[p].as_slice(),
                    &call.inputs[position],
                    gates[position].as_deref(),
                    want_head_out,
                    want_weights,
                )?;
                outputs.push(out);
                if let (Some(dst), Some(v)) = (head_outs.as_mut(), ho) {
                    dst.push(v);
                }
                if let (Some(dst), Some(v)) = (weights.as_mut(), w) {
                    dst.push(v);
                }
            }
            return Ok((
                AttentionOut {
                    outputs,
                    keys,
                    values,
                },
                head_outs,
                weights,
            ));
        }

        use super::super::backend::GateCall;
        use super::super::kernels::{gather_fused_half, FusedHalf};
        use larql_models::config::{
            GateActivation, GateCombine, GateGranularity, GatePlacement, GateSource,
        };

        let head_dim = call.head_dim;
        let q_rows = call.num_q_heads * head_dim;
        let kv_rows = call.num_kv_heads * head_dim;
        let x_refs: Vec<&[f32]> = call.inputs.iter().map(Vec::as_slice).collect();
        let fused_gate = matches!(
            call.gate.as_ref().map(|g| g.spec.source),
            Some(GateSource::FusedQueryProjection)
        );

        let (mut queries, mut gates): (Vec<Vec<f32>>, Vec<Option<Vec<f32>>>) = if fused_gate {
            let fulls = project_matrix_many(&call.w_q, &x_refs, q_rows * 2, call.hidden)?;
            let mut qs = Vec::with_capacity(seq);
            let mut gs = Vec::with_capacity(seq);
            for full in &fulls {
                qs.push(gather_fused_half(
                    full,
                    call.num_q_heads,
                    head_dim,
                    FusedHalf::Query,
                ));
                gs.push(Some(gather_fused_half(
                    full,
                    call.num_q_heads,
                    head_dim,
                    FusedHalf::Gate,
                )));
            }
            (qs, gs)
        } else {
            let qs = project_matrix_many(&call.w_q, &x_refs, q_rows, call.hidden)?;
            (qs, vec![None; seq])
        };
        let mut keys = project_matrix_many(&call.w_k, &x_refs, kv_rows, call.hidden)?;
        let mut values = project_matrix_many(&call.w_v, &x_refs, kv_rows, call.hidden)?;

        // Batch independent gate projection when `GateSource::AttentionInput`.
        let gate_granularity: Option<GateGranularity> =
            if let Some(GateCall { spec, weight }) = &call.gate {
                let GateActivation::Sigmoid = spec.activation;
                let GateCombine::ElementwiseMultiply = spec.combine;
                let GatePlacement::AfterAggregationBeforeOutputProjection = spec.placement;
                if matches!(spec.source, GateSource::AttentionInput) {
                    let gate_rows = match spec.granularity {
                        GateGranularity::PerHead => call.num_q_heads,
                        GateGranularity::PerElement => q_rows,
                    };
                    let gs = project_matrix_many(weight, &x_refs, gate_rows, call.hidden)?;
                    for (dst, g) in gates.iter_mut().zip(gs) {
                        *dst = Some(g);
                    }
                }
                Some(spec.granularity)
            } else {
                None
            };

        // Condition Q/K/V per position in parallel (bias + QK-norm + RoPE).
        queries
            .par_iter_mut()
            .zip(keys.par_iter_mut())
            .zip(values.par_iter_mut())
            .enumerate()
            .try_for_each(|(position, ((q, k), v))| -> Result<(), VindexError> {
                add_projection_biases(call, q, k, v);
                condition_v_in_place(call, v);
                condition_qk_in_place_keeping(call, position, q, k, None)?;
                Ok(())
            })?;

        // Parallel causal SDPA + output gate across requested positions (no weight matrix traffic).
        let pairs: Vec<(Vec<f32>, Option<Vec<f32>>)> = queries
            .par_iter()
            .enumerate()
            .skip(first_output)
            .map(|(position, query)| {
                let mut kept: Vec<Vec<f32>> = Vec::new();
                let mut concat = aggregate_heads_keeping(
                    call,
                    position,
                    query,
                    |p| keys[p].as_slice(),
                    |p| values[p].as_slice(),
                    want_weights.then_some(&mut kept),
                );
                let weights_row = want_weights.then(|| {
                    let seq_len = call.inputs.len().max(position + 1);
                    let start = source_start(call, position);
                    let active = position + 1 - start;
                    let mut row = vec![0.0f32; call.num_q_heads * seq_len];
                    for (h, dist) in kept.iter().enumerate() {
                        let copy_len = active.min(dist.len());
                        row[h * seq_len + start..h * seq_len + start + copy_len]
                            .copy_from_slice(&dist[..copy_len]);
                    }
                    row
                });
                if let (Some(granularity), Some(gvals)) = (gate_granularity, &gates[position]) {
                    let _t = timed(OpClass::OutputGate);
                    match granularity {
                        GateGranularity::PerHead => {
                            for (head_slice, &g) in concat.chunks_exact_mut(head_dim).zip(gvals) {
                                let factor = 1.0 / (1.0 + (-g).exp());
                                for c in head_slice {
                                    *c *= factor;
                                }
                            }
                        }
                        GateGranularity::PerElement => {
                            for (c, g) in concat.iter_mut().zip(gvals) {
                                *c *= 1.0 / (1.0 + (-g).exp());
                            }
                        }
                    }
                }
                (concat, weights_row)
            })
            .collect();

        let out_len = seq.saturating_sub(first_output);
        let mut concats = Vec::with_capacity(out_len);
        let mut weights_out = want_weights.then(|| Vec::with_capacity(out_len));
        for (concat, w) in pairs {
            concats.push(concat);
            if let (Some(dst), Some(wr)) = (weights_out.as_mut(), w) {
                dst.push(wr);
            }
        }
        let head_outs = want_head_out.then(|| concats.clone());

        // Single batched weight-stationary projection for `o_proj` across all positions!
        let concat_refs: Vec<&[f32]> = concats.iter().map(Vec::as_slice).collect();
        let mut outputs = project_matrix_many(&call.w_o, &concat_refs, call.hidden, q_rows)?;
        for out in &mut outputs {
            add_output_bias(call, out);
        }
        Ok((
            AttentionOut {
                outputs,
                keys,
                values,
            },
            head_outs,
            weights_out,
        ))
    }
}
