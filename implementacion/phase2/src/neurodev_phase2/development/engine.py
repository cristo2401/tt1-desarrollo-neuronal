"""Motor síncrono: preflight -> candidato -> migración -> shadow -> commit/rollback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor, nn

from neurodev_phase2.development.actions import (
    PruneKind,
    RollbackReason,
    StructuralAction,
    TransactionState,
    WidenInitialization,
)
from neurodev_phase2.development.events import (
    InMemoryStructuralEvents,
    StructuralEventSink,
    StructuralEventType,
)
from neurodev_phase2.development.history import ArchitectureHistoryStore
from neurodev_phase2.development.identity import (
    ArchitectureSnapshot,
    evolve_snapshot,
)
from neurodev_phase2.development.proposals import MutationProposal
from neurodev_phase2.development.rollback import capture_rng, restore_rng
from neurodev_phase2.development.transaction import (
    MutationExecutionContext,
    MutationResult,
    OrganismState,
)
from neurodev_phase2.development.validation import ShadowThresholds, validate_shadow
from neurodev_phase2.models.dynamic_mlp import DynamicMLP
from neurodev_phase2.models.small_cnn import SmallCNN
from neurodev_phase2.morphisms.add_residual import add_zero_residual_block
from neurodev_phase2.morphisms.base import MorphismResult
from neurodev_phase2.morphisms.compaction import parameter_count
from neurodev_phase2.morphisms.optimizer_transfer import transfer_adamw
from neurodev_phase2.morphisms.prune_conv import (
    prune_widen_duplicates as prune_conv_widen_duplicates,
)
from neurodev_phase2.morphisms.prune_linear import (
    compact_linear,
    logical_prune,
)
from neurodev_phase2.morphisms.prune_linear import (
    prune_widen_duplicates as prune_linear_widen_duplicates,
)
from neurodev_phase2.morphisms.remove_residual import remove_dormant_residual_block
from neurodev_phase2.morphisms.widen_conv import widen_conv
from neurodev_phase2.morphisms.widen_linear import widen_linear


@dataclass(frozen=True, slots=True)
class StructuralSafetyKernel:
    hard_parameter_cap: int = 1_500_000
    cpu_float64_tolerance: float = 1e-8
    float32_tolerance: float = 1e-5
    float32_relative_tolerance: float = 1e-5
    max_loss_shock: float = 1e-8

    def thresholds_for(self, model: nn.Module) -> ShadowThresholds:
        parameter = next(model.parameters())
        if parameter.dtype is torch.float64:
            absolute = self.cpu_float64_tolerance
            relative = self.cpu_float64_tolerance
        else:
            absolute = self.float32_tolerance
            relative = self.float32_relative_tolerance
        return ShadowThresholds(absolute, relative, 1.0, self.max_loss_shock)


class StructuralEngine:
    def __init__(
        self,
        state: OrganismState,
        safety: StructuralSafetyKernel | None = None,
        events: StructuralEventSink | None = None,
        history_dir: Path | None = None,
    ) -> None:
        self.state = state
        self.safety = safety or StructuralSafetyKernel()
        self.events: StructuralEventSink = (
            events if events is not None else InMemoryStructuralEvents()
        )
        self.history = ArchitectureHistoryStore(history_dir) if history_dir else None
        self.candidate_build_count = 0

    def mutate(
        self,
        proposal: MutationProposal,
        shadow_observations: Tensor,
        shadow_targets: Tensor | None = None,
        context: MutationExecutionContext | None = None,
    ) -> MutationResult:
        before_state = self.state
        before_hash = before_state.architecture.architecture_hash
        params_before = parameter_count(before_state.model)
        flops_before = _estimate_forward_flops(before_state.model, shadow_observations)
        parameter_bytes_before = _parameter_bytes(before_state.model)
        vram_before = _current_vram(before_state.model)
        common = {
            "action_type": proposal.action.value,
            "target_module_id": proposal.target_module_id,
            "target_unit_ids": proposal.indices,
            "action_parameters": proposal.to_dict(),
            "architecture_hash_before": before_hash,
            "params_before": params_before,
            "flops_before": flops_before,
            "vram_before": vram_before,
        }
        self.events.emit(
            StructuralEventType.STRUCTURE_PROPOSED,
            proposal.mutation_id,
            **common,
        )
        if proposal.action is StructuralAction.NOOP:
            self.events.emit(
                StructuralEventType.STRUCTURE_COMMITTED,
                proposal.mutation_id,
                **common,
                status="NOOP",
                architecture_hash_after=before_hash,
                params_after=params_before,
            )
            return MutationResult(
                proposal.mutation_id,
                TransactionState.COMMITTED,
                True,
                None,
                None,
                None,
                before_hash,
                before_hash,
                params_before,
                params_before,
            )
        execution_context = context or MutationExecutionContext()
        if not execution_context.checkpoint_available:
            return self._reject(
                proposal, before_hash, params_before, RollbackReason.CHECKPOINT_FAILURE
            )
        if not execution_context.is_safe or any(
            parameter.grad is not None for parameter in before_state.model.parameters()
        ):
            return self._reject(proposal, before_hash, params_before, RollbackReason.INVALID_GRAPH)
        estimated = self._estimate_candidate_parameters(proposal)
        if estimated > self.safety.hard_parameter_cap:
            return self._reject(
                proposal, before_hash, params_before, RollbackReason.BUDGET_EXCEEDED
            )

        rng_before = capture_rng()
        build_started = perf_counter()
        try:
            morphism = self._build_candidate(proposal)
            _synchronize_model(morphism.model)
            self.candidate_build_count += 1
            params_after = parameter_count(morphism.model)
            flops_after = _estimate_forward_flops(morphism.model, shadow_observations)
            candidate_parameter_bytes = _parameter_bytes(morphism.model)
            vram_candidate = _current_vram(morphism.model)
            if params_after != estimated or params_after > self.safety.hard_parameter_cap:
                raise ValueError("candidate parameter count differs from preflight")
            build_ms = (perf_counter() - build_started) * 1000
            self.events.emit(
                StructuralEventType.CANDIDATE_BUILT,
                proposal.mutation_id,
                **common,
                params_after=params_after,
                flops_after=flops_after,
                vram_candidate_peak=vram_candidate,
                candidate_peak_parameter_bytes=(parameter_bytes_before + candidate_parameter_bytes),
                build_ms=build_ms,
            )
            self.events.emit(
                StructuralEventType.PARAMETERS_MAPPED,
                proposal.mutation_id,
                parameter_mapping_hash=morphism.mapping.mapping_hash,
            )
            migrated_started = perf_counter()
            optimizer = transfer_adamw(
                before_state.optimizer,
                before_state.model,
                morphism.model,
                morphism.mapping,
                proposal.optimizer_policy,
                before_state.global_step,
            )
            _synchronize_model(morphism.model)
            migration_ms = (perf_counter() - migrated_started) * 1000
            self.events.emit(
                StructuralEventType.OPTIMIZER_MIGRATED,
                proposal.mutation_id,
                optimizer_policy=proposal.optimizer_policy.value,
                migration_ms=migration_ms,
            )
            snapshot = self._evolve_architecture(proposal, morphism)
            self.events.emit(
                StructuralEventType.SHADOW_VALIDATION_STARTED,
                proposal.mutation_id,
                architecture_hash_candidate=snapshot.architecture_hash,
            )
            shadow_started = perf_counter()
            report = validate_shadow(
                before_state.model,
                morphism.model,
                shadow_observations,
                self.safety.thresholds_for(before_state.model),
                shadow_targets,
                optimizer,
                run_optimization_dry_step=shadow_targets is not None,
            )
            shadow_ms = (perf_counter() - shadow_started) * 1000
            if not report.passed:
                restore_rng(rng_before)
                self.events.emit(
                    StructuralEventType.SHADOW_VALIDATION_FAILED,
                    proposal.mutation_id,
                    shadow_ms=shadow_ms,
                    max_logit_delta=report.max_abs_logit_delta,
                    relative_logit_delta=report.relative_logit_delta,
                    prediction_agreement=report.prediction_agreement,
                    optimization_dry_step=report.optimization_dry_step,
                )
                self.events.emit(
                    StructuralEventType.STRUCTURE_ROLLED_BACK,
                    proposal.mutation_id,
                    **common,
                    architecture_hash_candidate=snapshot.architecture_hash,
                    architecture_hash_after=before_hash,
                    parameter_mapping_hash=morphism.mapping.mapping_hash,
                    optimizer_policy=proposal.optimizer_policy.value,
                    params_candidate=params_after,
                    params_after=params_before,
                    flops_candidate=flops_after,
                    flops_after=flops_before,
                    vram_peak=max(vram_before, vram_candidate),
                    build_ms=build_ms,
                    migration_ms=migration_ms,
                    shadow_ms=shadow_ms,
                    commit_ms=0.0,
                    max_logit_delta=report.max_abs_logit_delta,
                    relative_logit_delta=report.relative_logit_delta,
                    loss_before=report.loss_before,
                    loss_after=report.loss_after,
                    prediction_agreement=report.prediction_agreement,
                    status="ROLLED_BACK",
                    rollback_reason=report.failure_reason,
                )
                return MutationResult(
                    proposal.mutation_id,
                    TransactionState.ROLLED_BACK,
                    False,
                    RollbackReason(report.failure_reason or "UNKNOWN_ERROR"),
                    morphism.mapping,
                    report,
                    before_hash,
                    before_hash,
                    params_before,
                    params_before,
                )
            self.events.emit(
                StructuralEventType.SHADOW_VALIDATION_PASSED,
                proposal.mutation_id,
                shadow_ms=shadow_ms,
                max_logit_delta=report.max_abs_logit_delta,
                relative_logit_delta=report.relative_logit_delta,
                prediction_agreement=report.prediction_agreement,
                loss_before=report.loss_before,
                loss_after=report.loss_after,
                optimization_dry_step=report.optimization_dry_step,
                gradients_finite=report.gradients_finite,
                optimizer_state_valid=report.optimizer_state_valid,
                parameters_updated=report.parameters_updated,
            )
            commit_started = perf_counter()
            new_records = dict(before_state.widen_records)
            if morphism.widen_record is not None:
                new_records[proposal.target_module_id or ""] = morphism.widen_record
            elif (
                proposal.action is StructuralAction.PRUNE
                and proposal.prune_kind is PruneKind.EXACT_MERGE
            ):
                # The inverse morphism consumes this lineage. Retaining it would make a
                # second exact prune appear admissible after all duplicates are gone.
                new_records.pop(proposal.target_module_id or "", None)
            scheduler_state, amp_scaler_state = before_state.clone_auxiliary_state()
            self.state = OrganismState(
                model=morphism.model,
                optimizer=optimizer,
                architecture=snapshot,
                global_step=before_state.global_step,
                trainer_counters=dict(before_state.trainer_counters),
                scheduler_state=scheduler_state,
                amp_scaler_state=amp_scaler_state,
                widen_records=new_records,
            )
            if self.history is not None:
                self.history.append(snapshot)
            _synchronize_model(morphism.model)
            commit_ms = (perf_counter() - commit_started) * 1000
            self.events.emit(
                StructuralEventType.STRUCTURE_COMMITTED,
                proposal.mutation_id,
                **common,
                architecture_hash_candidate=snapshot.architecture_hash,
                architecture_hash_after=snapshot.architecture_hash,
                parameter_mapping_hash=morphism.mapping.mapping_hash,
                optimizer_policy=proposal.optimizer_policy.value,
                params_after=params_after,
                flops_after=flops_after,
                vram_peak=max(vram_before, vram_candidate),
                candidate_peak_parameter_bytes=(parameter_bytes_before + candidate_parameter_bytes),
                build_ms=build_ms,
                migration_ms=migration_ms,
                shadow_ms=shadow_ms,
                commit_ms=commit_ms,
                max_logit_delta=report.max_abs_logit_delta,
                relative_logit_delta=report.relative_logit_delta,
                loss_before=report.loss_before,
                loss_after=report.loss_after,
                prediction_agreement=report.prediction_agreement,
                optimization_dry_step=report.optimization_dry_step,
                gradients_finite=report.gradients_finite,
                optimizer_state_valid=report.optimizer_state_valid,
                parameters_updated=report.parameters_updated,
                status="COMMITTED",
                rollback_reason=None,
            )
            return MutationResult(
                proposal.mutation_id,
                TransactionState.COMMITTED,
                True,
                None,
                morphism.mapping,
                report,
                before_hash,
                snapshot.architecture_hash,
                params_before,
                params_after,
            )
        except (KeyError, TypeError, ValueError, RuntimeError):
            restore_rng(rng_before)
            self.state = before_state
            self.events.emit(
                StructuralEventType.STRUCTURE_ROLLED_BACK,
                proposal.mutation_id,
                **common,
                architecture_hash_after=before_hash,
                params_after=params_before,
                flops_after=flops_before,
                status="ROLLED_BACK",
                rollback_reason=RollbackReason.UNKNOWN_ERROR.value,
            )
            return MutationResult(
                proposal.mutation_id,
                TransactionState.ROLLED_BACK,
                False,
                RollbackReason.UNKNOWN_ERROR,
                None,
                None,
                before_hash,
                before_hash,
                params_before,
                params_before,
            )

    def _reject(
        self,
        proposal: MutationProposal,
        architecture_hash: str,
        params: int,
        reason: RollbackReason,
    ) -> MutationResult:
        self.events.emit(
            StructuralEventType.STRUCTURE_REJECTED,
            proposal.mutation_id,
            status="REJECTED",
            rollback_reason=reason.value,
        )
        return MutationResult(
            proposal.mutation_id,
            TransactionState.REJECTED,
            False,
            reason,
            None,
            None,
            architecture_hash,
            architecture_hash,
            params,
            params,
        )

    def _estimate_candidate_parameters(self, proposal: MutationProposal) -> int:
        current = parameter_count(self.state.model)
        model = self.state.model
        if proposal.action is StructuralAction.WIDEN:
            if proposal.new_size is None:
                raise ValueError("WIDEN requires new_size")
            if isinstance(model, DynamicMLP):
                delta = proposal.new_size - model.hidden_width
                if delta <= 0:
                    raise ValueError("WIDEN new_size must be larger")
                return current + delta * (model.input_features + 1 + model.consumer_width)
            if isinstance(model, SmallCNN):
                delta = proposal.new_size - model.conv1.out_channels
                if delta <= 0:
                    raise ValueError("WIDEN new_size must be larger")
                kernel1 = model.conv1.kernel_size[0] * model.conv1.kernel_size[1]
                kernel2 = model.conv2.kernel_size[0] * model.conv2.kernel_size[1]
                return current + delta * (
                    model.conv1.in_channels * kernel1 + 1 + model.conv2.out_channels * kernel2
                )
        if proposal.action is StructuralAction.ADD_BLOCK:
            if not isinstance(model, DynamicMLP):
                raise ValueError("ADD_BLOCK currently supports DynamicMLP")
            width = model.hidden_width
            return current + 2 * (width * width + width)
        if proposal.action is StructuralAction.PRUNE:
            if isinstance(model, DynamicMLP):
                block_index = _residual_block_index(proposal.target_module_id)
                if block_index is not None:
                    if proposal.prune_kind is not PruneKind.PHYSICAL:
                        raise ValueError("residual blocks use PHYSICAL compaction")
                    block = model.blocks[block_index]
                    return current - sum(parameter.numel() for parameter in block.parameters())
                if proposal.prune_kind is PruneKind.LOGICAL:
                    return current
                remove = len(proposal.indices)
                if proposal.prune_kind is PruneKind.EXACT_MERGE:
                    record = self.state.widen_records.get(proposal.target_module_id or "")
                    if record is None:
                        raise ValueError("exact prune requires a WidenRecord")
                    remove = model.hidden_width - record.original_width
                return current - remove * (model.input_features + 1 + model.consumer_width)
            if isinstance(model, SmallCNN) and proposal.prune_kind is PruneKind.EXACT_MERGE:
                record = self.state.widen_records.get(proposal.target_module_id or "")
                if record is None:
                    raise ValueError("exact CNN prune requires a WidenRecord")
                remove = model.conv1.out_channels - record.original_width
                kernel1 = model.conv1.kernel_size[0] * model.conv1.kernel_size[1]
                kernel2 = model.conv2.kernel_size[0] * model.conv2.kernel_size[1]
                return current - remove * (
                    model.conv1.in_channels * kernel1 + 1 + model.conv2.out_channels * kernel2
                )
            raise ValueError("requested PRUNE variant is not supported by this model")
        raise ValueError(f"unsupported action {proposal.action}")

    def _build_candidate(self, proposal: MutationProposal) -> MorphismResult:
        model = self.state.model
        if proposal.action is StructuralAction.WIDEN and proposal.new_size is not None:
            if isinstance(model, DynamicMLP):
                return widen_linear(
                    model,
                    proposal.new_size,
                    proposal.mutation_id,
                    proposal.selection,
                    proposal.indices,
                    proposal.seed,
                    proposal.widen_initialization is WidenInitialization.RANDOM_NEW_UNITS,
                )
            if isinstance(model, SmallCNN):
                return widen_conv(
                    model,
                    proposal.new_size,
                    proposal.mutation_id,
                    proposal.selection,
                    proposal.indices,
                    proposal.seed,
                )
        if proposal.action is StructuralAction.ADD_BLOCK and isinstance(model, DynamicMLP):
            return add_zero_residual_block(model, proposal.mutation_id)
        if proposal.action is StructuralAction.PRUNE and isinstance(model, DynamicMLP):
            block_index = _residual_block_index(proposal.target_module_id)
            if block_index is not None:
                return remove_dormant_residual_block(model, block_index, proposal.mutation_id)
            if proposal.prune_kind is PruneKind.LOGICAL:
                return logical_prune(model, proposal.indices, proposal.mutation_id)
            if proposal.prune_kind is PruneKind.EXACT_MERGE:
                record = self.state.widen_records[proposal.target_module_id or ""]
                return prune_linear_widen_duplicates(model, record, proposal.mutation_id)
            return compact_linear(model, proposal.indices, proposal.mutation_id)
        if (
            proposal.action is StructuralAction.PRUNE
            and isinstance(model, SmallCNN)
            and proposal.prune_kind is PruneKind.EXACT_MERGE
        ):
            record = self.state.widen_records[proposal.target_module_id or ""]
            return prune_conv_widen_duplicates(model, record, proposal.mutation_id)
        raise ValueError("proposal/model combination is not implemented")

    def _evolve_architecture(
        self, proposal: MutationProposal, morphism: MorphismResult
    ) -> ArchitectureSnapshot:
        parent_indices: tuple[int, ...] = ()
        kept_indices: tuple[int, ...] | None = None
        if morphism.widen_record is not None:
            parent_indices = morphism.widen_record.duplicate_parent_indices
        if (
            proposal.action is StructuralAction.PRUNE
            and proposal.prune_kind is not PruneKind.LOGICAL
            and _residual_block_index(proposal.target_module_id) is None
        ):
            width = self.state.model.hidden_width if isinstance(self.state.model, DynamicMLP) else 0
            removed = set(proposal.indices)
            if proposal.prune_kind is PruneKind.EXACT_MERGE:
                record = self.state.widen_records[proposal.target_module_id or ""]
                kept_indices = tuple(range(record.original_width))
            else:
                kept_indices = tuple(index for index in range(width) if index not in removed)
        return evolve_snapshot(
            self.state.architecture,
            morphism.model,
            proposal.mutation_id,
            proposal.target_module_id,
            parent_indices,
            kept_indices,
        )


def _parameter_bytes(model: nn.Module) -> int:
    return sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())


def _residual_block_index(target_module_id: str | None) -> int | None:
    if target_module_id is None or not target_module_id.startswith("blocks."):
        return None
    raw_index = target_module_id.removeprefix("blocks.").split(".", maxsplit=1)[0]
    if not raw_index.isdigit():
        raise ValueError("residual block target must be blocks.<index>")
    return int(raw_index)


def _current_vram(model: nn.Module) -> int:
    parameter = next(model.parameters(), None)
    if parameter is None or parameter.device.type != "cuda":
        return 0
    return int(torch.cuda.memory_allocated(parameter.device))


def _synchronize_model(model: nn.Module) -> None:
    parameter = next(model.parameters(), None)
    if parameter is not None and parameter.device.type == "cuda":
        torch.cuda.synchronize(parameter.device)


def _estimate_forward_flops(model: nn.Module, observations: Tensor) -> int:
    if isinstance(model, DynamicMLP):
        width = model.hidden_width
        flops = 2 * model.input_features * width
        flops += len(model.blocks) * 4 * width * width
        if model.second_hidden is not None:
            second_width = model.second_hidden.out_features
            flops += 2 * width * second_width + 2 * second_width * model.classes
        else:
            flops += 2 * width * model.classes
        return flops
    if isinstance(model, SmallCNN):
        height, width = int(observations.shape[-2]), int(observations.shape[-1])
        conv1_height = _conv_output_size(
            height,
            model.conv1.kernel_size[0],
            model.conv1.stride[0],
            int(model.conv1.padding[0]),
        )
        conv1_width = _conv_output_size(
            width,
            model.conv1.kernel_size[1],
            model.conv1.stride[1],
            int(model.conv1.padding[1]),
        )
        conv2_height = _conv_output_size(
            conv1_height,
            model.conv2.kernel_size[0],
            model.conv2.stride[0],
            int(model.conv2.padding[0]),
        )
        conv2_width = _conv_output_size(
            conv1_width,
            model.conv2.kernel_size[1],
            model.conv2.stride[1],
            int(model.conv2.padding[1]),
        )
        conv1 = (
            2
            * conv1_height
            * conv1_width
            * model.conv1.out_channels
            * model.conv1.in_channels
            * model.conv1.kernel_size[0]
            * model.conv1.kernel_size[1]
        )
        conv2 = (
            2
            * conv2_height
            * conv2_width
            * model.conv2.out_channels
            * model.conv2.in_channels
            * model.conv2.kernel_size[0]
            * model.conv2.kernel_size[1]
        )
        classifier = 2 * model.classifier.in_features * model.classifier.out_features
        return conv1 + conv2 + classifier
    raise TypeError(f"FLOP estimation is not implemented for {type(model).__name__}")


def _conv_output_size(size: int, kernel: int, stride: int, padding: int) -> int:
    return ((size + 2 * padding - kernel) // stride) + 1
