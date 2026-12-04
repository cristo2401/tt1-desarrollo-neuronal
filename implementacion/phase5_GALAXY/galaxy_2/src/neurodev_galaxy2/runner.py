"""Bounded GALAXY.2 search lineage runner; no neural proposer and no sealed data."""

from __future__ import annotations

import hashlib
import platform
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import torch

from .arena import ArenaSplit, Mechanism, MechanisticDataset
from .atlas import ReplayAtlasStore
from .contracts import (
    CausalMetrics,
    JsonValue,
    RejectionReason,
    Rung,
    SearchMethod,
    SearchStratum,
    canonical_json,
    canonical_sha256,
)
from .controls import match_static_controls
from .durability import atomic_text, derived_seed, load_json, save_json, worker_lock
from .generation import ProgramGenome
from .promotion import PromotionCandidate, select_long, select_medium
from .provenance import package_source_sha256
from .r2_api import (
    EqualitySaturationAudit,
    ProgramBudget,
    VerifiedProgram,
    evaluate_equality_saturation,
    verify_program,
)
from .search import DescriptorGrid, FunctionalDescriptor, SearchPolicy
from .twins import (
    TwinBranch,
    TwinConfig,
    TwinEvaluation,
    TwinNumericalFailure,
    evaluate_static_control,
    evaluate_twins,
)

NUMERICAL_FAILURE_POLICY = "R1.3-P1_ATTRIBUTED_REJECTION_NO_REPLACEMENT"


def _candidate_failure(error, *, program_sha256, stage):
    # A broken control, corrupt cache, OOM or programming error is not evidence
    # against the candidate. Those errors still stop the campaign for inspection.
    if not isinstance(error, TwinNumericalFailure) or error.branch != TwinBranch.CANDIDATE:
        raise error
    return {
        "program_sha256": program_sha256,
        "stage": stage,
        "branch": error.branch.value,
        "reason": error.reason,
        "evaluation_seed": error.evaluation_seed,
        "disposition": "REJECT_NO_REPLACEMENT_NO_SUCCESS_ONLY_REPLICA_AVERAGE",
    }


@dataclass(frozen=True, slots=True)
class LineageConfig:
    seed: int
    method: SearchMethod
    mechanism: Mechanism
    stratum: SearchStratum
    maximum_proposals: int = 4_096
    short_unique: int = 512
    short_updates: int = 32
    medium_global_top: int = 32
    medium_niche_top: int = 32
    medium_audit: int = 32
    medium_updates: int = 128
    medium_seeds: int = 3
    long_top: int = 8
    long_audit: int = 8
    long_updates: int = 512
    long_seeds: int = 8
    dataset_examples: int = 256
    batch_size: int = 32
    static_control_scope: str = "ALL_FROZEN_CANDIDATES"
    seed_namespace: str = "GALAXY2_R1_3_DIAGNOSTIC"

    def __post_init__(self) -> None:
        values = self.to_dict().values()
        integer_values = [value for value in values if isinstance(value, int)]
        if min(integer_values) < 0 or self.short_unique < 1 or self.maximum_proposals < 1:
            raise ValueError("lineage integer configuration is invalid")
        if self.maximum_proposals < self.short_unique:
            raise ValueError("proposal budget cannot be smaller than the short target")
        if self.mechanism.layout.value not in {"SET", "SEQUENCE", "GRID"}:
            raise ValueError("unsupported mechanism layout")
        if self.static_control_scope not in {
            "ALL_FROZEN_CANDIDATES",
            "FROZEN_CHAMPION_ONLY",
        }:
            raise ValueError("unsupported static-control evaluation scope")

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "seed": self.seed,
            "method": self.method.value,
            "mechanism": self.mechanism.value,
            "stratum": self.stratum.value,
            "maximum_proposals": self.maximum_proposals,
            "short_unique": self.short_unique,
            "short_updates": self.short_updates,
            "medium_global_top": self.medium_global_top,
            "medium_niche_top": self.medium_niche_top,
            "medium_audit": self.medium_audit,
            "medium_updates": self.medium_updates,
            "medium_seeds": self.medium_seeds,
            "long_top": self.long_top,
            "long_audit": self.long_audit,
            "long_updates": self.long_updates,
            "long_seeds": self.long_seeds,
            "dataset_examples": self.dataset_examples,
            "batch_size": self.batch_size,
            "static_control_scope": self.static_control_scope,
            "seed_namespace": self.seed_namespace,
        }

    @classmethod
    def smoke(
        cls,
        *,
        seed: int = 62_020_001,
        method: SearchMethod = SearchMethod.UNIFORM_RANDOM_P0,
        mechanism: Mechanism = Mechanism.SET_COPY,
        stratum: SearchStratum = SearchStratum.STATELESS,
    ) -> LineageConfig:
        return cls(
            seed,
            method,
            mechanism,
            stratum,
            maximum_proposals=24,
            short_unique=4,
            short_updates=2,
            medium_global_top=1,
            medium_niche_top=1,
            medium_audit=1,
            medium_updates=2,
            medium_seeds=1,
            long_top=1,
            long_audit=1,
            long_updates=2,
            long_seeds=1,
            dataset_examples=32,
            batch_size=8,
        )

    @property
    def canonical_scale(self) -> bool:
        return (
            self.maximum_proposals == 4_096
            and self.short_unique == 512
            and self.short_updates == 32
            and self.medium_updates == 128
            and self.long_updates == 512
        )

    @classmethod
    def from_funnel(
        cls,
        *,
        seed: int,
        method: SearchMethod,
        mechanism: Mechanism,
        stratum: SearchStratum,
        funnel: dict[str, int],
        static_control_scope: str = "ALL_FROZEN_CANDIDATES",
    ) -> LineageConfig:
        return cls(
            seed,
            method,
            mechanism,
            stratum,
            **funnel,
            static_control_scope=static_control_scope,
        )


@dataclass(slots=True)
class _CandidateState:
    genome: ProgramGenome
    verified: VerifiedProgram
    descriptor: FunctionalDescriptor
    short_metrics: CausalMetrics
    medium_metrics: CausalMetrics | None = None
    long_metrics: CausalMetrics | None = None
    frozen_metrics: CausalMetrics | None = None
    static_controls: dict[str, JsonValue] | None = None


def run_search_lineage(
    config: LineageConfig,
    output_root: Path,
    *,
    dependency_lock_sha256: str,
    device: torch.device,
    grid: DescriptorGrid | None = None,
    campaign_config_sha256: str | None = None,
) -> dict[str, JsonValue]:
    with worker_lock(output_root / ".worker.lock"):
        identity = {
            "config": config.to_dict(),
            "source": package_source_sha256(),
            "dependency": dependency_lock_sha256,
            "campaign": campaign_config_sha256,
            "device": str(device),
            "runtime": _runtime_environment(device),
        }
        manifest = output_root / "resume_identity.json"
        if manifest.exists():
            if load_json(manifest) != identity:
                raise ValueError("refusing to resume a different protocol, source or runtime")
        else:
            if (output_root / "atlas").exists():
                raise ValueError("pre-R1.3 evidence cannot be resumed with revised source")
            save_json(manifest, identity, exclusive=True)
        return _run_search_lineage(
            config,
            output_root,
            dependency_lock_sha256=dependency_lock_sha256,
            device=device,
            grid=grid,
            campaign_config_sha256=campaign_config_sha256,
        )


def _run_search_lineage(
    config, output_root, *, dependency_lock_sha256, device, grid, campaign_config_sha256
):
    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / "run.json"
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite search lineage: {output_path}")
    if config.canonical_scale and campaign_config_sha256 is None:
        raise ValueError("canonical Gate-S lineages require a preregistered campaign hash")
    atlas = ReplayAtlasStore(output_root / "atlas")
    cache_root = output_root / "cache"
    atlas.initialize()
    policy = SearchPolicy(
        config.method,
        seed=config.seed,
        layout=config.mechanism.layout,
        stratum=config.stratum,
        grid=grid,
    )
    budget = _r2_budget()
    candidates: dict[str, _CandidateState] = {}
    semantic_seen: dict[str, str] = {}
    attempts = 0
    runtime_failures = 0
    numerical_failures = []
    while attempts < config.maximum_proposals and len(candidates) < config.short_unique:
        proposal = policy.propose()
        attempts += 1
        proposal_payload: dict[str, JsonValue] = {
            "schema": "phase5-galaxy2-proposal-event-v1",
            "proposal_index": proposal.proposal_index,
            "method": config.method.value,
            "stratum": config.stratum.value,
            "genome": proposal.genome.to_dict(),
            "parent_sha256": proposal.parent_sha256,
            "trace": None if proposal.trace is None else proposal.trace.to_dict(),
            "policy_probability": proposal.policy_probability,
            "policy_probability_is_exact_for_serialized_genotype": config.method
            in {SearchMethod.ENUMERATIVE_P0, SearchMethod.UNIFORM_RANDOM_P0},
            "probability_semantics": "JOINT_RECORDED_PROPOSAL_PATH_NOT_CANONICAL_PROGRAM_MARGINAL",
            "exploration": proposal.exploration,
        }
        try:
            verified = verify_program(proposal.genome.to_program(), budget=budget)
        except (TypeError, ValueError) as error:
            proposal_payload["accepted"] = False
            proposal_payload["rejection_reason"] = _verification_reason(error).value
            proposal_payload["error_type"] = type(error).__name__
            atlas.append("PROPOSAL", proposal_payload)
            continue
        sha = verified.program_sha256
        proposal_payload["canonical_program_sha256"] = sha
        if sha in candidates:
            proposal_payload["accepted"] = False
            proposal_payload["rejection_reason"] = RejectionReason.DUPLICATE_CANONICAL.value
            atlas.append("PROPOSAL", proposal_payload)
            continue
        try:
            equality_audit = evaluate_equality_saturation(verified)
        except RuntimeError as error:
            proposal_payload["accepted"] = False
            proposal_payload["rejection_reason"] = RejectionReason.OVER_BUDGET.value
            proposal_payload["error_type"] = type(error).__name__
            atlas.append("PROPOSAL", proposal_payload)
            continue
        proposal_payload["semantic_program_sha256"] = equality_audit.semantic_sha256
        if equality_audit.semantic_sha256 in semantic_seen:
            proposal_payload["accepted"] = False
            proposal_payload["rejection_reason"] = RejectionReason.DUPLICATE_SEMANTIC.value
            proposal_payload["equivalent_canonical_program_sha256"] = semantic_seen[
                equality_audit.semantic_sha256
            ]
            atlas.append("PROPOSAL", proposal_payload)
            continue
        try:
            evaluation = _evaluate(
                verified,
                config,
                Rung.SHORT,
                seed=_stage_seed(config, "short"),
                device=device,
                repetitions=1,
                cache_root=cache_root,
            )
        except FloatingPointError as error:
            failure = _candidate_failure(
                error, program_sha256=verified.program_sha256, stage="SHORT"
            )
            numerical_failures.append(failure)
            runtime_failures += 1
            proposal_payload["accepted"] = False
            proposal_payload["rejection_reason"] = RejectionReason.RUNTIME_PROGRAM_FAILURE.value
            proposal_payload["error_type"] = type(error).__name__
            proposal_payload["numerical_failure"] = failure
            atlas.append("PROPOSAL", proposal_payload)
            continue
        proposal_payload["accepted"] = True
        proposal_payload["rejection_reason"] = None
        atlas.append("PROPOSAL", proposal_payload)
        program_payload: dict[str, JsonValue] = {
            "schema": "phase5-galaxy2-atlas-program-v1",
            "physics_id": "galaxy1-r2-v0.2.0",
            "canonical_program_sha256": sha,
            "semantic_program_sha256": equality_audit.semantic_sha256,
            "equality_saturation_audit": _compact_equality_audit(equality_audit),
            "static_resource_controls": match_static_controls(verified).to_dict(),
            "verified": verified.to_dict(),
        }
        atlas.put_program(sha, program_payload)
        atlas.append("TWIN_EVALUATION", evaluation.to_dict())
        policy.observe(sha, proposal.genome, evaluation.metrics, evaluation.descriptor)
        candidates[sha] = _CandidateState(
            proposal.genome,
            verified,
            evaluation.descriptor,
            evaluation.metrics,
        )
        semantic_seen[equality_audit.semantic_sha256] = sha
    if not candidates:
        raise RuntimeError("search lineage produced no safe unique candidate")
    medium_records = select_medium(
        _promotion_candidates(candidates, Rung.SHORT, policy.grid),
        global_top=min(config.medium_global_top, len(candidates)),
        niche_top=min(config.medium_niche_top, len(candidates)),
        audit_count=min(config.medium_audit, len(candidates)),
        seed=config.seed + 701,
    )
    for record in medium_records:
        atlas.append("PROMOTION", record.to_dict())
        state = candidates[record.canonical_sha256]
        try:
            evaluation = _evaluate(
                state.verified, config, Rung.MEDIUM,
                seed=_stage_seed(config, "medium"), device=device,
                repetitions=config.medium_seeds, cache_root=cache_root,
            )
        except FloatingPointError as error:
            failure = _candidate_failure(
                error, program_sha256=record.canonical_sha256, stage="MEDIUM"
            )
            numerical_failures.append(failure)
            runtime_failures += 1
            atlas.append("NUMERICAL_REJECTION", failure)
            continue
        state.medium_metrics = evaluation.metrics
        atlas.append("TWIN_EVALUATION", evaluation.to_dict())
    medium_candidates = {
        sha: state for sha, state in candidates.items() if state.medium_metrics is not None
    }
    long_records = select_long(
        _promotion_candidates(medium_candidates, Rung.MEDIUM, policy.grid),
        top_count=min(config.long_top, len(medium_candidates)),
        audit_count=min(config.long_audit, len(medium_candidates)),
        seed=config.seed + 907,
    )
    for record in long_records:
        atlas.append("PROMOTION", record.to_dict())
        state = candidates[record.canonical_sha256]
        try:
            evaluation = _evaluate(
                state.verified, config, Rung.LONG,
                seed=_stage_seed(config, "long"), device=device,
                repetitions=config.long_seeds, cache_root=cache_root,
            )
        except FloatingPointError as error:
            failure = _candidate_failure(
                error, program_sha256=record.canonical_sha256, stage="LONG"
            )
            numerical_failures.append(failure)
            runtime_failures += 1
            atlas.append("NUMERICAL_REJECTION", failure)
            continue
        state.long_metrics = evaluation.metrics
        atlas.append("TWIN_EVALUATION", evaluation.to_dict())
    # Freeze the champion before observing ANY locked panel, including its
    # adaptation/report curves. The old "frozen quality" selection is retired.
    stable_long_records = [
        record for record in long_records
        if candidates[record.canonical_sha256].long_metrics is not None
    ]
    if not stable_long_records:
        raise RuntimeError("no stable long candidates; scientific review required, no replacement")
    champion_record = max(
        stable_long_records,
        key=lambda item: (
            candidates[item.canonical_sha256].long_metrics.quality,
            item.canonical_sha256,
        ),
    )
    static_control_champion_sha256 = champion_record.canonical_sha256
    atlas.append(
        "CHAMPION_FREEZE",
        {"program_sha256": static_control_champion_sha256, "selection_basis": "LONG_SEARCH_INNER"},
    )
    # The search and every promotion decision are now complete.  Only at this
    # point may the locked/frozen panels be opened; their outcomes are never
    # passed back into SearchPolicy or a promotion function.
    for record in stable_long_records:
        state = candidates[record.canonical_sha256]
        try:
            evaluation = _evaluate(
                state.verified, config, Rung.LONG,
                seed=_stage_seed(config, "locked"), device=device,
                repetitions=config.long_seeds, locked=True, cache_root=cache_root,
            )
        except FloatingPointError as error:
            failure = _candidate_failure(
                error, program_sha256=record.canonical_sha256, stage="LOCKED"
            )
            numerical_failures.append(failure)
            runtime_failures += 1
            atlas.append("NUMERICAL_REJECTION", failure)
            # Never replace the frozen champion based on a held-out outcome.
            continue
        state.frozen_metrics = evaluation.metrics
        atlas.append("LOCKED_TWIN_EVALUATION", evaluation.to_dict())

    for record in stable_long_records:
        state = candidates[record.canonical_sha256]
        resource_match = match_static_controls(state.verified)
        evaluate_controls = (
            config.static_control_scope == "ALL_FROZEN_CANDIDATES"
            or record.canonical_sha256 == static_control_champion_sha256
        )
        controls: dict[str, JsonValue] = {
            "resource_match": resource_match.to_dict(),
            "evaluation_scope": config.static_control_scope,
            "selected_for_static_control_evaluation": evaluate_controls,
        }
        for label, profile in (
            ("parameter_matched", resource_match.parameter_control),
            ("compute_matched", resource_match.compute_control),
        ):
            if profile is None or not evaluate_controls:
                controls[label] = None
                continue
            control = _evaluate_static_control_macro(
                state.verified.program_sha256,
                profile.width,
                config,
                seed=_stage_seed(config, "locked"),
                device=device,
                repetitions=config.long_seeds,
                cache_root=cache_root,
            )
            controls[label] = control
            atlas.append(
                "STATIC_CONTROL_EVALUATION",
                {
                    "control_kind": label,
                    "target_program_sha256": state.verified.program_sha256,
                    "evaluation": control,
                },
            )
        state.static_controls = controls
    snapshot = atlas.snapshot(dependency_lock_sha256=dependency_lock_sha256)
    complete = (
        len(candidates) == config.short_unique
        and len(medium_records)
        == min(
            len(candidates),
            config.medium_global_top + config.medium_niche_top + config.medium_audit,
        )
        and len(long_records) == min(len(medium_candidates), config.long_top + config.long_audit)
        and all(
            candidates[item.canonical_sha256].frozen_metrics is not None
            or any(f["stage"] == "LOCKED" and f["program_sha256"] == item.canonical_sha256
                   for f in numerical_failures)
            for item in stable_long_records
        )
        and all(
            candidates[item.canonical_sha256].static_controls is not None
            for item in stable_long_records
        )
    )
    status = (
        "DISCOVERY_NOT_CONFIRMATORY"
        if config.canonical_scale and complete
        else "INCOMPLETE_CANONICAL_LINEAGE"
        if config.canonical_scale
        else "TECHNICAL_SMOKE_ONLY"
    )
    payload: dict[str, JsonValue] = {
        "schema": "phase5-galaxy2-search-lineage-v1",
        "phase": "5-GALAXY.2",
        "revision": "GALAXY.2-R1.3",
        "legacy_results_comparable": False,
        "retention_damage_and_memory_recovery_measured": False,
        "descriptor_contract": "PRIOR_RANDOM_INIT_SPAN_PLUS_STRUCTURAL_NONLINEARITY_PROXY",
        "descriptor_grid": {
            "source": "FIXED_UNIFORM_NOT_FITNESS_FITTED",
            "x_edges": list(policy.grid.x_edges),
            "y_edges": list(policy.grid.y_edges),
        },
        "status": status,
        "config": config.to_dict(),
        "config_sha256": canonical_sha256(config.to_dict()),
        "dependency_lock_sha256": dependency_lock_sha256,
        "campaign_config_sha256": campaign_config_sha256,
        "galaxy2_source_tree_sha256": package_source_sha256(),
        "runtime_environment": _runtime_environment(device),
        "arena_manifests": _arena_manifests(config),
        "common_random_panels": True,
        "locked_outcomes_visible_to_search": False,
        "static_control_champion_sha256": static_control_champion_sha256,
        "champion_selection_basis": "LONG_SEARCH_INNER",
        "static_control_evaluation_scope": config.static_control_scope,
        "lineage_complete": complete,
        "attempted_proposals": attempts,
        "safe_unique_short": len(candidates),
        "runtime_failures": runtime_failures,
        "numerical_failure_policy": NUMERICAL_FAILURE_POLICY,
        "numerical_failures": numerical_failures,
        "medium_successful": len(medium_candidates),
        "long_successful": len(stable_long_records),
        "frozen_champion_usable": candidates[static_control_champion_sha256].frozen_metrics is not None,
        "medium_evaluated": len(medium_records),
        "long_evaluated": len(long_records),
        "medium_promotions": [record.to_dict() for record in medium_records],
        "long_promotions": [record.to_dict() for record in long_records],
        "atlas_snapshot": snapshot,
        "candidates": [
            {
                "canonical_program_sha256": sha,
                "descriptor": {
                    "interaction_span": state.descriptor.interaction_span,
                    "behavior_axis": state.descriptor.behavior_axis,
                    "cell": list(policy.grid.cell(state.descriptor)),
                },
                "short": state.short_metrics.to_dict(),
                "medium": None if state.medium_metrics is None else state.medium_metrics.to_dict(),
                "long": None if state.long_metrics is None else state.long_metrics.to_dict(),
                "frozen": None if state.frozen_metrics is None else state.frozen_metrics.to_dict(),
                "static_controls": state.static_controls,
            }
            for sha, state in sorted(candidates.items())
        ],
        "neural_generator_used": False,
        "learned_compatibility_model_used": False,
        "sealed_human_programs_accessed": False,
        "confirmatory_claims_allowed": False,
        "superiority_claims_allowed": False,
    }
    payload["run_sha256"] = canonical_sha256(payload)
    _write_exclusive(output_path, canonical_json(payload) + "\n")
    return payload


def _evaluate(
    verified: VerifiedProgram,
    config: LineageConfig,
    rung: Rung,
    *,
    seed: int,
    device: torch.device,
    repetitions: int,
    locked: bool = False,
    cache_root: Path | None = None,
) -> TwinEvaluation:
    updates = {
        Rung.SHORT: config.short_updates,
        Rung.MEDIUM: config.medium_updates,
        Rung.LONG: config.long_updates,
    }[rung]
    interval = max(1, updates // 4)
    observed: list[TwinEvaluation] = []
    for repeat in range(repetitions):
        run_seed = derived_seed(config.seed_namespace, seed, "replica", repeat)
        datasets = _datasets(config, run_seed, locked=locked)
        twin_config = TwinConfig(
            updates=updates, batch_size=config.batch_size, evaluation_interval=interval
        )
        identity = {
            "program": verified.program_sha256,
            "seed": run_seed,
            "config": asdict(twin_config),
            "panels": [d.sha256 for d in datasets],
        }
        path = (
            None
            if cache_root is None
            else cache_root / "replicas" / (canonical_sha256(identity) + ".json")
        )
        legacy_failure = False
        if path is not None and path.exists():
            cached = load_json(path)
            if cached["identity"] != identity:
                raise ValueError("replica cache mismatch")
            if cached.get("failure"):
                if cached.get("failure_branch") is not None:
                    error = TwinNumericalFailure(cached["failure_branch"], cached["failure"])
                    error.evaluation_seed = run_seed
                    raise error
                # Old caches did not distinguish candidate from NOOP failures.
                # Reproduce from the last checkpoint once; never guess the arm.
                legacy_failure = True
            else:
                observed.append(TwinEvaluation.from_dict(cached["evaluation"]))
                continue
        try:
            evaluation = evaluate_twins(
                verified,
                datasets[0],
                datasets[1],
                None if len(datasets) == 2 else datasets[2],
                None if len(datasets) == 2 else datasets[3],
                seed=run_seed,
                device=device,
                config=twin_config,
                cache_root=None if cache_root is None else cache_root / "branches",
            )
        except TwinNumericalFailure as error:
            error.evaluation_seed = run_seed
            if path is not None:
                save_json(path, {
                    "identity": identity, "failure": str(error),
                    "failure_branch": error.branch.value,
                    "numerical_failure_policy": NUMERICAL_FAILURE_POLICY,
                }, exclusive=not legacy_failure)
            raise
        if legacy_failure:
            raise RuntimeError("legacy numerical failure did not reproduce; scientific review required")
        if path is not None:
            save_json(
                path, {"identity": identity, "evaluation": evaluation.to_dict()}, exclusive=True
            )
        observed.append(evaluation)
    if len(observed) == 1:
        return observed[0]
    first = observed[0]
    metrics = _mean_metrics([item.metrics for item in observed])
    descriptor = FunctionalDescriptor(
        sum(item.descriptor.interaction_span for item in observed) / len(observed),
        sum(item.descriptor.behavior_axis for item in observed) / len(observed),
    )
    replicate_hashes = tuple(str(item.to_dict()["evaluation_sha256"]) for item in observed)
    manifests = tuple(manifest for item in observed for manifest in item.dataset_manifests)
    return replace(
        first,
        metrics=metrics,
        descriptor=descriptor,
        dataset_manifests=manifests,
        replicate_evaluation_sha256s=replicate_hashes,
    )


@lru_cache(maxsize=64)
def _datasets(
    config: LineageConfig,
    seed: int,
    *,
    locked: bool = False,
) -> tuple[MechanisticDataset, ...]:
    discovery = (
        MechanisticDataset(
            config.mechanism,
            ArenaSplit.SEARCH_TRAIN,
            seed=seed,
            examples=config.dataset_examples,
        ),
        MechanisticDataset(
            config.mechanism,
            ArenaSplit.LOCKED_SELECT if locked else ArenaSplit.SEARCH_INNER,
            seed=seed,
            examples=config.dataset_examples,
        ),
    )
    if not locked:
        return discovery
    return discovery + (
        MechanisticDataset(
            config.mechanism,
            ArenaSplit.FROZEN_OOD,
            seed=seed,
            examples=config.dataset_examples,
        ),
        MechanisticDataset(
            config.mechanism,
            ArenaSplit.ADAPT_TRAIN,
            seed=seed,
            examples=config.dataset_examples,
        ),
    )


def _evaluate_static_control_macro(
    target_program_sha256: str,
    width: int,
    config: LineageConfig,
    *,
    seed: int,
    device: torch.device,
    repetitions: int,
    cache_root: Path | None = None,
) -> dict[str, JsonValue]:
    observed = []
    interval = max(1, config.long_updates // 4)
    for repeat in range(repetitions):
        run_seed = derived_seed(config.seed_namespace, seed, "replica", repeat)
        datasets = _datasets(config, run_seed, locked=True)
        if len(datasets) != 4:
            raise AssertionError("locked static control requires four datasets")
        observed.append(
            evaluate_static_control(
                target_program_sha256,
                width,
                datasets[0],
                datasets[1],
                datasets[2],
                datasets[3],
                seed=run_seed,
                device=device,
                config=TwinConfig(
                    updates=config.long_updates,
                    batch_size=config.batch_size,
                    evaluation_interval=interval,
                ),
                cache_root=None if cache_root is None else cache_root / "branches",
            )
        )
    metrics = _mean_metrics([item.metrics for item in observed])
    payload: dict[str, JsonValue] = {
        "schema": "phase5-galaxy2-static-control-aggregate-v1",
        "target_program_sha256": target_program_sha256,
        "width": width,
        "metrics": metrics.to_dict(),
        "replicate_evaluation_sha256s": [
            str(item.to_dict()["evaluation_sha256"]) for item in observed
        ],
        "replicates": len(observed),
    }
    payload["aggregate_sha256"] = canonical_sha256(payload)
    return payload


def _arena_manifests(config: LineageConfig) -> list[JsonValue]:
    panels: list[JsonValue] = []
    for seed, repeats, locked in (
        (_stage_seed(config, "short"), 1, False),
        (_stage_seed(config, "medium"), config.medium_seeds, False),
        (_stage_seed(config, "long"), config.long_seeds, False),
        (_stage_seed(config, "locked"), config.long_seeds, True),
    ):
        for repeat in range(repeats):
            run_seed = derived_seed(config.seed_namespace, seed, "replica", repeat)
            panels.extend(item.manifest() for item in _datasets(config, run_seed, locked=locked))
            if locked:
                panels.append(
                    MechanisticDataset(
                        config.mechanism,
                        ArenaSplit.ADAPT_EVAL,
                        seed=run_seed,
                        examples=config.dataset_examples,
                    ).manifest()
                )
    return panels


def _stage_seed(config: LineageConfig, role: str) -> int:
    return derived_seed(config.seed_namespace, config.seed, config.mechanism.value, role)


def _promotion_candidates(
    candidates: dict[str, _CandidateState],
    rung: Rung,
    grid: DescriptorGrid,
) -> list[PromotionCandidate]:
    result: list[PromotionCandidate] = []
    for sha, state in candidates.items():
        metrics = state.short_metrics if rung is Rung.SHORT else state.medium_metrics
        if metrics is None:
            continue
        quality = metrics.quality if metrics.qualified else -1e9
        result.append(PromotionCandidate(sha, quality, grid.cell(state.descriptor)))
    return result


def _mean_metrics(metrics: list[CausalMetrics]) -> CausalMetrics:
    if not metrics:
        raise ValueError("cannot aggregate zero metrics")
    recovery_values = [
        item.recovery_auc_delta for item in metrics if item.recovery_auc_delta is not None
    ]
    count = len(metrics)
    frozen_values = [item.frozen_delta for item in metrics if item.frozen_delta is not None]
    retention_values = [
        item.retention_delta for item in metrics if item.retention_delta is not None
    ]
    damage_values = [item.maximum_damage for item in metrics if item.maximum_damage is not None]
    return CausalMetrics(
        endpoint_delta=sum(item.endpoint_delta for item in metrics) / count,
        acquisition_auc_delta=sum(item.acquisition_auc_delta for item in metrics) / count,
        frozen_delta=None if not frozen_values else sum(frozen_values) / len(frozen_values),
        retention_delta=None
        if not retention_values
        else sum(retention_values) / len(retention_values),
        maximum_damage=None if not damage_values else max(damage_values),
        recovery_auc_delta=None
        if not recovery_values
        else sum(recovery_values) / len(recovery_values),
        active_parameters=max(item.active_parameters for item in metrics),
        forward_macs_per_example=max(item.forward_macs_per_example for item in metrics),
        state_bytes_per_example=max(item.state_bytes_per_example for item in metrics),
        adaptation_auc_delta=None
        if any(item.adaptation_auc_delta is None for item in metrics)
        else sum(item.adaptation_auc_delta for item in metrics) / count,
    )


def _r2_budget() -> ProgramBudget:
    return ProgramBudget(
        maximum_nodes=48,
        maximum_depth=24,
        maximum_parameters=250_000,
        maximum_parameter_bytes=1_000_000,
        maximum_state_bytes_per_example=65_536,
        maximum_forward_macs_per_example=2_000_000,
        maximum_activation_bytes_per_example=4_194_304,
    )


def _verification_reason(error: Exception) -> RejectionReason:
    message = str(error).lower()
    if "budget" in message or "exceed" in message:
        return RejectionReason.OVER_BUDGET
    if "state" in message or "effect" in message or "causal" in message:
        return RejectionReason.ILLEGAL_EFFECT
    if "type" in message or "shape" in message or "axis" in message:
        return RejectionReason.TYPE_INVALID
    return RejectionReason.SCHEMA_INVALID


def _compact_equality_audit(audit: EqualitySaturationAudit) -> dict[str, JsonValue]:
    """Preserve all audit invariants without serializing an exponentially escaped proof string."""

    expression = audit.extracted_expression
    compact: dict[str, JsonValue] = {
        "schema": "phase5-galaxy2-compact-equality-audit-v1",
        "upstream_schema": audit.schema,
        "program_sha256": audit.program_sha256,
        "semantic_sha256": audit.semantic_sha256,
        "ruleset_sha256": audit.ruleset_sha256,
        "eclasses": audit.eclasses,
        "enodes": audit.enodes,
        "iterations": audit.iterations,
        "saturated": audit.saturated,
        "pure_nodes": audit.pure_nodes,
        "effect_barriers": audit.effect_barriers,
        "evidence": [item.to_dict() for item in audit.evidence],
        "extracted_expression_utf8_bytes": len(expression.encode("utf-8")),
        "extracted_expression_sha256": hashlib.sha256(expression.encode("utf-8")).hexdigest(),
        "full_expression_omitted_from_atlas": True,
    }
    compact["compact_audit_sha256"] = canonical_sha256(compact)
    return compact


def _write_exclusive(path: Path, text: str) -> None:
    atomic_text(path, text, exclusive=True)


def _runtime_environment(device: torch.device) -> dict[str, JsonValue]:
    cuda_device: dict[str, JsonValue] | None = None
    if device.type == "cuda":
        index = torch.cuda.current_device() if device.index is None else device.index
        properties = torch.cuda.get_device_properties(index)
        cuda_device = {
            "index": index,
            "name": properties.name,
            "total_memory_bytes": properties.total_memory,
            "compute_capability": [properties.major, properties.minor],
        }
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),  # type: ignore[no-untyped-call]
        "device": str(device),
        "cuda_device": cuda_device,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }
