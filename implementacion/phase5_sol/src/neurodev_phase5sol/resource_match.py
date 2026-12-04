"""Deterministic, performance-blind resource matching for Phase 5-SOL.

The profiler counts multiply-accumulates (MACs) for ``Linear``, ``Conv1d`` and
``Conv2d`` leaves.  Elementwise activations, normalization, masking and tensor
movement are reported as excluded.  A training step is defined as one forward
MAC plus two backward MACs for operations executed with a gradient path.  This
makes gradient-free sham work visible in forward compute without pretending it
also performs a backward pass.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from neurodev_phase5sol.baselines import ArenaInputSpec, StaticArenaBaseline

EXPECTED_CANDIDATE_GRID: Final[dict[str, tuple[int, ...]]] = {
    "token_dimension": (32, 48, 64),
    "phenotype_width": (128, 192, 256, 384),
    "attention_heads": (2, 4, 8),
    "residual_rank": (4, 8, 16),
    "static_depth": (2, 3, 4),
    "static_width": (128, 192, 256, 384, 512),
}
EXPECTED_R2_CANDIDATE_GRID: Final[dict[str, tuple[int, ...]]] = {
    **EXPECTED_CANDIDATE_GRID,
    "static_width": (120, 128, 192, 256, 384, 512),
}
EXPECTED_HARD_PARAMETER_CAP: Final = 2_500_000
EXPECTED_PARAMETER_TOLERANCE: Final = 0.01
EXPECTED_COMPUTE_TOLERANCE: Final = 0.05
V1_SCHEMA: Final = "phase5-sol-discovery-v1"
V12_R2_SCHEMA: Final = "phase5-sol-resource-grid-v12-r2"
V1_CONFIG_SHA256: Final = (
    "9d56075a98f449cfa99a0bde0f2e772a09d8e77e3fe17af2595e07fc30519b2f"
)
V12_ARCHITECTURE_SHA256: Final = (
    "c9b659bfee2ac4ff9b9a3332d20fd539caa4e368d74ce775b849167823d4e0c6"
)
V12_MODEL_SOURCE_SHA256: Final = (
    "bbcc7cb6ce20d2c060031da6f64090fcbde6184d53e036d3a328d74035c3c2c6"
)
V12_PILOT_SOURCE_SHA256: Final = (
    "5a2233e3409f654860b97c1f64c1b2c1520f118d7f9fffdead4448661f2c68a9"
)


@dataclass(frozen=True, slots=True)
class AnalyticMacSupplement:
    """MACs for functional operations which cannot be observed by leaf hooks."""

    forward_macs: int = 0
    differentiable_forward_macs: int = 0

    def __post_init__(self) -> None:
        if self.forward_macs < 0 or not 0 <= self.differentiable_forward_macs <= self.forward_macs:
            raise ValueError("analytic MAC supplements must be non-negative and consistent")

    def __add__(self, other: AnalyticMacSupplement) -> AnalyticMacSupplement:
        if not isinstance(other, AnalyticMacSupplement):
            return NotImplemented
        return AnalyticMacSupplement(
            forward_macs=self.forward_macs + other.forward_macs,
            differentiable_forward_macs=(
                self.differentiable_forward_macs
                + other.differentiable_forward_macs
            ),
        )


def recycler_attention_supplement(
    *,
    batch_size: int,
    token_count: int,
    dimension: int,
    forward_iterations: int,
    differentiable_iterations: int | None = None,
) -> AnalyticMacSupplement:
    """Exact functional matmul MACs for the current compatibility recycler.

    Each iteration executes QK attention, compatibility QK, and probability-V:
    three ``[tokens, dimension]`` products per example.  A T1+sham control uses
    ``forward_iterations=2`` and ``differentiable_iterations=1``.
    """

    values = (batch_size, token_count, dimension, forward_iterations)
    if any(value < 1 for value in values):
        raise ValueError("attention supplement dimensions and iterations must be positive")
    gradient_iterations = (
        forward_iterations
        if differentiable_iterations is None
        else differentiable_iterations
    )
    if not 0 <= gradient_iterations <= forward_iterations:
        raise ValueError("differentiable iterations must be within forward iterations")
    per_iteration = 3 * batch_size * token_count * token_count * dimension
    return AnalyticMacSupplement(
        forward_macs=per_iteration * forward_iterations,
        differentiable_forward_macs=per_iteration * gradient_iterations,
    )


def functional_linear_supplement(
    *,
    batch_size: int,
    input_features: int,
    output_features: int,
    differentiable: bool,
) -> AnalyticMacSupplement:
    """Count an explicit ``functional.linear`` which module hooks cannot see."""

    values = (batch_size, input_features, output_features)
    if any(value < 1 for value in values):
        raise ValueError("functional linear dimensions must be positive")
    forward = batch_size * input_features * output_features
    return AnalyticMacSupplement(
        forward_macs=forward,
        differentiable_forward_macs=forward if differentiable else 0,
    )


def v12_arena_functional_supplement(batch_size: int = 64) -> AnalyticMacSupplement:
    """Locked V12 Arena supplement: attention plus residual-memory correction.

    The second term is the bias-free ``functional.linear`` from the 48-wide
    residual hidden state to two logits.  Keeping it here prevents a resource
    profile from silently omitting 6,144 forward and differentiable MACs at B=64.
    """

    attention = recycler_attention_supplement(
        batch_size=batch_size,
        token_count=16,
        dimension=48,
        forward_iterations=2,
    )
    memory_correction = functional_linear_supplement(
        batch_size=batch_size,
        input_features=48,
        output_features=2,
        differentiable=True,
    )
    return attention + memory_correction


@dataclass(frozen=True, slots=True)
class ResourceProfile:
    allocated_parameters: int
    trainable_parameters: int
    batch_size: int
    forward_macs_per_step: int
    differentiable_forward_macs_per_step: int
    training_macs_per_step: int
    mac_breakdown: dict[str, int]
    method: str = "ANALYTIC_LEAF_HOOKS_V1"

    def __post_init__(self) -> None:
        if self.allocated_parameters < 0 or self.trainable_parameters < 0:
            raise ValueError("parameter counts cannot be negative")
        if self.trainable_parameters > self.allocated_parameters:
            raise ValueError("trainable parameters cannot exceed allocated parameters")
        if self.batch_size < 1:
            raise ValueError("batch size must be positive")
        if not 0 <= self.differentiable_forward_macs_per_step <= self.forward_macs_per_step:
            raise ValueError("differentiable MAC count is inconsistent")
        expected_training = (
            self.forward_macs_per_step + 2 * self.differentiable_forward_macs_per_step
        )
        if self.training_macs_per_step != expected_training:
            raise ValueError("training MAC count must follow the preregistered convention")
        if any(value < 0 for value in self.mac_breakdown.values()):
            raise ValueError("MAC breakdown values cannot be negative")

    def to_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "allocated_parameters": self.allocated_parameters,
            "trainable_parameters": self.trainable_parameters,
            "batch_size": self.batch_size,
            "forward_macs_per_step": self.forward_macs_per_step,
            "differentiable_forward_macs_per_step": (
                self.differentiable_forward_macs_per_step
            ),
            "training_macs_per_step": self.training_macs_per_step,
            "mac_convention": "one multiply-accumulate is one MAC",
            "training_step_convention": "forward + 2 * differentiable_forward",
            "excluded_from_macs": [
                "activations",
                "normalization",
                "masking",
                "concatenation",
                "tensor movement",
            ],
            "mac_breakdown": dict(sorted(self.mac_breakdown.items())),
        }


def profile_module(
    module: nn.Module,
    example_args: tuple[object, ...],
    *,
    batch_size: int,
    supplement: AnalyticMacSupplement | None = None,
) -> ResourceProfile:
    """Profile one deterministic CPU/GPU forward without scores or optimization.

    Direct matrix multiplications implemented with ``@`` must be supplied through
    ``supplement``.  The explicit supplement prevents silently under-counting an
    attention implementation which does not use a module leaf for its products.
    """

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    extra = supplement if supplement is not None else AnalyticMacSupplement()
    parameter_by_id = {id(parameter): parameter for parameter in module.parameters()}
    allocated = sum(parameter.numel() for parameter in parameter_by_id.values())
    trainable = sum(
        parameter.numel() for parameter in parameter_by_id.values() if parameter.requires_grad
    )
    forward = extra.forward_macs
    differentiable = extra.differentiable_forward_macs
    breakdown: dict[str, int] = {}
    handles: list[RemovableHandle] = []

    def add_hook(name: str) -> object:
        def hook(leaf: nn.Module, inputs: tuple[object, ...], output: object) -> None:
            nonlocal forward, differentiable
            macs = _leaf_macs(leaf, inputs, output)
            forward += macs
            key = f"{name}:{type(leaf).__name__}"
            breakdown[key] = breakdown.get(key, 0) + macs
            direct_trainable = any(
                parameter.requires_grad for parameter in leaf.parameters(recurse=False)
            )
            if torch.is_grad_enabled() and direct_trainable:
                differentiable += macs

        return hook

    for name, child in module.named_modules():
        if isinstance(child, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            hook = add_hook(name or "<root>")
            handles.append(child.register_forward_hook(hook))  # type: ignore[arg-type]

    training_states = {child: child.training for child in module.modules()}
    try:
        module.eval()
        with torch.enable_grad():
            result = module(*example_args)
        del result
    finally:
        for handle in handles:
            handle.remove()
        for child, state in training_states.items():
            child.training = state

    if extra.forward_macs:
        breakdown["<analytic-supplement>"] = extra.forward_macs
    return ResourceProfile(
        allocated_parameters=allocated,
        trainable_parameters=trainable,
        batch_size=batch_size,
        forward_macs_per_step=forward,
        differentiable_forward_macs_per_step=differentiable,
        training_macs_per_step=forward + 2 * differentiable,
        mac_breakdown=breakdown,
    )


def _leaf_macs(leaf: nn.Module, inputs: tuple[object, ...], output: object) -> int:
    if not inputs or not isinstance(inputs[0], Tensor) or not isinstance(output, Tensor):
        raise TypeError("profiled arithmetic leaves require Tensor input and output")
    if isinstance(leaf, nn.Linear):
        invocations = inputs[0].numel() // leaf.in_features
        return int(invocations * leaf.in_features * leaf.out_features)
    if isinstance(leaf, (nn.Conv1d, nn.Conv2d)):
        kernel = math.prod(leaf.kernel_size)
        per_output = (leaf.in_channels // leaf.groups) * kernel
        return int(output.numel() * per_output)
    raise TypeError(f"unsupported profiler leaf: {type(leaf).__name__}")


@dataclass(frozen=True, slots=True)
class DiscoveryResourceGrid:
    candidate_grid: dict[str, tuple[int, ...]]
    parameter_tolerance_fraction: float
    compute_tolerance_fraction: float
    hard_parameter_cap: int
    config_sha256: str
    source_path: str
    schema: str = V1_SCHEMA
    revision: str = "DISCOVERY_V1_ORIGINAL"
    previous_results_observed: bool = False
    posthoc_amendment: bool = False
    descriptive_only: bool = False
    target_profile: ResourceProfile | None = None
    target_profile_sha256: str | None = None

    @property
    def static_depths(self) -> tuple[int, ...]:
        return self.candidate_grid["static_depth"]

    @property
    def static_widths(self) -> tuple[int, ...]:
        return self.candidate_grid["static_width"]

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": self.schema,
            "revision": self.revision,
            "source_path": self.source_path,
            "config_sha256": self.config_sha256,
            "previous_results_observed": self.previous_results_observed,
            "posthoc_amendment": self.posthoc_amendment,
            "descriptive_only": self.descriptive_only,
            "evidence_status": self.evidence_status,
            "hard_parameter_cap": self.hard_parameter_cap,
            "parameter_tolerance_fraction": self.parameter_tolerance_fraction,
            "compute_tolerance_fraction": self.compute_tolerance_fraction,
            "candidate_grid": {
                name: list(values) for name, values in sorted(self.candidate_grid.items())
            },
        }
        if self.target_profile is not None:
            payload["target_profile"] = self.target_profile.to_dict()
            payload["target_profile_sha256"] = self.target_profile_sha256
        return payload

    @property
    def evidence_status(self) -> str:
        if self.posthoc_amendment or self.descriptive_only:
            return "RETROSPECTIVE_DESCRIPTIVE_RESOURCE_CONTROL"
        return "ORIGINAL_DISCOVERY_RESOURCE_CONTROL"


def load_discovery_resource_grid(path: str | Path) -> DiscoveryResourceGrid:
    """Load and lock the exact preregistered grid from ``configs/discovery.json``."""

    source = Path(path).resolve()
    raw = source.read_bytes()
    parsed: object = json.loads(raw)
    root = _require_mapping(parsed, "discovery config")
    if root.get("schema") != V1_SCHEMA:
        raise ValueError("unexpected discovery config schema")
    resource = _require_mapping(root.get("resource_matching"), "resource_matching")
    if resource.get("may_use_performance") is not False:
        raise ValueError("resource matching must explicitly forbid performance selection")
    candidate = _require_mapping(resource.get("candidate_grid"), "candidate_grid")
    if set(candidate) != set(EXPECTED_CANDIDATE_GRID):
        raise ValueError("candidate grid keys differ from the fixed discovery grid")
    parsed_grid = {
        name: _require_positive_int_tuple(candidate[name], name)
        for name in EXPECTED_CANDIDATE_GRID
    }
    if parsed_grid != EXPECTED_CANDIDATE_GRID:
        raise ValueError("candidate values differ from the fixed discovery grid")
    macro = _require_mapping(root.get("macroarchitecture"), "macroarchitecture")
    cap = _require_int(macro.get("hard_parameter_cap"), "hard_parameter_cap")
    parameter_tolerance = _require_float(
        resource.get("parameter_tolerance_fraction"), "parameter_tolerance_fraction"
    )
    compute_tolerance = _require_float(
        resource.get("compute_tolerance_fraction"), "compute_tolerance_fraction"
    )
    if cap != EXPECTED_HARD_PARAMETER_CAP:
        raise ValueError("hard parameter cap differs from the fixed discovery contract")
    if parameter_tolerance != EXPECTED_PARAMETER_TOLERANCE:
        raise ValueError("parameter tolerance differs from the fixed discovery contract")
    if compute_tolerance != EXPECTED_COMPUTE_TOLERANCE:
        raise ValueError("compute tolerance differs from the fixed discovery contract")
    return DiscoveryResourceGrid(
        candidate_grid=parsed_grid,
        parameter_tolerance_fraction=parameter_tolerance,
        compute_tolerance_fraction=compute_tolerance,
        hard_parameter_cap=cap,
        config_sha256=hashlib.sha256(raw).hexdigest(),
        source_path=str(source),
    )


def load_resource_grid(path: str | Path) -> DiscoveryResourceGrid:
    """Dispatch only between the immutable v1 and explicit post-hoc V12 R2 schemas."""

    source = Path(path).resolve()
    parsed: object = json.loads(source.read_bytes())
    root = _require_mapping(parsed, "resource grid")
    schema = root.get("schema")
    if schema == V1_SCHEMA:
        return load_discovery_resource_grid(source)
    if schema == V12_R2_SCHEMA:
        return load_v12_r2_resource_grid(source)
    raise ValueError("unsupported resource grid schema")


def load_v12_r2_resource_grid(path: str | Path) -> DiscoveryResourceGrid:
    """Load the one-value, resource-only amendment after V12 results existed."""

    source = Path(path).resolve()
    raw = source.read_bytes()
    parsed: object = json.loads(raw)
    root = _require_mapping(parsed, "V12 R2 resource grid")
    if root.get("schema") != V12_R2_SCHEMA:
        raise ValueError("unexpected V12 R2 resource grid schema")
    if root.get("revision") != "V12_R2_RETROSPECTIVE_RESOURCE_MATCH":
        raise ValueError("unexpected V12 R2 revision")
    flags = _require_mapping(root.get("evidence_flags"), "evidence_flags")
    expected_flags = {
        "previous_results_observed": True,
        "posthoc_amendment": True,
        "descriptive_only": True,
        "confirmatory_claims_allowed": False,
        "performance_used_for_selection": False,
    }
    if dict(flags) != expected_flags:
        raise ValueError("V12 R2 evidence flags must disclose its post-hoc status")
    amendment = _require_mapping(root.get("amendment"), "amendment")
    if amendment.get("changed_field") != "resource_matching.candidate_grid.static_width":
        raise ValueError("V12 R2 may change only the static width grid")
    if _require_positive_int_tuple(amendment.get("added_values"), "added_values") != (120,):
        raise ValueError("V12 R2 must add only static width 120")
    if amendment.get("selection_basis") != "RESOURCE_COUNTS_ONLY_NO_PERFORMANCE":
        raise ValueError("V12 R2 amendment must remain performance-blind")

    parent = _require_mapping(root.get("parent_contract"), "parent_contract")
    if parent.get("schema") != V1_SCHEMA:
        raise ValueError("V12 R2 parent schema must be discovery v1")
    if _require_sha256(parent.get("config_sha256"), "parent config sha256") != (
        V1_CONFIG_SHA256
    ):
        raise ValueError("V12 R2 parent config hash differs from the frozen v1")

    resource = _require_mapping(root.get("resource_matching"), "resource_matching")
    if resource.get("may_use_performance") is not False:
        raise ValueError("resource matching must explicitly forbid performance selection")
    candidate = _require_mapping(resource.get("candidate_grid"), "candidate_grid")
    if set(candidate) != set(EXPECTED_R2_CANDIDATE_GRID):
        raise ValueError("V12 R2 candidate grid keys differ from its locked contract")
    parsed_grid = {
        name: _require_positive_int_tuple(candidate[name], name)
        for name in EXPECTED_R2_CANDIDATE_GRID
    }
    if parsed_grid != EXPECTED_R2_CANDIDATE_GRID:
        raise ValueError("candidate values differ from the locked V12 R2 grid")
    cap = _require_int(resource.get("hard_parameter_cap"), "hard_parameter_cap")
    parameter_tolerance = _require_float(
        resource.get("parameter_tolerance_fraction"), "parameter_tolerance_fraction"
    )
    compute_tolerance = _require_float(
        resource.get("compute_tolerance_fraction"), "compute_tolerance_fraction"
    )
    if cap != EXPECTED_HARD_PARAMETER_CAP:
        raise ValueError("V12 R2 hard parameter cap differs from its parent")
    if parameter_tolerance != EXPECTED_PARAMETER_TOLERANCE:
        raise ValueError("V12 R2 parameter tolerance differs from its parent")
    if compute_tolerance != EXPECTED_COMPUTE_TOLERANCE:
        raise ValueError("V12 R2 compute tolerance differs from its parent")
    _validate_expected_selection(root)
    _validate_runner_contract(root)

    target = _require_mapping(root.get("target_v12"), "target_v12")
    target_profile_payload = _require_mapping(target.get("profile"), "target profile")
    target_profile = _resource_profile_from_mapping(target_profile_payload)
    target_hash = _require_sha256(
        target.get("profile_sha256"), "target profile sha256"
    )
    observed_hash = hashlib.sha256(
        _canonical_json(target_profile_payload).encode()
    ).hexdigest()
    if observed_hash != target_hash:
        raise ValueError("V12 target profile hash does not match its payload")
    _validate_v12_target(target, target_profile)
    return DiscoveryResourceGrid(
        candidate_grid=parsed_grid,
        parameter_tolerance_fraction=parameter_tolerance,
        compute_tolerance_fraction=compute_tolerance,
        hard_parameter_cap=cap,
        config_sha256=hashlib.sha256(raw).hexdigest(),
        source_path=str(source),
        schema=V12_R2_SCHEMA,
        revision="V12_R2_RETROSPECTIVE_RESOURCE_MATCH",
        previous_results_observed=True,
        posthoc_amendment=True,
        descriptive_only=True,
        target_profile=target_profile,
        target_profile_sha256=target_hash,
    )


@dataclass(frozen=True, order=True, slots=True)
class StaticBaselineConfig:
    depth: int
    width: int

    def to_dict(self) -> dict[str, int]:
        return {"depth": self.depth, "width": self.width}


@dataclass(frozen=True, slots=True)
class SelectedStaticControl:
    control: str
    config: StaticBaselineConfig
    mismatch_fraction: float
    symbolic_profile: ResourceProfile
    profiler_profile: ResourceProfile

    def __post_init__(self) -> None:
        if self.control not in ("STATIC_PARAM_MATCHED", "STATIC_COMPUTE_MATCHED"):
            raise ValueError("unknown static control")
        if self.mismatch_fraction < 0.0 or not math.isfinite(self.mismatch_fraction):
            raise ValueError("mismatch must be finite and non-negative")

    def build(self, spec: ArenaInputSpec) -> StaticArenaBaseline:
        return StaticArenaBaseline(spec, width=self.config.width, depth=self.config.depth)

    def to_dict(self) -> dict[str, object]:
        return {
            "control": self.control,
            "config": self.config.to_dict(),
            "mismatch_fraction": self.mismatch_fraction,
            "symbolic_profile": self.symbolic_profile.to_dict(),
            "profiler_profile": self.profiler_profile.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class ResourceMatchReport:
    target_profile: ResourceProfile
    parameter_matched: SelectedStaticControl
    compute_matched: SelectedStaticControl
    arena_input: ArenaInputSpec
    grid: DiscoveryResourceGrid
    feasible: bool
    status: str
    maximum_required_mismatch_fraction: float
    candidates_considered: int
    candidates_discarded_above_cap: int

    def assert_feasible(self) -> None:
        if not self.feasible:
            raise RuntimeError(
                "fixed discovery grid cannot satisfy all preregistered resource tolerances"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": (
                "phase5-sol-resource-match-v12-r2"
                if self.grid.schema == V12_R2_SCHEMA
                else "phase5-sol-resource-match-v1"
            ),
            "status": self.status,
            "feasible": self.feasible,
            "evidence_status": self.grid.evidence_status,
            "posthoc_amendment": self.grid.posthoc_amendment,
            "descriptive_only": self.grid.descriptive_only,
            "selection_uses_performance": False,
            "selection_rule": [
                "discard candidates above hard parameter cap",
                "minimize maximum resource mismatch across required controls",
                "break ties by lower allocated parameters",
                "break remaining ties lexicographically",
            ],
            "maximum_required_mismatch_fraction": (
                self.maximum_required_mismatch_fraction
            ),
            "candidates_considered": self.candidates_considered,
            "candidates_discarded_above_cap": self.candidates_discarded_above_cap,
            "arena_input": self.arena_input.to_dict(),
            "grid": self.grid.to_dict(),
            "target_profile": self.target_profile.to_dict(),
            "parameter_matched": self.parameter_matched.to_dict(),
            "compute_matched": self.compute_matched.to_dict(),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class _Candidate:
    config: StaticBaselineConfig
    profile: ResourceProfile


def match_static_controls(
    target_profile: ResourceProfile,
    spec: ArenaInputSpec,
    *,
    config_path: str | Path,
    batch_size: int,
) -> ResourceMatchReport:
    """Select both controls jointly from the fixed grid, never from task score."""

    grid = load_resource_grid(config_path)
    if target_profile.batch_size != batch_size:
        raise ValueError("target and candidates must use the same batch size")
    if target_profile.allocated_parameters > grid.hard_parameter_cap:
        raise ValueError("target model exceeds the preregistered hard parameter cap")
    if target_profile.allocated_parameters < 1 or target_profile.training_macs_per_step < 1:
        raise ValueError("target resources must be positive")

    all_candidates: list[_Candidate] = []
    discarded = 0
    for depth in grid.static_depths:
        for width in grid.static_widths:
            model = StaticArenaBaseline(spec, width=width, depth=depth)
            profile = _symbolic_static_profile(model, batch_size)
            if profile.allocated_parameters > grid.hard_parameter_cap:
                discarded += 1
                continue
            all_candidates.append(_Candidate(StaticBaselineConfig(depth, width), profile))
    if not all_candidates:
        raise RuntimeError("fixed discovery grid has no candidate below the hard cap")

    def parameter_mismatch(candidate: _Candidate) -> float:
        return _relative_mismatch(
            candidate.profile.allocated_parameters,
            target_profile.allocated_parameters,
        )

    def compute_mismatch(candidate: _Candidate) -> float:
        return _relative_mismatch(
            candidate.profile.training_macs_per_step,
            target_profile.training_macs_per_step,
        )

    pairs = (
        (parameter, compute)
        for parameter in all_candidates
        for compute in all_candidates
    )
    parameter_choice, compute_choice = min(
        pairs,
        key=lambda pair: (
            max(parameter_mismatch(pair[0]), compute_mismatch(pair[1])),
            pair[0].profile.allocated_parameters + pair[1].profile.allocated_parameters,
            pair[0].config,
            pair[1].config,
        ),
    )
    parameter_fraction = parameter_mismatch(parameter_choice)
    compute_fraction = compute_mismatch(compute_choice)
    parameter_control = _materialize_control(
        "STATIC_PARAM_MATCHED", parameter_choice, parameter_fraction, spec, batch_size
    )
    compute_control = _materialize_control(
        "STATIC_COMPUTE_MATCHED", compute_choice, compute_fraction, spec, batch_size
    )
    feasible = (
        parameter_fraction <= grid.parameter_tolerance_fraction
        and compute_fraction <= grid.compute_tolerance_fraction
    )
    report = ResourceMatchReport(
        target_profile=target_profile,
        parameter_matched=parameter_control,
        compute_matched=compute_control,
        arena_input=spec,
        grid=grid,
        feasible=feasible,
        status="MATCHED" if feasible else "NO_FEASIBLE_MATCH_IN_FIXED_GRID",
        maximum_required_mismatch_fraction=max(parameter_fraction, compute_fraction),
        candidates_considered=len(all_candidates),
        candidates_discarded_above_cap=discarded,
    )
    return report


def _materialize_control(
    name: str,
    candidate: _Candidate,
    mismatch: float,
    spec: ArenaInputSpec,
    batch_size: int,
) -> SelectedStaticControl:
    model = StaticArenaBaseline(
        spec, width=candidate.config.width, depth=candidate.config.depth
    )
    profiled = profile_module(model, (spec.dummy_batch(batch_size),), batch_size=batch_size)
    if (
        profiled.allocated_parameters != candidate.profile.allocated_parameters
        or profiled.forward_macs_per_step != candidate.profile.forward_macs_per_step
        or profiled.training_macs_per_step != candidate.profile.training_macs_per_step
    ):
        raise RuntimeError("symbolic and profiler counts disagree for selected control")
    return SelectedStaticControl(name, candidate.config, mismatch, candidate.profile, profiled)


def _symbolic_static_profile(
    model: StaticArenaBaseline, batch_size: int
) -> ResourceProfile:
    forward = model.analytic_forward_macs(batch_size)
    return ResourceProfile(
        allocated_parameters=model.analytic_parameter_count,
        trainable_parameters=model.analytic_parameter_count,
        batch_size=batch_size,
        forward_macs_per_step=forward,
        differentiable_forward_macs_per_step=forward,
        training_macs_per_step=3 * forward,
        mac_breakdown={"STATIC_ARENA_MLP:Linear": forward},
        method="SYMBOLIC_STATIC_MLP_V1",
    )


def _relative_mismatch(actual: int, target: int) -> float:
    return abs(actual - target) / target


def _require_mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be a string-keyed object")
    return cast(Mapping[str, object], value)


def _require_positive_int_tuple(value: object, name: str) -> tuple[int, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be an integer list")
    result = tuple(_require_int(item, name) for item in value)
    if not result or any(item < 1 for item in result) or len(result) != len(set(result)):
        raise ValueError(f"{name} must contain unique positive integers")
    return result


def _require_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _require_float(value: object, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return result


def _require_sha256(value: object, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{name} must be a 64-character digest")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{name} must be hexadecimal") from error
    return value


def _resource_profile_from_mapping(payload: Mapping[str, object]) -> ResourceProfile:
    expected_keys = {
        "allocated_parameters",
        "trainable_parameters",
        "batch_size",
        "forward_macs_per_step",
        "differentiable_forward_macs_per_step",
        "training_macs_per_step",
        "mac_breakdown",
        "method",
    }
    if set(payload) != expected_keys:
        raise ValueError("target profile fields differ from the locked R2 schema")
    method = payload["method"]
    if not isinstance(method, str) or not method:
        raise TypeError("target profile method must be a non-empty string")
    breakdown_payload = _require_mapping(payload["mac_breakdown"], "mac_breakdown")
    breakdown = {
        name: _require_int(value, f"mac_breakdown.{name}")
        for name, value in breakdown_payload.items()
    }
    return ResourceProfile(
        allocated_parameters=_require_int(
            payload["allocated_parameters"], "allocated_parameters"
        ),
        trainable_parameters=_require_int(
            payload["trainable_parameters"], "trainable_parameters"
        ),
        batch_size=_require_int(payload["batch_size"], "batch_size"),
        forward_macs_per_step=_require_int(
            payload["forward_macs_per_step"], "forward_macs_per_step"
        ),
        differentiable_forward_macs_per_step=_require_int(
            payload["differentiable_forward_macs_per_step"],
            "differentiable_forward_macs_per_step",
        ),
        training_macs_per_step=_require_int(
            payload["training_macs_per_step"], "training_macs_per_step"
        ),
        mac_breakdown=breakdown,
        method=method,
    )


def _validate_v12_target(
    target: Mapping[str, object], profile: ResourceProfile
) -> None:
    expected_metadata: dict[str, object] = {
        "revision": "CAUSALLY_ISOLATED_CONSERVATIVE_CORRECTION_V12",
        "condition": "SOL_FULL_T2",
        "batch_size": 64,
        "arena_input_features": 248,
        "primitive_tokens": 16,
        "dimension": 48,
        "recycler_iterations": 2,
        "memory_writes": False,
        "memory_occupancy": 0,
        "profiler_seed": 50991,
    }
    for name, expected in expected_metadata.items():
        if target.get(name) != expected:
            raise ValueError(f"V12 target metadata mismatch: {name}")
    expected_hashes = {
        "architecture_sha256": V12_ARCHITECTURE_SHA256,
        "model_source_sha256": V12_MODEL_SOURCE_SHA256,
        "pilot_source_sha256": V12_PILOT_SOURCE_SHA256,
    }
    for name, expected in expected_hashes.items():
        if _require_sha256(target.get(name), name) != expected:
            raise ValueError(f"V12 target source hash mismatch: {name}")
    functional = _require_mapping(
        target.get("explicit_functional_macs"), "explicit_functional_macs"
    )
    if dict(functional) != {
        "attention_forward_and_differentiable": 4_718_592,
        "memory_correction_forward_and_differentiable": 6_144,
    }:
        raise ValueError("V12 functional MAC supplements are incomplete")
    expected_profile = ResourceProfile(
        allocated_parameters=73_789,
        trainable_parameters=73_789,
        batch_size=64,
        forward_macs_per_step=59_822_208,
        differentiable_forward_macs_per_step=59_822_208,
        training_macs_per_step=179_466_624,
        mac_breakdown={
            "functional_attention": 4_718_592,
            "functional_memory_correction": 6_144,
            "hooked_linear_conv": 55_097_472,
        },
        method="ANALYTIC_LEAF_HOOKS_PLUS_EXPLICIT_FUNCTIONAL_V1",
    )
    if profile != expected_profile:
        raise ValueError("V12 target profile differs from the locked resource audit")


def _validate_expected_selection(root: Mapping[str, object]) -> None:
    selection = _require_mapping(root.get("expected_selection"), "expected_selection")
    expected: dict[str, object] = {
        "parameter_matched": {
            "depth": 4,
            "width": 120,
            "allocated_parameters": 73_682,
            "absolute_parameter_difference": 107,
            "mismatch_numerator": 107,
            "mismatch_denominator": 73_789,
        },
        "compute_matched": {
            "depth": 4,
            "width": 512,
            "training_macs_per_step": 175_570_944,
            "absolute_training_mac_difference": 3_895_680,
            "mismatch_numerator": 3_895_680,
            "mismatch_denominator": 179_466_624,
        },
    }
    if dict(selection) != expected:
        raise ValueError("V12 R2 expected selection differs from the locked audit")


def _validate_runner_contract(root: Mapping[str, object]) -> None:
    runner = _require_mapping(root.get("runner_contract"), "runner_contract")
    expected: dict[str, object] = {
        "status": "NOT_EXECUTED",
        "conditions": [
            "SOL_FULL_T2",
            "STATIC_PARAM_MATCHED_D4_W120",
            "STATIC_COMPUTE_MATCHED_D4_W512",
        ],
        "paired_seeds": [50_901, 50_902, 50_903, 50_904, 50_905, 50_906],
        "steps": 240,
        "batch_size": 64,
        "same_dataset_manifests": True,
        "same_ordered_batch_indices": True,
        "descriptive_only": True,
    }
    if dict(runner) != expected:
        raise ValueError("V12 R2 runner contract differs from the paired frozen plan")


def _canonical_json(payload: Mapping[str, object]) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


__all__ = [
    "EXPECTED_CANDIDATE_GRID",
    "EXPECTED_R2_CANDIDATE_GRID",
    "AnalyticMacSupplement",
    "DiscoveryResourceGrid",
    "ResourceMatchReport",
    "ResourceProfile",
    "SelectedStaticControl",
    "StaticBaselineConfig",
    "functional_linear_supplement",
    "load_discovery_resource_grid",
    "load_resource_grid",
    "load_v12_r2_resource_grid",
    "match_static_controls",
    "profile_module",
    "recycler_attention_supplement",
    "v12_arena_functional_supplement",
]
