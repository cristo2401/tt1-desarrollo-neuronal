"""Causal inheritance controls and paired fresh-body construction.

Controls operate only through the protocols in :mod:`inheritance`; no concrete SOL.1
organism is imported here. Randomized controls act independently inside each tensor, never
across layers or components.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import torch
from torch import Tensor

from neurodev_phase5sol1.inheritance import (
    ALL_HERITABLE_COMPONENTS,
    ComponentCarrier,
    ComponentSnapshot,
    DonorBundle,
    FreshBodyFactory,
    HeritableComponent,
    bind_snapshot_to_target,
    component_sha256,
    transactional_import,
)
from neurodev_phase5sol1.provenance import (
    diff_tensor_states,
    tensor_state_sha256,
)


class Intervention(StrEnum):
    FULL_INHERITED = "FULL_INHERITED"
    FULL_RESET = "FULL_RESET"
    SENSOR_ONLY = "SENSOR_ONLY"
    PRIMITIVES_ONLY = "PRIMITIVES_ONLY"
    BLUEPRINT_ONLY = "BLUEPRINT_ONLY"
    WEIGHTS_ONLY = "WEIGHTS_ONLY"
    MOMENT_MATCHED_PER_TENSOR = "MOMENT_MATCHED_PER_TENSOR"
    SHUFFLED_PER_TENSOR = "SHUFFLED_PER_TENSOR"
    CROSSED_DONOR = "CROSSED_DONOR"


class ComponentMode(StrEnum):
    RESET = "RESET"
    INHERIT = "INHERIT"
    MOMENT_MATCHED_PER_TENSOR = "MOMENT_MATCHED_PER_TENSOR"
    SHUFFLED_PER_TENSOR = "SHUFFLED_PER_TENSOR"
    CROSSED_DONOR = "CROSSED_DONOR"


@dataclass(frozen=True, slots=True)
class InterventionPlan:
    intervention: Intervention
    component_modes: dict[HeritableComponent, ComponentMode]

    def __post_init__(self) -> None:
        if set(self.component_modes) != set(ALL_HERITABLE_COMPONENTS):
            raise ValueError("intervention plans must classify every heritable component")

    @property
    def treated_components(self) -> tuple[HeritableComponent, ...]:
        return tuple(
            component
            for component in ALL_HERITABLE_COMPONENTS
            if self.component_modes[component] is not ComponentMode.RESET
        )


def _plan(
    intervention: Intervention,
    **overrides: ComponentMode,
) -> InterventionPlan:
    modes = {component: ComponentMode.RESET for component in ALL_HERITABLE_COMPONENTS}
    for raw_name, mode in overrides.items():
        modes[HeritableComponent(raw_name)] = mode
    return InterventionPlan(intervention, modes)


INTERVENTION_PLANS: Final[dict[Intervention, InterventionPlan]] = {
    Intervention.FULL_INHERITED: _plan(
        Intervention.FULL_INHERITED,
        SENSOR_PACKAGE=ComponentMode.INHERIT,
        STRUCTURAL_DNA=ComponentMode.INHERIT,
        SKILL_WEIGHTS=ComponentMode.INHERIT,
        REGULATORY_POLICY=ComponentMode.INHERIT,
        SLOW_PROTOTYPES=ComponentMode.INHERIT,
    ),
    Intervention.FULL_RESET: _plan(Intervention.FULL_RESET),
    Intervention.SENSOR_ONLY: _plan(
        Intervention.SENSOR_ONLY,
        SENSOR_PACKAGE=ComponentMode.INHERIT,
    ),
    Intervention.PRIMITIVES_ONLY: _plan(
        Intervention.PRIMITIVES_ONLY,
        STRUCTURAL_DNA=ComponentMode.INHERIT,
        SKILL_WEIGHTS=ComponentMode.INHERIT,
        SLOW_PROTOTYPES=ComponentMode.INHERIT,
    ),
    Intervention.BLUEPRINT_ONLY: _plan(
        Intervention.BLUEPRINT_ONLY,
        STRUCTURAL_DNA=ComponentMode.INHERIT,
    ),
    Intervention.WEIGHTS_ONLY: _plan(
        Intervention.WEIGHTS_ONLY,
        SKILL_WEIGHTS=ComponentMode.INHERIT,
        SLOW_PROTOTYPES=ComponentMode.INHERIT,
    ),
    Intervention.MOMENT_MATCHED_PER_TENSOR: _plan(
        Intervention.MOMENT_MATCHED_PER_TENSOR,
        SENSOR_PACKAGE=ComponentMode.MOMENT_MATCHED_PER_TENSOR,
        STRUCTURAL_DNA=ComponentMode.INHERIT,
        SKILL_WEIGHTS=ComponentMode.MOMENT_MATCHED_PER_TENSOR,
        REGULATORY_POLICY=ComponentMode.MOMENT_MATCHED_PER_TENSOR,
        SLOW_PROTOTYPES=ComponentMode.MOMENT_MATCHED_PER_TENSOR,
    ),
    Intervention.SHUFFLED_PER_TENSOR: _plan(
        Intervention.SHUFFLED_PER_TENSOR,
        SENSOR_PACKAGE=ComponentMode.SHUFFLED_PER_TENSOR,
        STRUCTURAL_DNA=ComponentMode.INHERIT,
        SKILL_WEIGHTS=ComponentMode.SHUFFLED_PER_TENSOR,
        REGULATORY_POLICY=ComponentMode.SHUFFLED_PER_TENSOR,
        SLOW_PROTOTYPES=ComponentMode.SHUFFLED_PER_TENSOR,
    ),
    Intervention.CROSSED_DONOR: _plan(
        Intervention.CROSSED_DONOR,
        SENSOR_PACKAGE=ComponentMode.CROSSED_DONOR,
        STRUCTURAL_DNA=ComponentMode.CROSSED_DONOR,
        SKILL_WEIGHTS=ComponentMode.CROSSED_DONOR,
        REGULATORY_POLICY=ComponentMode.CROSSED_DONOR,
        SLOW_PROTOTYPES=ComponentMode.CROSSED_DONOR,
    ),
}


class BaselineExecution(StrEnum):
    IN_PROCESS = "IN_PROCESS"
    EXTERNAL_PROCESS = "EXTERNAL_PROCESS"


@dataclass(frozen=True, slots=True)
class ComparatorDeclaration:
    name: str
    execution: BaselineExecution
    bridge_equivalent: bool
    resource_claim: str
    allowed_imports: tuple[str, ...] = ()


P589_ORIGINAL_BASELINE: Final = ComparatorDeclaration(
    name="P589_GATED_MODAL_STAGED_ORIGINAL",
    execution=BaselineExecution.EXTERNAL_PROCESS,
    bridge_equivalent=False,
    resource_claim="REPORT_SEPARATELY_IN_ORIGINAL_RUNNER",
    allowed_imports=(HeritableComponent.SENSOR_PACKAGE.value,),
)

RESOURCE_COMPARATORS: Final = (
    ComparatorDeclaration(
        name="NO_PRIMITIVES_RESOURCE_SHAM",
        execution=BaselineExecution.IN_PROCESS,
        bridge_equivalent=False,
        resource_claim="MATCH_FORWARD_BACKWARD_PARAMETER_STEPS_AND_PROBES",
    ),
    ComparatorDeclaration(
        name="STATIC_PARAM_MATCHED",
        execution=BaselineExecution.IN_PROCESS,
        bridge_equivalent=False,
        resource_claim="MATCH_RESIDENT_PARAMETERS_ONLY; REPORT_TRAIN_MAC_SEPARATELY",
    ),
    ComparatorDeclaration(
        name="STATIC_TRAIN_MAC_MATCHED",
        execution=BaselineExecution.IN_PROCESS,
        bridge_equivalent=False,
        resource_claim="MATCH_TOTAL_TRAIN_MAC_ONLY; REPORT_PARAMETERS_SEPARATELY",
    ),
)


@dataclass(frozen=True, slots=True)
class TensorTransformAudit:
    mode: ComponentMode
    seed: int
    transformed_keys: tuple[str, ...]
    degenerate_keys: tuple[str, ...]
    nonfloating_reset_keys: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode.value,
            "seed": self.seed,
            "transformed_keys": list(self.transformed_keys),
            "degenerate_keys": list(self.degenerate_keys),
            "nonfloating_reset_keys": list(self.nonfloating_reset_keys),
        }


@dataclass(frozen=True, slots=True)
class PairedFreshBodyAudit:
    intervention: str
    seed: int
    donor_id: int
    crossed_donor_id: int | None
    initial_body_sha256: str
    treatment_body_sha256: str
    reset_body_sha256: str
    authorized_difference_keys: tuple[str, ...]
    observed_difference_keys: tuple[str, ...]
    nonintervened_sha256: str
    component_modes: dict[str, str]
    treatment_component_sha256: dict[str, str]
    reset_component_sha256: dict[str, str]
    transforms: dict[str, TensorTransformAudit]
    fresh_body_pair_exact: bool
    optimizer_and_replay_inheritance_forbidden: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "intervention": self.intervention,
            "seed": self.seed,
            "donor_id": self.donor_id,
            "crossed_donor_id": self.crossed_donor_id,
            "initial_body_sha256": self.initial_body_sha256,
            "treatment_body_sha256": self.treatment_body_sha256,
            "reset_body_sha256": self.reset_body_sha256,
            "authorized_difference_keys": list(self.authorized_difference_keys),
            "observed_difference_keys": list(self.observed_difference_keys),
            "nonintervened_sha256": self.nonintervened_sha256,
            "component_modes": dict(self.component_modes),
            "treatment_component_sha256": dict(self.treatment_component_sha256),
            "reset_component_sha256": dict(self.reset_component_sha256),
            "transforms": {
                key: value.to_dict() for key, value in self.transforms.items()
            },
            "fresh_body_pair_exact": self.fresh_body_pair_exact,
            "optimizer_and_replay_inheritance_forbidden": (
                self.optimizer_and_replay_inheritance_forbidden
            ),
        }


@dataclass(frozen=True, slots=True)
class PairedFreshBodies:
    treatment: ComponentCarrier
    reset_control: ComponentCarrier
    audit: PairedFreshBodyAudit


def controlled_snapshot_per_tensor(
    source: ComponentSnapshot,
    reset_target: ComponentSnapshot,
    mode: ComponentMode,
    *,
    seed: int,
) -> tuple[ComponentSnapshot, TensorTransformAudit]:
    """Create a within-tensor shuffled or moment-matched negative control."""

    if mode not in (
        ComponentMode.MOMENT_MATCHED_PER_TENSOR,
        ComponentMode.SHUFFLED_PER_TENSOR,
    ):
        raise ValueError("controlled_snapshot_per_tensor requires a randomized mode")
    bound = bind_snapshot_to_target(source, reset_target)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    result: dict[str, Tensor] = {}
    transformed: list[str] = []
    degenerate: list[str] = []
    nonfloating: list[str] = []
    for key in sorted(bound.tensors):
        source_tensor = bound.tensors[key].detach().cpu().contiguous()
        reset_tensor = reset_target.tensors[key].detach().cpu().contiguous()
        if not source_tensor.is_floating_point():
            result[key] = reset_tensor.clone()
            nonfloating.append(key)
            continue
        flat = source_tensor.flatten()
        if flat.numel() < 2:
            # An exact scalar moment/permutation control is mathematically identical.
            result[key] = source_tensor.clone()
            degenerate.append(key)
            continue
        if mode is ComponentMode.SHUFFLED_PER_TENSOR:
            permutation = torch.randperm(flat.numel(), generator=generator)
            randomized = flat[permutation]
        else:
            working = flat.to(dtype=torch.float64)
            source_mean = working.mean()
            source_std = working.std(unbiased=False)
            if bool(source_std <= 1.0e-15):
                randomized = working.clone()
                degenerate.append(key)
            else:
                noise = torch.randn(flat.numel(), generator=generator, dtype=torch.float64)
                noise = noise - noise.mean()
                noise = noise / noise.std(unbiased=False).clamp_min(1.0e-15)
                randomized = source_mean + source_std * noise
            randomized = randomized.to(dtype=source_tensor.dtype)
        result[key] = randomized.reshape(source_tensor.shape)
        transformed.append(key)
    snapshot = ComponentSnapshot(
        component=source.component,
        tensors=result,
        body_state_keys=dict(reset_target.body_state_keys),
        metadata={
            **bound.metadata,
            "control_mode": mode.value,
            "control_seed": str(seed),
            "randomization_scope": "WITHIN_EACH_TENSOR",
        },
    )
    return snapshot, TensorTransformAudit(
        mode=mode,
        seed=seed,
        transformed_keys=tuple(transformed),
        degenerate_keys=tuple(degenerate),
        nonfloating_reset_keys=tuple(nonfloating),
    )


def build_paired_fresh_bodies(
    factory: FreshBodyFactory,
    donor: DonorBundle,
    intervention: Intervention,
    *,
    seed: int,
    crossed_donor: DonorBundle | None = None,
    bindings_by_component: Mapping[
        HeritableComponent, Mapping[str, str]
    ] | None = None,
) -> PairedFreshBodies:
    """Build an exact fresh pair and mutate only registered treatment components."""

    plan = INTERVENTION_PLANS[intervention]
    if intervention is Intervention.CROSSED_DONOR:
        if crossed_donor is None:
            raise ValueError("CROSSED_DONOR requires a distinct crossed donor")
        if crossed_donor.donor_id == donor.donor_id:
            raise ValueError("crossed donor must differ from the focal donor")
    elif crossed_donor is not None:
        raise ValueError("crossed_donor is only legal for CROSSED_DONOR")

    treatment = factory.fresh_body(seed=seed)
    reset_control = factory.fresh_body(seed=seed)
    treatment_initial = _clone_body_state(treatment)
    reset_initial = _clone_body_state(reset_control)
    initial_diff = diff_tensor_states(treatment_initial, reset_initial)
    if not initial_diff.is_empty:
        raise RuntimeError("factory did not produce an exact paired fresh body")
    initial_hash = tensor_state_sha256(treatment_initial)

    replacements: list[ComponentSnapshot] = []
    transforms: dict[str, TensorTransformAudit] = {}
    authorized: set[str] = set()
    bindings_registry = dict(bindings_by_component or {})
    for index, component in enumerate(ALL_HERITABLE_COMPONENTS):
        mode = plan.component_modes[component]
        if mode is ComponentMode.RESET:
            continue
        target_template = treatment.export_component(component).detached_clone()
        source_bundle = crossed_donor if mode is ComponentMode.CROSSED_DONOR else donor
        if source_bundle is None:
            raise AssertionError("crossed source unexpectedly missing")
        source = source_bundle.component(component)
        bindings = bindings_registry.get(component)
        bound = bind_snapshot_to_target(source, target_template, bindings=bindings)
        if mode in (
            ComponentMode.MOMENT_MATCHED_PER_TENSOR,
            ComponentMode.SHUFFLED_PER_TENSOR,
        ):
            bound, transform = controlled_snapshot_per_tensor(
                bound,
                target_template,
                mode,
                seed=seed + 104_729 * (index + 1),
            )
            transforms[component.value] = transform
        replacements.append(bound)
        authorized.update(target_template.body_state_keys.values())

    transactional_import(treatment, tuple(replacements))
    treatment_after = _clone_body_state(treatment)
    reset_after = _clone_body_state(reset_control)
    if tensor_state_sha256(reset_after) != tensor_state_sha256(reset_initial):
        raise RuntimeError("reset arm changed while constructing treatment")
    observed = diff_tensor_states(treatment_after, reset_after)
    unauthorized = (
        set(observed.changed) | set(observed.left_only) | set(observed.right_only)
    ) - authorized
    if unauthorized:
        raise RuntimeError(
            "paired intervention changed unauthorized state: "
            + ", ".join(sorted(unauthorized))
        )
    excluded = frozenset(authorized)
    treatment_nonintervened = tensor_state_sha256(treatment_after, exclude=excluded)
    reset_nonintervened = tensor_state_sha256(reset_after, exclude=excluded)
    if treatment_nonintervened != reset_nonintervened:
        raise RuntimeError("non-intervened fresh-body state is not paired")

    treatment_component_hashes = {
        component.value: component_sha256(treatment.export_component(component))
        for component in ALL_HERITABLE_COMPONENTS
    }
    reset_component_hashes = {
        component.value: component_sha256(reset_control.export_component(component))
        for component in ALL_HERITABLE_COMPONENTS
    }
    audit = PairedFreshBodyAudit(
        intervention=intervention.value,
        seed=seed,
        donor_id=donor.donor_id,
        crossed_donor_id=(
            crossed_donor.donor_id
            if intervention is Intervention.CROSSED_DONOR and crossed_donor is not None
            else None
        ),
        initial_body_sha256=initial_hash,
        treatment_body_sha256=tensor_state_sha256(treatment_after),
        reset_body_sha256=tensor_state_sha256(reset_after),
        authorized_difference_keys=tuple(sorted(authorized)),
        observed_difference_keys=observed.changed,
        nonintervened_sha256=treatment_nonintervened,
        component_modes={
            component.value: plan.component_modes[component].value
            for component in ALL_HERITABLE_COMPONENTS
        },
        treatment_component_sha256=treatment_component_hashes,
        reset_component_sha256=reset_component_hashes,
        transforms=transforms,
        fresh_body_pair_exact=True,
        optimizer_and_replay_inheritance_forbidden=True,
    )
    return PairedFreshBodies(treatment, reset_control, audit)


def crossed_donor_for(
    donor_id: int, donor_ids: Sequence[int]
) -> int:
    """Deterministic cyclic donor crossing with no self-cross."""

    ordered = tuple(sorted(set(donor_ids)))
    if len(ordered) < 2:
        raise ValueError("crossed donor control requires at least two donors")
    try:
        index = ordered.index(donor_id)
    except ValueError as error:
        raise ValueError(f"focal donor {donor_id} is absent") from error
    return ordered[(index + 1) % len(ordered)]


def _clone_body_state(body: ComponentCarrier) -> dict[str, Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in body.state_dict().items()
    }
