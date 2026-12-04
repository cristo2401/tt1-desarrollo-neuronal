"""Direct, resource-matched causal pilot on one canonical primitive capability.

Matching is completed from analytic parameter/MAC profiles before any outcome is
evaluated.  If either static control is outside its fixed tolerance the pilot
returns ``NO_FEASIBLE`` and does not train any arm.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

import torch
from neurodev_phase5sol.primitives import (
    PrimitiveLayout,
    PrimitiveRole,
    PrimitiveSource,
    primitive_batch,
)
from torch import Tensor, nn
from torch.nn import functional

from .arena import Capability, CapabilityDataset, DiscoverySplit
from .contracts import SkillABI, SkillKind, canonical_coords
from .phenotype import ImplantationPlan
from .resource_controls import (
    AnalyticResourceProfile,
    ClosedStaticGrid,
    NoPrimitivesResourceSham,
    ReadoutHeadSpec,
    ResourceControlKind,
    ResourceMatchError,
    ResourceWorkPlan,
    SharedPrimitiveReadoutHead,
    StaticCandidateSpec,
    StaticPrimitiveControl,
    WorkCounter,
    analytic_resource_profile_from_module,
    match_static_controls,
    no_primitives_sham_profile,
)
from .skill_library import SkillLibrary

RESOURCE_CAPABILITY_SCHEMA: Final = "phase5-sol1-resource-capability-pilot-v1"
RESOURCE_CAPABILITY_CONFIG_SCHEMA: Final = "phase5-sol1-resource-capability-locked-v1"
ACKNOWLEDGEMENT: Final = "RETROSPECTIVE_NON_CONFIRMATORY_DISCOVERY"
TARGET_PLAN: Final = ImplantationPlan((SkillKind.GLOBAL_ATTENTION,))


@dataclass(frozen=True, slots=True)
class ResourceCapabilityConfig:
    pairs_per_split: int = 32
    batch_size: int = 16
    optimizer_updates: int = 80
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    maximum_gradient_norm: float = 2.0
    static_widths: tuple[int, ...] = tuple(range(48, 129, 8))
    static_depths: tuple[int, ...] = (1, 2, 3)
    device: str = "cpu"

    def __post_init__(self) -> None:
        integers = (self.pairs_per_split, self.batch_size, self.optimizer_updates)
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in integers
        ):
            raise ValueError("resource pilot counts must be positive integers")
        scales = (self.learning_rate, self.maximum_gradient_norm)
        if any(not math.isfinite(value) or value <= 0.0 for value in scales):
            raise ValueError("resource pilot positive scales are invalid")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError("resource pilot weight decay is invalid")
        if self.batch_size > 2 * self.pairs_per_split:
            raise ValueError("batch size cannot exceed the canonical split size")
        for name, values in (
            ("static widths", self.static_widths),
            ("static depths", self.static_depths),
        ):
            if not values or len(values) != len(set(values)) or any(value < 1 for value in values):
                raise ValueError(f"{name} must be non-empty, positive and unique")
        if not self.device:
            raise ValueError("resource pilot device is required")

    @property
    def work_plan(self) -> ResourceWorkPlan:
        return ResourceWorkPlan(
            optimizer_updates=self.optimizer_updates,
            batches_per_update=1,
            probe_evaluations=2,
            search_work_units=0,
            search_forward_macs=0,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "pairs_per_split": self.pairs_per_split,
            "batch_size": self.batch_size,
            "optimizer_updates": self.optimizer_updates,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "maximum_gradient_norm": self.maximum_gradient_norm,
            "static_widths": list(self.static_widths),
            "static_depths": list(self.static_depths),
            "device": self.device,
        }


class _GlobalAttentionPath(nn.Module):
    """SOL1 preallocated library with the fixed useful skill selected by plan."""

    def __init__(self) -> None:
        super().__init__()
        self.library = SkillLibrary(SkillABI.reference())
        self.plan = TARGET_PLAN

    def forward(self, values: Tensor) -> Tensor:
        batch = primitive_batch(
            values,
            role=PrimitiveRole.PHENOTYPE,
            layout=PrimitiveLayout.SET,
            source_type=PrimitiveSource.CONTROL,
            coords=canonical_coords(PrimitiveLayout.SET, values.shape[0], like=values),
        )
        if self.plan.skills != (SkillKind.GLOBAL_ATTENTION,):
            raise RuntimeError("resource pilot target plan changed after preregistration")
        return cast(Tensor, self.library(self.plan.skills[0], batch).delta)


class _PrimitiveTarget(nn.Module):
    def __init__(self, head: ReadoutHeadSpec, *, sham: bool) -> None:
        super().__init__()
        path: nn.Module = _GlobalAttentionPath()
        self.transform = NoPrimitivesResourceSham(path) if sham else path
        self.head = SharedPrimitiveReadoutHead(head)
        self.sham = sham

    def forward(self, values: Tensor, valid: Tensor) -> Tensor:
        if valid.dtype is not torch.bool or valid.shape != values.shape[:2]:
            raise ValueError("resource pilot valid mask must be boolean [batch, 8]")
        if not bool(valid.all()):
            raise ValueError("the canonical distant-binding pilot requires all tokens valid")
        hidden = self.transform(values) if self.sham else values + self.transform(values)
        return cast(Tensor, self.head(hidden, valid))


def _target_profile(
    model: _PrimitiveTarget, config: ResourceCapabilityConfig
) -> AnalyticResourceProfile:
    active = tuple(
        name
        for name, _ in model.named_parameters()
        if "modules_by_kind.GLOBAL_ATTENTION" in name or name.startswith("head.")
    )
    batch = config.batch_size
    tokens = 8
    dimension = 48
    attention_macs = (
        4 * batch * tokens * dimension * dimension + 2 * batch * tokens * tokens * dimension
    )
    return analytic_resource_profile_from_module(
        model,
        active_parameter_names=active,
        forward_mac_breakdown={
            "global_attention": attention_macs,
            "shared_head": model.head.spec.forward_macs(batch),
        },
        batch_size=batch,
        head=model.head.spec,
        work_plan=config.work_plan,
        control_kind=ResourceControlKind.TARGET,
        label="sol1_global_attention_target",
    )


def _closed_grid(config: ResourceCapabilityConfig, head: ReadoutHeadSpec) -> ClosedStaticGrid:
    return ClosedStaticGrid(
        "resource_capability_static_grid_v1",
        tuple(
            StaticCandidateSpec(width, depth, head)
            for depth in config.static_depths
            for width in config.static_widths
        ),
    )


def preflight_resource_capability(
    config: ResourceCapabilityConfig | None = None,
) -> dict[str, object]:
    """Freeze performance-blind matches, or return an auditable NO_FEASIBLE result."""

    resolved = ResourceCapabilityConfig() if config is None else config
    head = ReadoutHeadSpec(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        target = _PrimitiveTarget(head, sham=False)
    profile = _target_profile(target, resolved)
    grid = _closed_grid(resolved, head)
    base: dict[str, object] = {
        "schema_version": RESOURCE_CAPABILITY_SCHEMA,
        "stage": "PRE_OUTCOME_RESOURCE_MATCH",
        "capability": Capability.DISTANT_BINDING.value,
        "skill_plan": [SkillKind.GLOBAL_ATTENTION.value],
        "implantation_plan": TARGET_PLAN.to_dict(),
        "implantation_plan_sha256": TARGET_PLAN.sha256(),
        "target_profile": profile.to_dict(),
        "target_profile_sha256": profile.sha256(),
        "closed_grid": grid.to_dict(),
        "closed_grid_sha256": grid.sha256(),
        "selection_uses_task_performance": False,
        "task_scores_observed": False,
        "confirmatory_claims_allowed": False,
        "causal_claims_allowed": False,
        "superiority_claims_allowed": False,
    }
    try:
        matches = match_static_controls(profile, grid)
    except ResourceMatchError as error:
        base.update(
            {
                "status": "NO_FEASIBLE",
                "reason": str(error),
                "matches": None,
            }
        )
        base["preflight_sha256"] = _sha256(base)
        return base
    base.update({"status": "FEASIBLE", "reason": None, "matches": matches.to_dict()})
    base["preflight_sha256"] = _sha256(base)
    return base


def run_resource_capability_pilot(
    *,
    seed: int,
    config: ResourceCapabilityConfig | None = None,
) -> dict[str, object]:
    """Run four arms only after both resource matches are fixed and hashed."""

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("resource pilot seed must be a non-negative integer")
    resolved = ResourceCapabilityConfig() if config is None else config
    preflight = preflight_resource_capability(resolved)
    artifact: dict[str, object] = {
        "schema_version": RESOURCE_CAPABILITY_SCHEMA,
        "status": preflight["status"],
        "seed": seed,
        "config": resolved.to_dict(),
        "preflight": preflight,
        "results_observed": False,
        "confirmatory_claims_allowed": False,
        "causal_claims_allowed": False,
        "superiority_claims_allowed": False,
        "external_data": False,
    }
    if preflight["status"] != "FEASIBLE":
        artifact["conditions"] = None
        artifact["artifact_payload_sha256"] = _sha256(artifact)
        return artifact

    device = torch.device(resolved.device)
    train = CapabilityDataset(
        DiscoverySplit.TRAIN,
        generation_seed=seed,
        pairs_per_capability=resolved.pairs_per_split,
        capabilities=(Capability.DISTANT_BINDING,),
    )
    probe = CapabilityDataset(
        DiscoverySplit.INNER_PROBE,
        generation_seed=seed,
        pairs_per_capability=resolved.pairs_per_split,
        capabilities=(Capability.DISTANT_BINDING,),
    )
    training_batches = _training_batches(train, resolved, seed)
    probe_batch = _dataset_batch(probe, tuple(range(min(resolved.batch_size, len(probe)))), device)
    head_spec = ReadoutHeadSpec(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 17)
        canonical_head = SharedPrimitiveReadoutHead(head_spec)
    head_state = copy.deepcopy(canonical_head.state_dict())
    head_initial_sha256 = _module_sha256(canonical_head)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 31)
        target = _PrimitiveTarget(head_spec, sham=False).to(device)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 31)
        sham = _PrimitiveTarget(head_spec, sham=True).to(device)
    target.head.load_state_dict(head_state, strict=True)
    sham.head.load_state_dict(head_state, strict=True)
    profile = _target_profile(target, resolved)
    matches = match_static_controls(profile, _closed_grid(resolved, head_spec))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 43)
        parameter_static = StaticPrimitiveControl(matches.parameter_matched.candidate).to(device)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 47)
        mac_static = StaticPrimitiveControl(matches.train_mac_matched.candidate).to(device)
    parameter_static.head.load_state_dict(head_state, strict=True)
    mac_static.head.load_state_dict(head_state, strict=True)

    arms: tuple[tuple[ResourceControlKind, nn.Module], ...] = (
        (ResourceControlKind.TARGET, target),
        (ResourceControlKind.NO_PRIMITIVES_RESOURCE_SHAM, sham),
        (ResourceControlKind.STATIC_PARAMETER_MATCHED, parameter_static),
        (ResourceControlKind.STATIC_TRAIN_MAC_MATCHED, mac_static),
    )
    condition_results: dict[str, object] = {}
    for kind, model in arms:
        result = _train_arm(
            model,
            training_batches,
            probe_batch,
            resolved,
        )
        receipt = cast(Mapping[str, object], result["work_receipt"])
        if receipt["is_exact"] is not True:
            raise RuntimeError("resource pilot arm did not execute its exact work plan")
        if kind is ResourceControlKind.TARGET:
            arm_profile = profile
        elif kind is ResourceControlKind.NO_PRIMITIVES_RESOURCE_SHAM:
            counter = _counter_from_receipt(resolved.work_plan, receipt)
            arm_profile = no_primitives_sham_profile(profile, counter.receipt())
        elif kind is ResourceControlKind.STATIC_PARAMETER_MATCHED:
            arm_profile = matches.parameter_matched.candidate_profile
        else:
            arm_profile = matches.train_mac_matched.candidate_profile
        result["resource_profile"] = arm_profile.to_dict()
        result["resource_profile_sha256"] = arm_profile.sha256()
        result["head_initial_sha256"] = head_initial_sha256
        condition_results[kind.value] = result

    artifact.update(
        {
            "status": "PASS",
            "results_observed": True,
            "matching_fixed_before_outcomes": True,
            "selection_uses_task_performance": False,
            "dataset": {
                "train": train.manifest(),
                "probe": probe.manifest(),
                "training_stream_sha256": _training_stream_sha256(training_batches),
                "probe_batch_sha256": _batch_sha256(probe_batch),
                "same_stream_for_every_condition": True,
            },
            "shared_head": {
                "spec": head_spec.to_dict(),
                "initial_sha256": head_initial_sha256,
                "identical_initial_state_every_condition": True,
            },
            "conditions": condition_results,
            "allowed_interpretation": ["DESCRIPTIVE", "HYPOTHESIS_GENERATING"],
            "prohibited_interpretation": ["CONFIRMATORY", "GENERAL_SUPERIORITY"],
        }
    )
    artifact["artifact_payload_sha256"] = _sha256(artifact)
    return artifact


def _counter_from_receipt(plan: ResourceWorkPlan, payload: Mapping[str, object]) -> WorkCounter:
    observed = cast(Mapping[str, int], payload["observed"])
    counter = WorkCounter(plan)
    counter.record_optimizer_update(observed["optimizer_updates"])
    counter.record_training_batch(observed["training_batches"])
    counter.record_probe(observed["probe_evaluations"])
    counter.record_search_work(
        units=observed["search_work_units"],
        forward_macs=observed["search_forward_macs"],
        backward_macs=observed["search_backward_macs"],
    )
    return counter


def _train_arm(
    model: nn.Module,
    batches: Sequence[dict[str, Tensor]],
    probe: dict[str, Tensor],
    config: ResourceCapabilityConfig,
) -> dict[str, object]:
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    counter = WorkCounter(config.work_plan)
    initial = _evaluate(model, probe)
    counter.record_probe()
    losses: list[float] = []
    for batch in batches:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch["tokens"], batch["valid"])
        loss = functional.cross_entropy(logits, batch["target"])
        torch.autograd.backward(loss)
        nn.utils.clip_grad_norm_(
            model.parameters(), config.maximum_gradient_norm, error_if_nonfinite=True
        )
        optimizer.step()
        losses.append(float(loss.detach().item()))
        counter.record_training_batch()
        counter.record_optimizer_update()
    final = _evaluate(model, probe)
    counter.record_probe()
    receipt = counter.receipt()
    return {
        "initial_probe": initial,
        "final_probe": final,
        "accuracy_delta": final["accuracy"] - initial["accuracy"],
        "mean_training_loss": sum(losses) / len(losses),
        "work_receipt": receipt.to_dict(),
        "work_receipt_sha256": receipt.sha256(),
        "finite_gradients": all(
            parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
            for parameter in model.parameters()
        ),
    }


def _evaluate(model: nn.Module, batch: Mapping[str, Tensor]) -> dict[str, float]:
    mode = model.training
    model.eval()
    with torch.inference_mode():
        logits = model(batch["tokens"], batch["valid"])
        loss = functional.cross_entropy(logits, batch["target"])
        accuracy = (logits.argmax(dim=1) == batch["target"]).float().mean()
    model.train(mode)
    return {"loss": float(loss.item()), "accuracy": float(accuracy.item())}


def _training_batches(
    dataset: CapabilityDataset,
    config: ResourceCapabilityConfig,
    seed: int,
) -> tuple[dict[str, Tensor], ...]:
    device = torch.device(config.device)
    generator = torch.Generator().manual_seed(seed + 101)
    batches: list[dict[str, Tensor]] = []
    order = torch.empty(0, dtype=torch.long)
    cursor = 0
    for _ in range(config.optimizer_updates):
        if cursor + config.batch_size > len(order):
            order = torch.randperm(len(dataset), generator=generator)
            cursor = 0
        selected = order[cursor : cursor + config.batch_size].tolist()
        cursor += config.batch_size
        batches.append(_dataset_batch(dataset, tuple(selected), device))
    return tuple(batches)


def _dataset_batch(
    dataset: CapabilityDataset, indices: Sequence[int], device: torch.device
) -> dict[str, Tensor]:
    rows = [dataset[index] for index in indices]
    return {
        name: torch.stack([row[name] for row in rows]).to(device)
        for name in ("tokens", "valid", "target")
    }


def _training_stream_sha256(batches: Sequence[Mapping[str, Tensor]]) -> str:
    digest = hashlib.sha256()
    for batch in batches:
        digest.update(_batch_sha256(batch).encode())
    return digest.hexdigest()


def _batch_sha256(batch: Mapping[str, Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(batch):
        value = batch[name].detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _module_sha256(module: nn.Module) -> str:
    return _batch_sha256(module.state_dict())


def _sha256(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def write_resource_capability_artifact(path: Path, payload: Mapping[str, object]) -> None:
    stored = payload.get("artifact_payload_sha256")
    if not isinstance(stored, str):
        raise TypeError("resource capability artifact has no payload hash")
    without_hash = dict(payload)
    del without_hash["artifact_payload_sha256"]
    if _sha256(without_hash) != stored:
        raise ValueError("resource capability artifact hash mismatch")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        raise FileExistsError(f"refusing to overwrite resource artifact: {path}") from None
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def load_resource_capability_config(path: Path) -> tuple[ResourceCapabilityConfig, tuple[int, ...]]:
    loaded: object = json.loads(path.read_text(encoding="utf-8"))
    raw = _mapping(loaded, "resource capability config")
    expected_root = {
        "schema_version",
        "status",
        "evidence_class",
        "confirmatory_claims_allowed",
        "locked_seeds",
        "capability",
        "target_skill_plan",
        "conditions",
        "pilot_config",
        "matching",
        "execution",
    }
    _require_exact_keys(raw, expected_root, "resource capability config")
    if raw["schema_version"] != RESOURCE_CAPABILITY_CONFIG_SCHEMA:
        raise ValueError("unsupported resource capability config")
    fixed_declarations = {
        "status": "LOCKED_BEFORE_CAMPAIGN",
        "evidence_class": "RETROSPECTIVE_MECHANISTIC_DISCOVERY",
        "confirmatory_claims_allowed": False,
        "capability": Capability.DISTANT_BINDING.value,
    }
    for name, expected in fixed_declarations.items():
        if raw[name] != expected:
            raise ValueError(f"locked declaration changed: {name}")
    if _string_list(raw["target_skill_plan"], "target skill plan") != [
        SkillKind.GLOBAL_ATTENTION.value
    ]:
        raise ValueError("locked target skill plan changed")
    expected_conditions = [kind.value for kind in ResourceControlKind]
    if _string_list(raw["conditions"], "conditions") != expected_conditions:
        raise ValueError("locked resource conditions changed")

    raw_seeds = _list(raw["locked_seeds"], "locked seeds")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in raw_seeds):
        raise TypeError("locked seeds must be integers")
    locked = tuple(cast(list[int], raw_seeds))
    if locked != (59701, 59702, 59703, 59704, 59705, 59706):
        raise ValueError("resource capability seeds differ from the locked replication")

    matching = _mapping(raw["matching"], "matching")
    _require_exact_keys(
        matching,
        {
            "stage",
            "closed_grid",
            "parameter_tolerance",
            "train_mac_tolerance",
            "task_scores_permitted",
            "no_feasible_policy",
        },
        "matching",
    )
    expected_matching: dict[str, object] = {
        "stage": "PRE_OUTCOME_RESOURCE_MATCH",
        "closed_grid": True,
        "parameter_tolerance": 0.01,
        "train_mac_tolerance": 0.05,
        "task_scores_permitted": False,
        "no_feasible_policy": "STOP_WITH_NO_FEASIBLE_ARTIFACT",
    }
    if dict(matching) != expected_matching:
        raise ValueError("locked resource matching policy changed")

    execution = _mapping(raw["execution"], "execution")
    if dict(execution) != {
        "mamba_environment": "ml-repro-pytorch",
        "parallel_workers_default": 2,
        "parallel_workers_maximum": 6,
        "overwrite_allowed": False,
    }:
        raise ValueError("locked execution policy changed")

    config = _mapping(raw["pilot_config"], "pilot config")
    _require_exact_keys(
        config,
        {
            "pairs_per_split",
            "batch_size",
            "optimizer_updates",
            "learning_rate",
            "weight_decay",
            "maximum_gradient_norm",
            "static_widths",
            "static_depths",
            "device",
        },
        "pilot config",
    )
    return (
        ResourceCapabilityConfig(
            pairs_per_split=_integer(config["pairs_per_split"], "pairs per split"),
            batch_size=_integer(config["batch_size"], "batch size"),
            optimizer_updates=_integer(config["optimizer_updates"], "optimizer updates"),
            learning_rate=_number(config["learning_rate"], "learning rate"),
            weight_decay=_number(config["weight_decay"], "weight decay"),
            maximum_gradient_norm=_number(config["maximum_gradient_norm"], "maximum gradient norm"),
            static_widths=tuple(
                _integer(value, "static width")
                for value in _list(config["static_widths"], "static widths")
            ),
            static_depths=tuple(
                _integer(value, "static depth")
                for value in _list(config["static_depths"], "static depths")
            ),
            device=_string(config["device"], "device"),
        ),
        locked,
    )


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise TypeError(f"{label} must be a string-keyed object")
    return cast(dict[str, object], value)


def _list(value: object, label: str) -> list[object]:
    if not isinstance(value, list):
        raise TypeError(f"{label} must be a list")
    return cast(list[object], value)


def _string_list(value: object, label: str) -> list[str]:
    items = _list(value, label)
    if any(not isinstance(item, str) for item in items):
        raise TypeError(f"{label} must contain strings")
    return cast(list[str], items)


def _require_exact_keys(payload: Mapping[str, object], expected: set[str], label: str) -> None:
    if set(payload) != expected:
        raise ValueError(f"{label} keys differ from the locked schema")


def _integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    return value


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be numeric")
    return float(value)


def _string(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--acknowledge", required=True)
    args = parser.parse_args(argv)
    if args.acknowledge != ACKNOWLEDGEMENT:
        parser.error("retrospective non-confirmatory acknowledgement required")
    config, seeds = load_resource_capability_config(cast(Path, args.config))
    seed = cast(int, args.seed)
    if seed not in seeds:
        parser.error("seed is outside the locked replication")
    payload = run_resource_capability_pilot(seed=seed, config=config)
    write_resource_capability_artifact(cast(Path, args.output), payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
