"""Paired candidate/NOOP evaluation with common random numbers and explicit state."""

from __future__ import annotations

import copy
import hashlib
import itertools
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from enum import StrEnum
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional

from .arena import ArenaSplit, MechanisticDataset
from .contracts import CausalMetrics, JsonValue, canonical_sha256
from .controls import StaticTokenControl, static_profile
from .durability import load_checkpoint, load_json, save_checkpoint, save_json
from .r2_api import ReferenceInterpreter, VerifiedProgram
from .runtime_fast import BatchedCheckInterpreter
from .search import FunctionalDescriptor


class TwinBranch(StrEnum):
    CANDIDATE = "CANDIDATE"
    # Backwards-compatible Python name only: R1.3 is a functional NOOP, not a
    # claim of matched physical backward work. Resource controls are separate.
    NOOP_RESOURCE_SHAM = "NOOP"


class TwinNumericalFailure(FloatingPointError):
    """Attributed numerical failure, never an infrastructure/control success."""

    def __init__(self, branch: TwinBranch, reason: str) -> None:
        super().__init__(reason)
        self.branch = TwinBranch(branch)
        self.reason = reason
        self.evaluation_seed: int | None = None


@dataclass(frozen=True, slots=True)
class TwinConfig:
    updates: int = 32
    batch_size: int = 32
    evaluation_interval: int = 8
    learning_rate: float = 7e-4
    weight_decay: float = 8e-5
    gradient_clip: float = 3.0
    checkpoint_interval: int = 16
    batched_finite_checks: bool = True

    def __post_init__(self) -> None:
        if (
            min(self.updates, self.batch_size, self.evaluation_interval, self.checkpoint_interval)
            < 1
        ):
            raise ValueError("twin integer configuration must be positive")
        if self.updates % self.evaluation_interval:
            raise ValueError("updates must be divisible by evaluation_interval")
        if self.learning_rate <= 0.0 or self.weight_decay < 0.0 or self.gradient_clip <= 0.0:
            raise ValueError("invalid optimizer configuration")


@dataclass(frozen=True, slots=True)
class BranchResult:
    branch: TwinBranch
    curve: tuple[float, ...]
    frozen_accuracy: float | None
    recovery_curve: tuple[float, ...]
    state_writes: int
    training_examples: int
    final_state_sha256: str
    final_model_sha256: str

    @property
    def endpoint(self) -> float:
        return self.curve[-1]

    @property
    def auc(self) -> float:
        return normalized_auc(self.curve)

    @property
    def recovery_auc(self) -> float | None:
        return None if not self.recovery_curve else normalized_auc(self.recovery_curve)

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "branch": self.branch.value,
            "curve": list(self.curve),
            "endpoint": self.endpoint,
            "auc": self.auc,
            "frozen_accuracy": self.frozen_accuracy,
            "recovery_curve": list(self.recovery_curve),
            "recovery_auc": self.recovery_auc,
            "state_writes": self.state_writes,
            "training_examples": self.training_examples,
            "final_state_sha256": self.final_state_sha256,
            "final_model_sha256": self.final_model_sha256,
            "final_model_hash_scope": "ACTIVE_FUNCTIONAL_MODEL",
            "recovery_curve_semantics": "HELD_OUT_SAME_FAMILY_ADAPTATION_NOT_MEMORY_RECOVERY",
        }

    @classmethod
    def from_dict(cls, value: dict) -> BranchResult:
        return cls(
            TwinBranch(value["branch"]),
            tuple(value["curve"]),
            value["frozen_accuracy"],
            tuple(value["recovery_curve"]),
            value["state_writes"],
            value["training_examples"],
            value["final_state_sha256"],
            value["final_model_sha256"],
        )


@dataclass(frozen=True, slots=True)
class TwinEvaluation:
    program_sha256: str
    parent_state_sha256: str
    schedule_sha256: str
    recovery_schedule_sha256: str | None
    branch_order: tuple[TwinBranch, TwinBranch]
    candidate: BranchResult
    noop: BranchResult
    metrics: CausalMetrics
    descriptor: FunctionalDescriptor
    evaluation_seed: int
    dataset_manifests: tuple[dict[str, JsonValue], ...]
    replicate_evaluation_sha256s: tuple[str, ...] = ()
    resource_sham_backward_is_exact: bool = False

    def to_dict(self) -> dict[str, JsonValue]:
        payload: dict[str, JsonValue] = {
            "schema": "phase5-galaxy2-twin-evaluation-v2",
            "protocol_revision": "GALAXY.2-R1.3",
            "noop_optimizer_is_program_independent": True,
            "program_sha256": self.program_sha256,
            "parent_state_sha256": self.parent_state_sha256,
            "schedule_sha256": self.schedule_sha256,
            "recovery_schedule_sha256": self.recovery_schedule_sha256,
            "branch_order": [item.value for item in self.branch_order],
            "candidate": self.candidate.to_dict(),
            "noop": self.noop.to_dict(),
            "metrics": self.metrics.to_dict(),
            "descriptor": {
                "interaction_span": self.descriptor.interaction_span,
                "behavior_axis": self.descriptor.behavior_axis,
            },
            "evaluation_seed": self.evaluation_seed,
            "dataset_manifests": list(self.dataset_manifests),
            "replicate_evaluation_sha256s": list(self.replicate_evaluation_sha256s),
            "locked_outcomes_observed": self.metrics.locked_observed,
            "resource_sham_backward_is_exact": self.resource_sham_backward_is_exact,
            "causal_claim_is_equal_compute": False,
            "torch_deterministic_algorithms": True,
        }
        payload["evaluation_sha256"] = canonical_sha256(payload)
        return payload

    @classmethod
    def from_dict(cls, value: dict) -> TwinEvaluation:
        if value.get("protocol_revision") != "GALAXY.2-R1.3":
            raise ValueError("cannot reuse a pre-R1.3 twin")
        return cls(
            value["program_sha256"],
            value["parent_state_sha256"],
            value["schedule_sha256"],
            value["recovery_schedule_sha256"],
            tuple(TwinBranch(item) for item in value["branch_order"]),
            BranchResult.from_dict(value["candidate"]),
            BranchResult.from_dict(value["noop"]),
            CausalMetrics(**{f.name: value["metrics"].get(f.name) for f in fields(CausalMetrics)}),
            FunctionalDescriptor(**value["descriptor"]),
            value["evaluation_seed"],
            tuple(value["dataset_manifests"]),
            tuple(value["replicate_evaluation_sha256s"]),
        )


class _ProgramClassifier(nn.Module):
    def __init__(
        self,
        verified: VerifiedProgram,
        *,
        seed: int,
        branch: TwinBranch,
        batched_finite_checks: bool = True,
    ) -> None:
        super().__init__()
        interpreter = BatchedCheckInterpreter if batched_finite_checks else ReferenceInterpreter
        self.program = interpreter(verified, initialization_seed=seed)
        self.branch = branch
        self.active_gain = nn.Parameter(torch.zeros(()))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 1)
            self.head = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 2))

    def forward(
        self,
        tokens: Tensor,
        state: Mapping[str, Tensor] | None,
    ) -> tuple[Tensor, dict[str, Tensor], int]:
        if self.branch is TwinBranch.CANDIDATE:
            result = self.program(tokens, state)
            hidden = tokens + torch.tanh(self.active_gain) * (result.output - tokens)
            next_state = result.next_state
            writes = result.state_writes
        else:
            # No live shadow gradient or unused program may affect the host's
            # optimizer, clipping, state or RNG. This is the causal baseline.
            hidden = tokens
            next_state = {} if state is None else dict(state)
            writes = 0
        logits = self.head(hidden.mean(dim=1))
        return logits, next_state, writes


class _StaticClassifier(nn.Module):
    def __init__(self, width: int, *, seed: int, branch: TwinBranch) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.control = StaticTokenControl(width)
        self.branch = branch
        self.active_gain = nn.Parameter(torch.zeros(()))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 1)
            self.head = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 2))

    def forward(
        self,
        tokens: Tensor,
        state: Mapping[str, Tensor] | None,
    ) -> tuple[Tensor, dict[str, Tensor], int]:
        del state
        if self.branch is TwinBranch.CANDIDATE:
            output = self.control(tokens)
            hidden = tokens + torch.tanh(self.active_gain) * (output - tokens)
        else:
            hidden = tokens
        logits = self.head(hidden.mean(dim=1))
        return logits, {}, 0


@dataclass(frozen=True, slots=True)
class StaticControlEvaluation:
    target_program_sha256: str
    control_width: int
    evaluation_seed: int
    metrics: CausalMetrics
    candidate: BranchResult
    noop: BranchResult
    dataset_manifests: tuple[dict[str, JsonValue], ...]

    def to_dict(self) -> dict[str, JsonValue]:
        payload: dict[str, JsonValue] = {
            "schema": "phase5-galaxy2-static-control-evaluation-v1",
            "target_program_sha256": self.target_program_sha256,
            "control_width": self.control_width,
            "evaluation_seed": self.evaluation_seed,
            "metrics": self.metrics.to_dict(),
            "candidate": self.candidate.to_dict(),
            "noop": self.noop.to_dict(),
            "dataset_manifests": list(self.dataset_manifests),
            "locked_outcomes_observed": self.metrics.locked_observed,
        }
        payload["evaluation_sha256"] = canonical_sha256(payload)
        return payload


def evaluate_static_control(
    target_program_sha256: str,
    width: int,
    train: MechanisticDataset,
    report: MechanisticDataset,
    frozen: MechanisticDataset,
    recovery: MechanisticDataset,
    *,
    seed: int,
    device: torch.device,
    config: TwinConfig,
    cache_root: Path | None = None,
) -> StaticControlEvaluation:
    """Train an independently parameterized static arm on the locked common panel."""

    torch.use_deterministic_algorithms(True)
    schedule = (
        episodic_batch_schedule(len(train), config.updates, config.batch_size, seed + 101)
        if train.mechanism.episodic
        else batch_schedule(len(train), config.updates, config.batch_size, seed + 101)
    )
    recovery_updates = max(2, config.updates // 4)
    recovery_schedule = (
        episodic_batch_schedule(len(recovery), recovery_updates, config.batch_size, seed + 151)
        if recovery.mechanism.episodic
        else batch_schedule(len(recovery), recovery_updates, config.batch_size, seed + 151)
    )
    order_generator = torch.Generator().manual_seed(seed + 211)
    branches = [TwinBranch.CANDIDATE, TwinBranch.NOOP_RESOURCE_SHAM]
    if int(torch.randint(2, (), generator=order_generator).item()):
        branches.reverse()
    base = _StaticClassifier(width, seed=seed + 307, branch=TwinBranch.CANDIDATE)
    adaptation_eval = MechanisticDataset(
        recovery.mechanism, ArenaSplit.ADAPT_EVAL, seed=recovery.seed, examples=len(recovery)
    )
    parent_hash = module_sha256(base)
    results: dict[TwinBranch, BranchResult] = {}
    for branch in branches:
        model = copy.deepcopy(base)
        model.branch = branch
        if module_sha256(model) != parent_hash:
            raise RuntimeError("static control clone did not preserve its checkpoint")
        results[branch] = _run_branch(
            model.to(device),
            branch,
            train,
            report,
            frozen,
            recovery,
            schedule,
            recovery_schedule,
            device=device,
            config=config,
            adaptation_eval=adaptation_eval,
            cache_root=cache_root,
        )
    candidate = results[TwinBranch.CANDIDATE]
    noop = results[TwinBranch.NOOP_RESOURCE_SHAM]
    if candidate.frozen_accuracy is None or noop.frozen_accuracy is None:
        raise AssertionError("static locked control has no frozen outcome")
    if candidate.recovery_auc is None or noop.recovery_auc is None:
        raise AssertionError("static locked control has no recovery outcome")
    frozen_delta = candidate.frozen_accuracy - noop.frozen_accuracy
    profile = static_profile(width)
    metrics = CausalMetrics(
        candidate.endpoint - noop.endpoint,
        candidate.auc - noop.auc,
        frozen_delta,
        None,
        None,
        None,
        profile.resident_parameters,
        profile.forward_macs_per_example,
        0,
        adaptation_auc_delta=candidate.recovery_auc - noop.recovery_auc,
    )
    return StaticControlEvaluation(
        target_program_sha256,
        width,
        seed,
        metrics,
        candidate,
        noop,
        (
            train.manifest(),
            report.manifest(),
            frozen.manifest(),
            recovery.manifest(),
            adaptation_eval.manifest(),
        ),
    )


def evaluate_twins(
    verified: VerifiedProgram,
    train: MechanisticDataset,
    report: MechanisticDataset,
    frozen: MechanisticDataset | None = None,
    recovery: MechanisticDataset | None = None,
    *,
    seed: int,
    device: torch.device,
    config: TwinConfig | None = None,
    cache_root: Path | None = None,
) -> TwinEvaluation:
    resolved = TwinConfig() if config is None else config
    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
    if (frozen is None) != (recovery is None):
        raise ValueError("frozen and recovery datasets must be both absent or both present")
    datasets = (train, report) if frozen is None else (train, report, frozen, recovery)
    if any(item is None for item in datasets):  # pragma: no cover - narrowed above
        raise AssertionError("unexpected missing twin dataset")
    concrete = tuple(item for item in datasets if item is not None)
    if len({item.mechanism.layout for item in concrete}) != 1:
        raise ValueError("all twin datasets must share a layout")
    schedule = (
        episodic_batch_schedule(len(train), resolved.updates, resolved.batch_size, seed + 101)
        if train.mechanism.episodic
        else batch_schedule(len(train), resolved.updates, resolved.batch_size, seed + 101)
    )
    schedule_hash = _schedule_sha256(schedule)
    recovery_schedule: tuple[tuple[int, ...], ...] = ()
    recovery_schedule_hash: str | None = None
    if recovery is not None:
        recovery_updates = max(2, resolved.updates // 4)
        recovery_schedule = (
            episodic_batch_schedule(
                len(recovery), recovery_updates, resolved.batch_size, seed + 151
            )
            if recovery.mechanism.episodic
            else batch_schedule(len(recovery), recovery_updates, resolved.batch_size, seed + 151)
        )
        recovery_schedule_hash = _schedule_sha256(recovery_schedule)
    order_generator = torch.Generator().manual_seed(seed + 211)
    branches = [TwinBranch.CANDIDATE, TwinBranch.NOOP_RESOURCE_SHAM]
    if int(torch.randint(2, (), generator=order_generator).item()):
        branches.reverse()
    base = _ProgramClassifier(
        verified,
        seed=seed + 307,
        branch=TwinBranch.CANDIDATE,
        batched_finite_checks=resolved.batched_finite_checks,
    )
    adaptation_eval = (
        None
        if recovery is None
        else MechanisticDataset(
            recovery.mechanism, ArenaSplit.ADAPT_EVAL, seed=recovery.seed, examples=len(recovery)
        )
    )
    parent_hash = module_sha256(base)
    results: dict[TwinBranch, BranchResult] = {}
    for branch in branches:
        model = copy.deepcopy(base)
        model.branch = branch
        if module_sha256(model) != parent_hash:
            raise RuntimeError("twin clone did not preserve the parent checkpoint")
        try:
            results[branch] = _run_branch(
                model.to(device),
                branch,
                train,
                report,
                frozen,
                recovery,
                schedule,
                recovery_schedule,
                device=device,
                config=resolved,
                adaptation_eval=adaptation_eval,
                cache_root=cache_root,
            )
        except FloatingPointError as error:
            raise TwinNumericalFailure(branch, str(error)) from error
    candidate = results[TwinBranch.CANDIDATE]
    noop = results[TwinBranch.NOOP_RESOURCE_SHAM]
    frozen_delta: float | None = None
    retention_delta: float | None = None
    maximum_damage: float | None = None
    recovery_auc_delta: float | None = None
    if candidate.frozen_accuracy is not None and noop.frozen_accuracy is not None:
        frozen_delta = candidate.frozen_accuracy - noop.frozen_accuracy
        if candidate.recovery_auc is None or noop.recovery_auc is None:
            raise AssertionError("locked evaluation is missing recovery")
        # Same-family fine-tuning is not retention, lesion damage or recovery.
    metrics = CausalMetrics(
        endpoint_delta=candidate.endpoint - noop.endpoint,
        acquisition_auc_delta=candidate.auc - noop.auc,
        frozen_delta=frozen_delta,
        retention_delta=retention_delta,
        maximum_damage=maximum_damage,
        recovery_auc_delta=recovery_auc_delta,
        active_parameters=verified.cost.resident_parameters,
        forward_macs_per_example=verified.cost.forward_macs_per_example,
        state_bytes_per_example=verified.cost.persistent_state_bytes_per_example,
        adaptation_auc_delta=None
        if candidate.recovery_auc is None
        else candidate.recovery_auc - noop.recovery_auc,
    )
    try:
        descriptor = functional_descriptor(verified, seed=seed + 401, device=device)
    except FloatingPointError as error:
        raise TwinNumericalFailure(TwinBranch.CANDIDATE, str(error)) from error
    return TwinEvaluation(
        verified.program_sha256,
        parent_hash,
        schedule_hash,
        recovery_schedule_hash,
        (branches[0], branches[1]),
        candidate,
        noop,
        metrics,
        descriptor,
        seed,
        tuple(item.manifest() for item in concrete)
        + (() if adaptation_eval is None else (adaptation_eval.manifest(),)),
    )


def batch_schedule(
    length: int, updates: int, batch_size: int, seed: int
) -> tuple[tuple[int, ...], ...]:
    if min(length, updates, batch_size) < 1:
        raise ValueError("schedule dimensions must be positive")
    generator = torch.Generator().manual_seed(seed)
    pool: list[int] = []
    result: list[tuple[int, ...]] = []
    while len(result) < updates:
        if len(pool) < batch_size:
            pool.extend(torch.randperm(length, generator=generator).tolist())
        result.append(tuple(pool[:batch_size]))
        del pool[:batch_size]
    return tuple(result)


def episodic_batch_schedule(
    length: int,
    updates: int,
    batch_size: int,
    seed: int,
) -> tuple[tuple[int, ...], ...]:
    """Put aligned first/second calls in one optimizer update for temporal credit."""

    if length < 2 or length % 2 or updates < 1 or batch_size < 2:
        raise ValueError("episodic schedules require even length and batch size >= 2")
    episodes = length // 2
    episodes_per_batch = max(1, batch_size // 2)
    generator = torch.Generator().manual_seed(seed)
    pool: list[int] = []
    result: list[tuple[int, ...]] = []
    while len(result) < updates:
        if len(pool) < episodes_per_batch:
            pool.extend(torch.randperm(episodes, generator=generator).tolist())
        selected = pool[:episodes_per_batch]
        del pool[:episodes_per_batch]
        first = tuple(2 * item for item in selected)
        second = tuple(2 * item + 1 for item in selected)
        result.append(first + second)
    return tuple(result)


def functional_descriptor(
    verified: VerifiedProgram,
    *,
    seed: int,
    device: torch.device,
) -> FunctionalDescriptor:
    interpreter = ReferenceInterpreter(verified, initialization_seed=seed).to(device).eval()
    generator = torch.Generator().manual_seed(seed + 1)
    base = torch.randn((4, 8, 48), generator=generator).to(device)
    perturbed = base.clone()
    perturbed[:, 0, 0] += 1.0
    with torch.inference_mode():
        first = interpreter(base).output
        second = interpreter(perturbed).output
        delta = (second - first).abs().mean(dim=(0, 2))
    total = float(delta.sum().item())
    distant = 0.0 if total == 0.0 else float(delta[4:].sum().item() / total)
    nonlinear_ops = {"EXP", "LOG_SAFE", "SIGMOID", "TANH", "GELU", "RELU", "MULTIPLY"}
    nonlinear = sum(node.op.value in nonlinear_ops for node in verified.physical_program.nodes)
    state = len(verified.physical_program.states)
    behavior = min(1.0, (nonlinear + 2 * state) / max(1, len(verified.physical_program.nodes)))
    return FunctionalDescriptor(min(1.0, max(0.0, distant)), behavior)


def normalized_auc(curve: Sequence[float]) -> float:
    if len(curve) < 2:
        raise ValueError("AUC requires at least two observations")
    return sum((left + right) * 0.5 for left, right in itertools.pairwise(curve)) / (len(curve) - 1)


def module_sha256(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _run_branch(
    model: _ProgramClassifier | _StaticClassifier,
    branch: TwinBranch,
    train: MechanisticDataset,
    report: MechanisticDataset,
    frozen: MechanisticDataset | None,
    recovery: MechanisticDataset | None,
    schedule: tuple[tuple[int, ...], ...],
    recovery_schedule: tuple[tuple[int, ...], ...],
    *,
    device: torch.device,
    config: TwinConfig,
    adaptation_eval: MechanisticDataset | None = None,
    cache_root: Path | None = None,
) -> BranchResult:
    identity = {
        "revision": "R1.3",
        "branch": branch.value,
        "initial_functional_state": _functional_sha256(model),
        "panels": [
            item.sha256 if item is not None else None
            for item in (train, report, frozen, recovery, adaptation_eval)
        ],
        "schedule": _schedule_sha256(schedule),
        "adaptation_schedule": _schedule_sha256(recovery_schedule),
        "config": asdict(config),
        "device": str(device),
        "structure": None
        if branch is TwinBranch.NOOP_RESOURCE_SHAM
        else model.program.verified.program_sha256
        if isinstance(model, _ProgramClassifier)
        else repr(model.control),
    }
    directory = None if cache_root is None else cache_root / canonical_sha256(identity)
    if directory is not None and (directory / "result.json").exists():
        cached = load_json(directory / "result.json")
        if cached["identity"] != identity:
            raise ValueError("branch cache identity mismatch")
        return BranchResult.from_dict(cached["result"])
    checkpoint = None if directory is None else directory / "training.json"
    curve, writes, examples, state = _train_curve(
        model,
        train,
        report,
        schedule,
        device=device,
        config=config,
        checkpoint=checkpoint,
        evaluation_interval=config.evaluation_interval,
    )
    frozen_accuracy = None if frozen is None else _accuracy(model, frozen, device)
    final_model_sha = _functional_sha256(model)
    recovery_curve = (
        ()
        if recovery is None
        else _run_recovery(
            copy.deepcopy(model),
            recovery,
            recovery_schedule,
            device=device,
            config=config,
            report=adaptation_eval,
            checkpoint=None if directory is None else directory / "adaptation.json",
        )
    )
    result = BranchResult(
        branch,
        tuple(curve),
        frozen_accuracy,
        recovery_curve,
        writes,
        examples,
        _tensor_mapping_sha256(state),
        final_model_sha,
    )
    if directory is not None:
        save_json(
            directory / "result.json",
            {"identity": identity, "result": result.to_dict()},
            exclusive=True,
        )
    return result


def _run_recovery(
    model: _ProgramClassifier | _StaticClassifier,
    recovery: MechanisticDataset,
    schedule: tuple[tuple[int, ...], ...],
    *,
    device: torch.device,
    config: TwinConfig,
    report: MechanisticDataset | None = None,
    checkpoint: Path | None = None,
) -> tuple[float, ...]:
    if report is None or report.sha256 == recovery.sha256:
        raise ValueError("adaptation must use an independent evaluation panel")
    interval = max(1, len(schedule) // 4)
    curve, _, _, _ = _train_curve(
        model,
        recovery,
        report,
        schedule,
        device=device,
        config=config,
        checkpoint=checkpoint,
        evaluation_interval=interval,
    )
    return curve


def _functional_sha256(model) -> str:
    return module_sha256(model.head if model.branch is TwinBranch.NOOP_RESOURCE_SHAM else model)


def _train_curve(
    model, train, report, schedule, *, device, config, checkpoint=None, evaluation_interval=None
):
    """Resume the exact optimizer trajectory, losing at most one checkpoint interval.

    The NOOP optimizer owns only the head. It has no program-dependent state,
    parameter order, norm or weight decay and is safely reusable across candidates.
    """
    interval = config.evaluation_interval if evaluation_interval is None else evaluation_interval
    active = model.head if model.branch is TwinBranch.NOOP_RESOURCE_SHAM else model
    parameters = list(active.parameters())
    optimizer = torch.optim.AdamW(
        parameters, lr=config.learning_rate, weight_decay=config.weight_decay, foreach=False
    )
    start = 0
    state = {}
    writes = examples = 0
    identity = {
        "initial": module_sha256(active),
        "train": train.sha256,
        "report": report.sha256,
        "schedule": _schedule_sha256(schedule),
        "config": asdict(config),
        "interval": interval,
    }
    curve = []
    if checkpoint is not None and checkpoint.exists():
        saved = load_checkpoint(checkpoint, device=device)
        if saved["identity"] != identity:
            raise ValueError("training checkpoint identity mismatch")
        active.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        start, curve, state = saved["update"], saved["curve"], saved["state"]
        writes, examples = saved["writes"], saved["examples"]
        torch.set_rng_state(saved["cpu_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"].cpu(), device)
    else:
        curve = [_accuracy(model, report, device)]
    # One transfer per panel, not a stack of Python examples every optimizer step.
    train.device_tensors(device)
    report.device_tensors(device)
    for update in range(start + 1, len(schedule) + 1):
        indices = schedule[update - 1]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if train.mechanism.episodic:
            first_tokens, first_target, second_tokens, second_target = _episodic_batch(
                train, indices, device
            )
            first_logits, first_state, first_writes = model(first_tokens, {})
            second_logits, next_state, second_writes = model(second_tokens, first_state)
            loss = 0.5 * (
                functional.cross_entropy(first_logits, first_target)
                + functional.cross_entropy(second_logits, second_target)
            )
            observed_writes = first_writes + second_writes
            target_count = first_target.numel() + second_target.numel()
        else:
            tokens, target, _ = _batch(train, indices, device)
            # Non-episodic arena examples are independent/reset on every call.
            logits, next_state, observed_writes = model(tokens, {})
            loss = functional.cross_entropy(logits, target)
            target_count = target.numel()
        torch.autograd.backward(loss)
        try:
            nn.utils.clip_grad_norm_(
                parameters, config.gradient_clip, error_if_nonfinite=True, foreach=False
            )
        except RuntimeError as error:
            if "non-finite" not in str(error):
                raise
            raise FloatingPointError("nonfinite gradient norm") from error
        optimizer.step()
        state = (
            {}
            if train.mechanism.episodic
            else {name: value.detach() for name, value in next_state.items()}
        )
        writes += observed_writes
        examples += int(target_count)
        if update % interval == 0 or update == len(schedule):
            curve.append(_accuracy(model, report, device))
        if checkpoint is not None and (
            update % config.checkpoint_interval == 0 or update == len(schedule)
        ):
            save_checkpoint(
                checkpoint,
                {
                    "identity": identity,
                    "model": active.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "update": update,
                    "curve": curve,
                    "state": state,
                    "writes": writes,
                    "examples": examples,
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                },
            )
    return tuple(curve), writes, examples, state


@torch.inference_mode()
def _accuracy(
    model: _ProgramClassifier | _StaticClassifier,
    dataset: MechanisticDataset,
    device: torch.device,
) -> float:
    model.eval()
    tokens, targets, _ = dataset.device_tensors(device)
    if dataset.mechanism.episodic:
        episodes = len(dataset) // 2
        paired_tokens = tokens.reshape(episodes, 2, 8, 48).to(device)
        paired_targets = targets.reshape(episodes, 2).to(device)
        first_logits, state, _ = model(paired_tokens[:, 0], {})
        second_logits, _, _ = model(paired_tokens[:, 1], state)
        logits = torch.stack((first_logits, second_logits), dim=1)
        return float((logits.argmax(dim=2) == paired_targets).float().mean().item())
    logits, _, _ = model(tokens.to(device), {})
    return float((logits.argmax(dim=1) == targets.to(device)).float().mean().item())


def _batch(
    dataset: MechanisticDataset,
    indices: Sequence[int],
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    selected = torch.tensor(indices, dtype=torch.long, device=device)
    return tuple(value.index_select(0, selected) for value in dataset.device_tensors(device))


def _episodic_batch(
    dataset: MechanisticDataset,
    indices: Sequence[int],
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if len(indices) < 2 or len(indices) % 2:
        raise ValueError("episodic batch must contain aligned first and second calls")
    midpoint = len(indices) // 2
    first_indices = indices[:midpoint]
    second_indices = indices[midpoint:]
    if any(
        second != first + 1 for first, second in zip(first_indices, second_indices, strict=True)
    ):
        raise ValueError("episodic schedule broke first/second alignment")
    if any(first % 2 for first in first_indices):
        raise ValueError("episodic reset metadata is inconsistent")
    first = _batch(dataset, first_indices, device)
    second = _batch(dataset, second_indices, device)
    return first[0], first[1], second[0], second[1]


def _schedule_sha256(schedule: tuple[tuple[int, ...], ...]) -> str:
    payload = ";".join(",".join(str(value) for value in batch) for batch in schedule)
    return hashlib.sha256(payload.encode()).hexdigest()


def _tensor_mapping_sha256(values: Mapping[str, Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(values.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()
