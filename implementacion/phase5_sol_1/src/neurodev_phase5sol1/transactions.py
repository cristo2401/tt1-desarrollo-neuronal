"""Transacciones estructurales exactas para Phase 5-SOL.1."""

from __future__ import annotations

import copy
import hashlib
import math
import random
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field, fields, is_dataclass
from enum import StrEnum
from types import TracebackType
from typing import Any, Literal, Protocol, Self, runtime_checkable

import numpy as np
import torch
from torch import Tensor, nn


class TransactionIntegrityError(RuntimeError):
    """El rollback no pudo reconstruir exactamente el estado anterior."""


@runtime_checkable
class StateDictParticipant(Protocol):
    def state_dict(self) -> Mapping[str, Any]: ...

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> Any: ...


@runtime_checkable
class StructuralParticipant(Protocol):
    """Contrato requerido cuando una accion puede cambiar la topologia."""

    def transaction_snapshot(self) -> Any: ...

    def restore_transaction_snapshot(self, snapshot: Any) -> None: ...


@dataclass(frozen=True, slots=True)
class RNGSnapshot:
    python_state: tuple[Any, ...]
    numpy_algorithm: str
    numpy_keys: Tensor
    numpy_position: int
    numpy_has_gauss: int
    numpy_cached_gaussian: float
    torch_cpu: Tensor
    torch_cuda: tuple[Tensor, ...]


def capture_rng_state() -> RNGSnapshot:
    numpy_state = np.random.get_state()
    cuda_states = (
        tuple(state.detach().clone() for state in torch.cuda.get_rng_state_all())
        if torch.cuda.is_available()
        else ()
    )
    return RNGSnapshot(
        python_state=copy.deepcopy(random.getstate()),
        numpy_algorithm=str(numpy_state[0]),
        numpy_keys=torch.from_numpy(numpy_state[1].copy()),
        numpy_position=int(numpy_state[2]),
        numpy_has_gauss=int(numpy_state[3]),
        numpy_cached_gaussian=float(numpy_state[4]),
        torch_cpu=torch.get_rng_state().detach().clone(),
        torch_cuda=cuda_states,
    )


def restore_rng_state(snapshot: RNGSnapshot) -> None:
    random.setstate(snapshot.python_state)
    np.random.set_state(
        (
            snapshot.numpy_algorithm,
            snapshot.numpy_keys.detach().cpu().numpy().copy(),
            snapshot.numpy_position,
            snapshot.numpy_has_gauss,
            snapshot.numpy_cached_gaussian,
        )
    )
    torch.set_rng_state(snapshot.torch_cpu.detach().cpu())
    if snapshot.torch_cuda:
        if not torch.cuda.is_available():
            raise TransactionIntegrityError(
                "checkpoint contains CUDA RNG state but CUDA is unavailable"
            )
        if len(snapshot.torch_cuda) != torch.cuda.device_count():
            raise TransactionIntegrityError("CUDA device count changed during transaction")
        torch.cuda.set_rng_state_all([state.detach().cpu() for state in snapshot.torch_cuda])


def deep_clone_state(value: Any) -> Any:
    """Clonado recursivo que nunca conserva aliases de tensores mutables."""

    if isinstance(value, Tensor):
        return value.detach().clone()
    if isinstance(value, Mapping):
        return {copy.deepcopy(key): deep_clone_state(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(deep_clone_state(item) for item in value)
    if isinstance(value, list):
        return [deep_clone_state(item) for item in value]
    if isinstance(value, set):
        return {deep_clone_state(item) for item in value}
    return copy.deepcopy(value)


def _update_hash(digest: Any, value: Any) -> None:
    if isinstance(value, Tensor):
        tensor = value.detach().cpu().contiguous()
        digest.update(b"tensor\0")
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(repr(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    elif isinstance(value, Mapping):
        digest.update(b"mapping\0")
        for key in sorted(value, key=lambda item: (type(item).__name__, repr(item))):
            _update_hash(digest, key)
            _update_hash(digest, value[key])
    elif is_dataclass(value) and not isinstance(value, type):
        digest.update(b"dataclass\0")
        digest.update(type(value).__qualname__.encode("utf-8"))
        for item in fields(value):
            digest.update(item.name.encode("utf-8"))
            _update_hash(digest, getattr(value, item.name))
    elif isinstance(value, (tuple, list)):
        digest.update(b"tuple\0" if isinstance(value, tuple) else b"list\0")
        for item in value:
            _update_hash(digest, item)
    elif isinstance(value, (set, frozenset)):
        digest.update(b"set\0")
        for item in sorted(value, key=lambda element: (type(element).__name__, repr(element))):
            _update_hash(digest, item)
    elif isinstance(value, bytes):
        digest.update(b"bytes\0")
        digest.update(value)
    elif isinstance(value, str):
        digest.update(b"str\0")
        digest.update(value.encode("utf-8"))
    elif value is None:
        digest.update(b"none\0")
    elif isinstance(value, bool):
        digest.update(b"bool1" if value else b"bool0")
    elif isinstance(value, int):
        digest.update(b"int\0")
        digest.update(str(value).encode("ascii"))
    elif isinstance(value, float):
        digest.update(b"float\0")
        if not math.isfinite(value):
            digest.update(repr(value).encode("ascii"))
        else:
            digest.update(value.hex().encode("ascii"))
    elif isinstance(value, np.ndarray):
        digest.update(b"ndarray\0")
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(repr(value.shape).encode("ascii"))
        digest.update(value.tobytes())
    else:
        digest.update(type(value).__qualname__.encode("utf-8"))
        digest.update(repr(value).encode("utf-8"))


def state_sha256(value: Any) -> str:
    digest = hashlib.sha256()
    _update_hash(digest, value)
    return digest.hexdigest()


class ParticipantMode(StrEnum):
    STRUCTURAL = "STRUCTURAL"
    OPTIMIZER = "OPTIMIZER"
    STATE_DICT = "STATE_DICT"
    MUTABLE_MAPPING = "MUTABLE_MAPPING"


@dataclass(frozen=True, slots=True)
class ParticipantSnapshot:
    name: str
    mode: ParticipantMode
    state: Any
    sha256: str


@dataclass(frozen=True, slots=True)
class OptimizerTransactionState:
    state_dict: dict[str, Any]
    group_options: tuple[dict[str, Any], ...]
    parameter_groups: tuple[tuple[nn.Parameter, ...], ...]


def _capture_optimizer(optimizer: torch.optim.Optimizer) -> OptimizerTransactionState:
    options: list[dict[str, Any]] = []
    parameters: list[tuple[nn.Parameter, ...]] = []
    for group in optimizer.param_groups:
        options.append(
            {key: deep_clone_state(value) for key, value in group.items() if key != "params"}
        )
        parameters.append(tuple(group["params"]))
    return OptimizerTransactionState(
        state_dict=deep_clone_state(optimizer.state_dict()),
        group_options=tuple(options),
        parameter_groups=tuple(parameters),
    )


def _optimizer_snapshot_hash(snapshot: OptimizerTransactionState) -> str:
    return state_sha256(
        {
            "state_dict": snapshot.state_dict,
            "group_options": snapshot.group_options,
            "parameter_ids": tuple(
                tuple(id(parameter) for parameter in group) for group in snapshot.parameter_groups
            ),
        }
    )


@dataclass(slots=True)
class TransactionTargets:
    """Objetos cuyo estado debe mutar atomica y reversiblemente."""

    model: object
    optimizer: object | None = None
    scheduler: object | None = None
    scaler: object | None = None
    routing: object | None = None
    memory: object | None = None
    controller: object | None = None
    additional: Mapping[str, object] = field(default_factory=dict)
    generators: Mapping[str, torch.Generator] = field(default_factory=dict)

    def named_participants(self) -> tuple[tuple[str, object], ...]:
        ordered: list[tuple[str, object]] = [("model", self.model)]
        for name, participant in (
            ("routing", self.routing),
            ("memory", self.memory),
            ("controller", self.controller),
            ("optimizer", self.optimizer),
            ("scheduler", self.scheduler),
            ("scaler", self.scaler),
        ):
            if participant is not None:
                ordered.append((name, participant))
        ordered.extend(sorted(self.additional.items()))
        identities = [id(participant) for _, participant in ordered]
        if len(identities) != len(set(identities)):
            raise ValueError("a transaction participant cannot be registered twice")
        if len(self.generators) != len(set(self.generators)):
            raise ValueError("transaction generator names must be unique")
        return tuple(ordered)


@dataclass(frozen=True, slots=True)
class TransactionSnapshot:
    participants: tuple[ParticipantSnapshot, ...]
    rng: RNGSnapshot
    generator_states: dict[str, Tensor]
    aggregate_sha256: str


@dataclass(frozen=True, slots=True)
class TransactionEvent:
    event: str
    before_sha256: str
    after_sha256: str
    exact: bool
    reason: str


def _capture_participant(name: str, participant: object) -> ParticipantSnapshot:
    if isinstance(participant, StructuralParticipant):
        mode = ParticipantMode.STRUCTURAL
        state = deep_clone_state(participant.transaction_snapshot())
        digest = state_sha256(state)
    elif isinstance(participant, torch.optim.Optimizer):
        mode = ParticipantMode.OPTIMIZER
        state = _capture_optimizer(participant)
        digest = _optimizer_snapshot_hash(state)
    elif isinstance(participant, StateDictParticipant):
        mode = ParticipantMode.STATE_DICT
        state = deep_clone_state(participant.state_dict())
        digest = state_sha256(state)
    elif isinstance(participant, MutableMapping):
        mode = ParticipantMode.MUTABLE_MAPPING
        state = deep_clone_state(participant)
        digest = state_sha256(state)
    else:
        raise TypeError(
            f"transaction participant {name} must expose a state or structural protocol"
        )
    return ParticipantSnapshot(name, mode, state, digest)


def _restore_participant(snapshot: ParticipantSnapshot, participant: object) -> None:
    if snapshot.mode is ParticipantMode.STRUCTURAL:
        state = deep_clone_state(snapshot.state)
        if not isinstance(participant, StructuralParticipant):
            raise TransactionIntegrityError(
                f"participant {snapshot.name} lost its structural protocol"
            )
        participant.restore_transaction_snapshot(state)
    elif snapshot.mode is ParticipantMode.OPTIMIZER:
        if not isinstance(participant, torch.optim.Optimizer) or not isinstance(
            snapshot.state, OptimizerTransactionState
        ):
            raise TransactionIntegrityError(
                f"participant {snapshot.name} lost its optimizer protocol"
            )
        participant.param_groups.clear()
        participant.state.clear()
        for options, parameters in zip(
            snapshot.state.group_options,
            snapshot.state.parameter_groups,
            strict=True,
        ):
            group = deep_clone_state(options)
            group["params"] = list(parameters)
            participant.add_param_group(group)
        participant.load_state_dict(deep_clone_state(snapshot.state.state_dict))
    elif snapshot.mode is ParticipantMode.STATE_DICT:
        state = deep_clone_state(snapshot.state)
        if not isinstance(participant, StateDictParticipant):
            raise TransactionIntegrityError(
                f"participant {snapshot.name} lost its state_dict protocol"
            )
        if isinstance(participant, nn.Module):
            participant.load_state_dict(state, strict=True)
        else:
            participant.load_state_dict(state)
    elif snapshot.mode is ParticipantMode.MUTABLE_MAPPING:
        state = deep_clone_state(snapshot.state)
        if not isinstance(participant, MutableMapping):
            raise TransactionIntegrityError(
                f"participant {snapshot.name} is no longer a mutable mapping"
            )
        participant.clear()
        participant.update(state)
    else:  # pragma: no cover - enum exhaustiveness guard
        raise TransactionIntegrityError("unknown transaction participant mode")


def _current_participant_hash(snapshot: ParticipantSnapshot, participant: object) -> str:
    if snapshot.mode is ParticipantMode.STRUCTURAL:
        if not isinstance(participant, StructuralParticipant):
            return "INVALID"
        state = participant.transaction_snapshot()
    elif snapshot.mode is ParticipantMode.OPTIMIZER:
        if not isinstance(participant, torch.optim.Optimizer):
            return "INVALID"
        return _optimizer_snapshot_hash(_capture_optimizer(participant))
    elif snapshot.mode is ParticipantMode.STATE_DICT:
        if not isinstance(participant, StateDictParticipant):
            return "INVALID"
        state = participant.state_dict()
    else:
        state = participant
    return state_sha256(state)


def _aggregate_hash(
    participant_hashes: Mapping[str, str],
    rng: RNGSnapshot,
    generators: Mapping[str, Tensor],
) -> str:
    return state_sha256(
        {
            "participants": dict(sorted(participant_hashes.items())),
            "rng": rng,
            "generators": dict(sorted(generators.items())),
        }
    )


class StructuralTransaction:
    """Context manager: sin commit explicito, restaura todo exactamente."""

    def __init__(self, targets: TransactionTargets) -> None:
        self.targets = targets
        self.snapshot: TransactionSnapshot | None = None
        self.committed = False
        self.closed = False
        self.audit: list[TransactionEvent] = []

    def begin(self) -> TransactionSnapshot:
        if self.snapshot is not None:
            raise RuntimeError("transaction already started")
        participants = tuple(
            _capture_participant(name, participant)
            for name, participant in self.targets.named_participants()
        )
        rng = capture_rng_state()
        generators = {
            name: generator.get_state().detach().clone()
            for name, generator in sorted(self.targets.generators.items())
        }
        aggregate = _aggregate_hash(
            {item.name: item.sha256 for item in participants}, rng, generators
        )
        self.snapshot = TransactionSnapshot(participants, rng, generators, aggregate)
        return self.snapshot

    def __enter__(self) -> Self:
        self.begin()
        return self

    def _participants_by_name(self) -> dict[str, object]:
        return dict(self.targets.named_participants())

    def current_sha256(self) -> str:
        if self.snapshot is None:
            raise RuntimeError("transaction has not started")
        participants = self._participants_by_name()
        hashes = {
            item.name: _current_participant_hash(item, participants[item.name])
            for item in self.snapshot.participants
        }
        rng = capture_rng_state()
        generators = {
            name: generator.get_state().detach().clone()
            for name, generator in sorted(self.targets.generators.items())
        }
        return _aggregate_hash(hashes, rng, generators)

    def commit(self, *, reason: str = "accepted") -> TransactionEvent:
        if self.snapshot is None or self.closed:
            raise RuntimeError("transaction is not active")
        after = self.current_sha256()
        event = TransactionEvent(
            event="COMMIT",
            before_sha256=self.snapshot.aggregate_sha256,
            after_sha256=after,
            exact=True,
            reason=reason,
        )
        self.audit.append(event)
        self.committed = True
        self.closed = True
        return event

    def rollback(self, *, reason: str = "rejected") -> TransactionEvent:
        if self.snapshot is None or self.closed:
            raise RuntimeError("transaction is not active")
        participants = self._participants_by_name()
        # La topologia/modelo debe restaurarse antes del optimizer que referencia sus params.
        for item in self.snapshot.participants:
            _restore_participant(item, participants[item.name])
        for name, state in self.snapshot.generator_states.items():
            self.targets.generators[name].set_state(state.detach().cpu())
        restore_rng_state(self.snapshot.rng)

        participant_hashes = {
            item.name: _current_participant_hash(item, participants[item.name])
            for item in self.snapshot.participants
        }
        current_rng = capture_rng_state()
        current_generators = {
            name: generator.get_state().detach().clone()
            for name, generator in sorted(self.targets.generators.items())
        }
        after = _aggregate_hash(participant_hashes, current_rng, current_generators)
        exact = after == self.snapshot.aggregate_sha256 and all(
            participant_hashes[item.name] == item.sha256 for item in self.snapshot.participants
        )
        event = TransactionEvent(
            event="ROLLBACK",
            before_sha256=self.snapshot.aggregate_sha256,
            after_sha256=after,
            exact=exact,
            reason=reason,
        )
        self.audit.append(event)
        self.closed = True
        if not exact:
            raise TransactionIntegrityError(
                "transaction rollback did not reproduce the original state"
            )
        return event

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        del exception, traceback
        if not self.closed:
            reason = "exception" if exception_type is not None else "implicit_rejection"
            self.rollback(reason=reason)
        return False
