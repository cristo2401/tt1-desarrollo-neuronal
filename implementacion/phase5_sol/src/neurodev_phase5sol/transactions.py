"""Engine transaccional aislado para discovery de reciclaje estructural SOL."""

from __future__ import annotations

import hashlib
import math
import pickle
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from neurodev_phase5sol.bank import BankTransitionError, FixedSlotBank, SlotOwnership
from neurodev_phase5sol.checkpoint import capture_rng_state, model_state_sha256, restore_rng_state
from neurodev_phase5sol.io import canonical_json_sha256


class StructuralAction(StrEnum):
    NOOP = "NOOP"
    BIRTH = "BIRTH"
    DORMANT = "DORMANT"
    REACTIVATE = "REACTIVATE"
    MERGE = "MERGE"
    RECYCLE_SLOT = "RECYCLE_SLOT"
    PRUNE = "PRUNE"


@dataclass(frozen=True, slots=True)
class TransactionRequest:
    action: StructuralAction
    slot: int | None = None
    target_slot: int | None = None
    payload: Tensor | None = None
    owner: SlotOwnership | None = None
    reason: str = "UNSPECIFIED_DISCOVERY_REQUEST"

    def __post_init__(self) -> None:
        if not self.reason:
            raise ValueError("transaction reason cannot be empty")
        if self.action is StructuralAction.NOOP:
            if any(
                value is not None
                for value in (self.slot, self.target_slot, self.payload, self.owner)
            ):
                raise ValueError("NOOP cannot carry a slot, payload or owner")
            return
        if self.slot is None:
            raise ValueError(f"{self.action.value} requires a slot")
        if self.action is StructuralAction.MERGE:
            if self.target_slot is None:
                raise ValueError("MERGE requires target_slot")
        elif self.target_slot is not None:
            raise ValueError(f"{self.action.value} cannot carry target_slot")
        needs_payload = self.action in (StructuralAction.BIRTH, StructuralAction.RECYCLE_SLOT)
        if needs_payload != (self.payload is not None and self.owner is not None):
            raise ValueError(f"{self.action.value} payload and owner contract is invalid")
        if (
            not needs_payload
            and (self.payload is not None or self.owner is not None)
            and (self.action is not StructuralAction.REACTIVATE or self.payload is not None)
        ):
            raise ValueError(f"{self.action.value} cannot carry payload/owner")


@dataclass(frozen=True, slots=True)
class ShadowValidation:
    accepted: bool
    max_abs_logit_delta: float | None
    damage: float | None
    reason: str


class ShadowValidator:
    """Sonda factual pareada; no entrena ni aproxima un contrafactual causal."""

    def __init__(
        self,
        probe: Callable[[], Tensor],
        *,
        maximum_logit_delta: float = 1e-5,
        maximum_damage: float = 0.01,
        damage_fn: Callable[[Tensor, Tensor], float | Tensor] | None = None,
    ) -> None:
        if not math.isfinite(maximum_logit_delta) or maximum_logit_delta < 0.0:
            raise ValueError("maximum_logit_delta must be finite and non-negative")
        if not math.isfinite(maximum_damage) or maximum_damage < 0.0:
            raise ValueError("maximum_damage must be finite and non-negative")
        self.probe = probe
        self.maximum_logit_delta = float(maximum_logit_delta)
        self.maximum_damage = float(maximum_damage)
        self.damage_fn = damage_fn

    def capture(self) -> Tensor:
        logits = self.probe()
        if not isinstance(logits, Tensor):
            raise TypeError("shadow probe must return a Tensor")
        return logits.detach().clone()

    def evaluate(self, before: Tensor, after: Tensor) -> ShadowValidation:
        if before.shape != after.shape:
            return ShadowValidation(False, None, None, "LOGIT_SHAPE_CHANGED")
        if not bool(torch.isfinite(before).all()) or not bool(torch.isfinite(after).all()):
            return ShadowValidation(False, None, None, "NON_FINITE_LOGITS")
        difference = (after - before).abs()
        max_delta = float(difference.max().item()) if difference.numel() else 0.0
        if self.damage_fn is None:
            damage = float(difference.mean().item()) if difference.numel() else 0.0
        else:
            raw_damage = self.damage_fn(before, after)
            damage = float(raw_damage.item()) if isinstance(raw_damage, Tensor) else float(raw_damage)
        if not math.isfinite(damage) or damage < 0.0:
            return ShadowValidation(False, max_delta, None, "INVALID_DAMAGE")
        if max_delta > self.maximum_logit_delta:
            return ShadowValidation(False, max_delta, damage, "LOGIT_DELTA_EXCEEDED")
        if damage > self.maximum_damage:
            return ShadowValidation(False, max_delta, damage, "DAMAGE_EXCEEDED")
        return ShadowValidation(True, max_delta, damage, "WITHIN_TOLERANCE")


@dataclass(frozen=True, slots=True)
class TransactionAudit:
    sequence: int
    action: str
    requested_reason: str
    accepted: bool
    decision_reason: str
    slot: int | None
    target_slot: int | None
    max_abs_logit_delta: float | None
    damage: float | None
    optimizer_migration: str
    before_state_hash: str
    after_state_hash: str
    before_metadata_hash: str
    after_metadata_hash: str
    rollback_verified: bool
    audit_hash: str

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "phase5-sol-transaction-audit-v1",
            "sequence": self.sequence,
            "action": self.action,
            "requested_reason": self.requested_reason,
            "accepted": self.accepted,
            "decision_reason": self.decision_reason,
            "slot": self.slot,
            "target_slot": self.target_slot,
            "max_abs_logit_delta": self.max_abs_logit_delta,
            "damage": self.damage,
            "optimizer_migration": self.optimizer_migration,
            "before_state_hash": self.before_state_hash,
            "after_state_hash": self.after_state_hash,
            "before_metadata_hash": self.before_metadata_hash,
            "after_metadata_hash": self.after_metadata_hash,
            "rollback_verified": self.rollback_verified,
            "audit_hash": self.audit_hash,
        }


@dataclass(slots=True)
class _TransactionSnapshot:
    model_state: dict[str, Tensor]
    bank_state: dict[str, Tensor]
    bank_metadata: dict[str, object]
    optimizer_state: dict[str, Any] | None
    rng_state: dict[str, Any]


class TransactionEngine:
    """Aplica, valida y acepta o revierte una transacción de forma atómica."""

    def __init__(
        self,
        model: nn.Module,
        bank: FixedSlotBank,
        *,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        self.model = model
        self.bank = bank
        self.optimizer = optimizer
        self._audits: list[TransactionAudit] = []

    @property
    def audits(self) -> tuple[TransactionAudit, ...]:
        return tuple(self._audits)

    def attempt(
        self,
        request: TransactionRequest,
        validator: ShadowValidator,
    ) -> TransactionAudit:
        snapshot = self._take_snapshot()
        before_hash = self._state_hash()
        before_metadata_hash = self.bank.metadata_sha256()
        if (
            not self.model.training
            or not self.bank.training
            or torch.is_inference_mode_enabled()
        ):
            return self._record_audit(
                request=request,
                accepted=False,
                decision_reason="MUTATION_FORBIDDEN_IN_EVAL_OR_INFERENCE",
                validation=None,
                optimizer_migration="N/A_MUTATION_FORBIDDEN",
                before_hash=before_hash,
                before_metadata_hash=before_metadata_hash,
                rollback_verified=True,
            )

        optimizer_migration = "N/A_NO_STORAGE_CHANGE"
        try:
            baseline = self._side_effect_free_probe(validator)
            with torch.no_grad():
                touched_slots = self._apply(request)
                optimizer_migration = self._migrate_optimizer(touched_slots)
            candidate = self._side_effect_free_probe(validator)
            validation = self._evaluate_without_rng_side_effects(
                validator, baseline, candidate
            )
            if validation.accepted:
                return self._record_audit(
                    request=request,
                    accepted=True,
                    decision_reason="ACCEPTED_WITHIN_SHADOW_TOLERANCES",
                    validation=validation,
                    optimizer_migration=optimizer_migration,
                    before_hash=before_hash,
                    before_metadata_hash=before_metadata_hash,
                    rollback_verified=False,
                )
            self._restore_snapshot(snapshot)
            rollback_verified = self._state_hash() == before_hash
            if not rollback_verified:
                raise RuntimeError("transaction rollback did not restore exact state")
            return self._record_audit(
                request=request,
                accepted=False,
                decision_reason=f"SHADOW_REJECTED:{validation.reason}",
                validation=validation,
                optimizer_migration=optimizer_migration,
                before_hash=before_hash,
                before_metadata_hash=before_metadata_hash,
                rollback_verified=True,
            )
        except Exception as error:
            self._restore_snapshot(snapshot)
            rollback_verified = self._state_hash() == before_hash
            if not rollback_verified:
                raise RuntimeError("transaction exception rollback was not exact") from error
            return self._record_audit(
                request=request,
                accepted=False,
                decision_reason=f"PRECONDITION_OR_ENGINE_ERROR:{type(error).__name__}:{error}",
                validation=None,
                optimizer_migration=optimizer_migration,
                before_hash=before_hash,
                before_metadata_hash=before_metadata_hash,
                rollback_verified=True,
            )

    def _apply(self, request: TransactionRequest) -> tuple[int, ...]:
        if request.action is StructuralAction.NOOP:
            return ()
        slot = _require_request_slot(request)
        if request.action is StructuralAction.BIRTH:
            return self.bank.birth(slot, _require_payload(request), _require_owner(request))
        if request.action is StructuralAction.DORMANT:
            return self.bank.dormant(slot)
        if request.action is StructuralAction.REACTIVATE:
            return self.bank.reactivate(slot, request.owner)
        if request.action is StructuralAction.MERGE:
            if request.target_slot is None:
                raise AssertionError("validated MERGE request lost target_slot")
            return self.bank.merge(slot, request.target_slot)
        if request.action is StructuralAction.RECYCLE_SLOT:
            return self.bank.recycle_slot(
                slot, _require_payload(request), _require_owner(request)
            )
        if request.action is StructuralAction.PRUNE:
            return self.bank.prune(slot)
        raise AssertionError(f"unhandled structural action {request.action}")

    def _migrate_optimizer(self, touched_slots: tuple[int, ...]) -> str:
        if not touched_slots:
            return "N/A_NO_STORAGE_CHANGE"
        if not isinstance(self.bank.storage, nn.Parameter):
            return "N/A_BUFFER_STORAGE"
        if self.optimizer is None:
            raise BankTransitionError("trainable slot storage requires an AdamW optimizer")
        if not isinstance(self.optimizer, torch.optim.AdamW):
            raise BankTransitionError("trainable slot storage migration supports AdamW only")
        parameter = self.bank.storage
        parameters = [
            item
            for group in self.optimizer.param_groups
            for item in cast(list[nn.Parameter], group["params"])
        ]
        if not any(item is parameter for item in parameters):
            raise BankTransitionError("bank storage Parameter is absent from AdamW")
        state = self.optimizer.state.get(parameter)
        if state is not None:
            for value in state.values():
                if isinstance(value, Tensor) and value.shape == parameter.shape:
                    for index in touched_slots:
                        value[index].zero_()
        if parameter.grad is not None:
            for index in touched_slots:
                parameter.grad[index].zero_()
        indices = ",".join(str(index) for index in touched_slots)
        suffix = "NO_STATE" if state is None else "MOMENTS_ZEROED"
        return f"ADAMW_SLICE_CLEARED[{indices}]:{suffix}"

    def _side_effect_free_probe(self, validator: ShadowValidator) -> Tensor:
        model_state = _clone_module_state(self.model)
        bank_state = _clone_module_state(self.bank)
        metadata = deepcopy(self.bank.metadata_state())
        state_hash = self._state_hash_without_rng()
        rng_state = capture_rng_state()
        training_flags = _capture_training_flags(self.model, self.bank)
        try:
            _set_eval_flags(self.model, self.bank)
            with torch.inference_mode():
                result = validator.capture()
        finally:
            _restore_training_flags(training_flags)
            restore_rng_state(rng_state)
        if self._state_hash_without_rng() != state_hash:
            self.model.load_state_dict(model_state)
            self.bank.load_state_dict(bank_state)
            self.bank.load_metadata_state(metadata)
            raise BankTransitionError("shadow probe attempted to mutate model or bank state")
        return result

    @staticmethod
    def _evaluate_without_rng_side_effects(
        validator: ShadowValidator,
        before: Tensor,
        after: Tensor,
    ) -> ShadowValidation:
        rng_state = capture_rng_state()
        try:
            return validator.evaluate(before, after)
        finally:
            restore_rng_state(rng_state)

    def _take_snapshot(self) -> _TransactionSnapshot:
        optimizer_state = (
            None if self.optimizer is None else deepcopy(self.optimizer.state_dict())
        )
        return _TransactionSnapshot(
            model_state=_clone_module_state(self.model),
            bank_state=_clone_module_state(self.bank),
            bank_metadata=deepcopy(self.bank.metadata_state()),
            optimizer_state=optimizer_state,
            rng_state=deepcopy(capture_rng_state()),
        )

    def _restore_snapshot(self, snapshot: _TransactionSnapshot) -> None:
        self.model.load_state_dict(snapshot.model_state)
        self.bank.load_state_dict(snapshot.bank_state)
        self.bank.load_metadata_state(snapshot.bank_metadata)
        if self.optimizer is not None and snapshot.optimizer_state is not None:
            self.optimizer.load_state_dict(deepcopy(snapshot.optimizer_state))
        restore_rng_state(snapshot.rng_state)

    def _state_hash_without_rng(self) -> str:
        payload = {
            "model": model_state_sha256(self.model),
            "bank": model_state_sha256(self.bank),
            "metadata": self.bank.metadata_sha256(),
            "optimizer": (
                "N/A"
                if self.optimizer is None
                else _object_sha256(self.optimizer.state_dict())
            ),
        }
        return canonical_json_sha256(payload)

    def _state_hash(self) -> str:
        return canonical_json_sha256(
            {
                "state": self._state_hash_without_rng(),
                "rng": _object_sha256(capture_rng_state()),
            }
        )

    def _record_audit(
        self,
        *,
        request: TransactionRequest,
        accepted: bool,
        decision_reason: str,
        validation: ShadowValidation | None,
        optimizer_migration: str,
        before_hash: str,
        before_metadata_hash: str,
        rollback_verified: bool,
    ) -> TransactionAudit:
        payload: dict[str, object] = {
            "schema": "phase5-sol-transaction-audit-v1",
            "sequence": len(self._audits),
            "action": request.action.value,
            "requested_reason": request.reason,
            "accepted": accepted,
            "decision_reason": decision_reason,
            "slot": request.slot,
            "target_slot": request.target_slot,
            "max_abs_logit_delta": (
                None if validation is None else validation.max_abs_logit_delta
            ),
            "damage": None if validation is None else validation.damage,
            "optimizer_migration": optimizer_migration,
            "before_state_hash": before_hash,
            "after_state_hash": self._state_hash(),
            "before_metadata_hash": before_metadata_hash,
            "after_metadata_hash": self.bank.metadata_sha256(),
            "rollback_verified": rollback_verified,
        }
        audit_hash = canonical_json_sha256(payload)
        audit = TransactionAudit(
            sequence=cast(int, payload["sequence"]),
            action=cast(str, payload["action"]),
            requested_reason=cast(str, payload["requested_reason"]),
            accepted=cast(bool, payload["accepted"]),
            decision_reason=cast(str, payload["decision_reason"]),
            slot=cast(int | None, payload["slot"]),
            target_slot=cast(int | None, payload["target_slot"]),
            max_abs_logit_delta=cast(float | None, payload["max_abs_logit_delta"]),
            damage=cast(float | None, payload["damage"]),
            optimizer_migration=cast(str, payload["optimizer_migration"]),
            before_state_hash=cast(str, payload["before_state_hash"]),
            after_state_hash=cast(str, payload["after_state_hash"]),
            before_metadata_hash=cast(str, payload["before_metadata_hash"]),
            after_metadata_hash=cast(str, payload["after_metadata_hash"]),
            rollback_verified=cast(bool, payload["rollback_verified"]),
            audit_hash=audit_hash,
        )
        self._audits.append(audit)
        return audit


def _clone_module_state(module: nn.Module) -> dict[str, Tensor]:
    return {name: value.detach().clone() for name, value in module.state_dict().items()}


def _capture_training_flags(
    model: nn.Module, bank: FixedSlotBank
) -> tuple[tuple[nn.Module, bool], ...]:
    modules = list(model.modules())
    if not any(module is bank for module in modules):
        modules.extend(bank.modules())
    unique: dict[int, nn.Module] = {id(module): module for module in modules}
    return tuple((module, module.training) for module in unique.values())


def _set_eval_flags(model: nn.Module, bank: FixedSlotBank) -> None:
    for module, _ in _capture_training_flags(model, bank):
        module.training = False


def _restore_training_flags(flags: tuple[tuple[nn.Module, bool], ...]) -> None:
    for module, training in flags:
        module.training = training


def _object_sha256(value: object) -> str:
    """Hash interno exacto para snapshots con tensors y estados RNG."""

    digest = hashlib.sha256()

    def update(item: object) -> None:
        if isinstance(item, Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(b"tensor")
            digest.update(str(tensor.dtype).encode("ascii"))
            digest.update(str(tuple(tensor.shape)).encode("ascii"))
            digest.update(tensor.numpy().tobytes())
        elif isinstance(item, np.ndarray):
            array = cast(NDArray[Any], item)
            digest.update(b"ndarray")
            digest.update(str(array.dtype).encode("ascii"))
            digest.update(str(array.shape).encode("ascii"))
            digest.update(array.tobytes())
        elif isinstance(item, Mapping):
            digest.update(b"mapping")
            for key in sorted(item, key=lambda candidate: repr(candidate)):
                update(key)
                update(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(type(item).__name__.encode("ascii"))
            for child in item:
                update(child)
        elif isinstance(item, (str, int, float, bool, bytes, type(None))):
            digest.update(pickle.dumps(item, protocol=5))
        else:
            digest.update(pickle.dumps(item, protocol=5))

    update(value)
    return digest.hexdigest()


def _require_request_slot(request: TransactionRequest) -> int:
    if request.slot is None:
        raise AssertionError("validated request lost its slot")
    return request.slot


def _require_payload(request: TransactionRequest) -> Tensor:
    if request.payload is None:
        raise AssertionError("validated request lost its payload")
    return request.payload


def _require_owner(request: TransactionRequest) -> SlotOwnership:
    if request.owner is None:
        raise AssertionError("validated request lost its owner")
    return request.owner
