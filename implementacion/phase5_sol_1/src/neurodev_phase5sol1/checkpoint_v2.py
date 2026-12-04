"""Checkpoint v2 completo y verificable para Phase 5-SOL.1."""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor, nn

from neurodev_phase5sol1.transactions import (
    RNGSnapshot,
    StateDictParticipant,
    capture_rng_state,
    deep_clone_state,
    restore_rng_state,
    state_sha256,
)

CHECKPOINT_SCHEMA = "phase5-sol.1-checkpoint-v2"


class CheckpointIntegrityError(RuntimeError):
    """El checkpoint no satisface schema, hashes o restauracion exacta."""


@dataclass(slots=True)
class CheckpointV2Targets:
    """Estado cientifico completo requerido para reanudar una vida."""

    model: object
    controller: object
    curriculum: object
    bank: object
    optimizer: object | None = None
    scheduler: object | None = None
    scaler: object | None = None
    additional: Mapping[str, object] = field(default_factory=dict)
    dataloader_generators: Mapping[str, torch.Generator] = field(default_factory=dict)

    def named_components(self) -> tuple[tuple[str, object], ...]:
        components: list[tuple[str, object]] = [
            ("model", self.model),
            ("controller", self.controller),
            ("curriculum", self.curriculum),
            ("bank", self.bank),
        ]
        for name, component in (
            ("optimizer", self.optimizer),
            ("scheduler", self.scheduler),
            ("scaler", self.scaler),
        ):
            if component is not None:
                components.append((name, component))
        reserved = {name for name, _ in components}
        overlap = reserved & set(self.additional)
        if overlap:
            raise ValueError(f"additional checkpoint component names are reserved: {overlap}")
        components.extend(sorted(self.additional.items()))
        identities = [id(component) for _, component in components]
        if len(identities) != len(set(identities)):
            raise ValueError("a checkpoint component cannot be registered twice")
        if not self.dataloader_generators:
            raise ValueError("checkpoint v2 requires at least one DataLoader generator")
        return tuple(components)


@dataclass(frozen=True, slots=True)
class CheckpointWriteReport:
    path: Path
    file_sha256: str
    payload_sha256: str
    upstream_aggregate_sha256: str
    component_sha256: dict[str, str]


@dataclass(frozen=True, slots=True)
class CheckpointLoadReport:
    path: Path
    file_sha256: str
    payload_sha256: str
    upstream_aggregate_sha256: str
    component_sha256: dict[str, str]
    step: int
    audit: tuple[dict[str, Any], ...]
    metadata: dict[str, Any]
    exact_restore: bool


def _validate_sha256(value: str, name: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


def _validate_upstream_hashes(upstream_hashes: Mapping[str, str]) -> dict[str, str]:
    if not upstream_hashes:
        raise ValueError("checkpoint v2 requires upstream hashes")
    validated: dict[str, str] = {}
    for name, value in sorted(upstream_hashes.items()):
        if not name or name.startswith("_"):
            raise ValueError("upstream hash names must be explicit public identifiers")
        _validate_sha256(value, f"upstream hash {name}")
        validated[name] = value
    return validated


def _rng_to_payload(snapshot: RNGSnapshot) -> dict[str, Any]:
    return {
        "python_state": deep_clone_state(snapshot.python_state),
        "numpy_algorithm": snapshot.numpy_algorithm,
        "numpy_keys": snapshot.numpy_keys.detach().clone(),
        "numpy_position": snapshot.numpy_position,
        "numpy_has_gauss": snapshot.numpy_has_gauss,
        "numpy_cached_gaussian": snapshot.numpy_cached_gaussian,
        "torch_cpu": snapshot.torch_cpu.detach().clone(),
        "torch_cuda": [state.detach().clone() for state in snapshot.torch_cuda],
    }


def _rng_from_payload(payload: Mapping[str, Any]) -> RNGSnapshot:
    return RNGSnapshot(
        python_state=cast(tuple[Any, ...], deep_clone_state(payload["python_state"])),
        numpy_algorithm=str(payload["numpy_algorithm"]),
        numpy_keys=cast(Tensor, payload["numpy_keys"]).detach().clone(),
        numpy_position=int(payload["numpy_position"]),
        numpy_has_gauss=int(payload["numpy_has_gauss"]),
        numpy_cached_gaussian=float(payload["numpy_cached_gaussian"]),
        torch_cpu=cast(Tensor, payload["torch_cpu"]).detach().clone(),
        torch_cuda=tuple(
            state.detach().clone() for state in cast(Sequence[Tensor], payload["torch_cuda"])
        ),
    )


def _component_state(component: object) -> Any:
    if isinstance(component, StateDictParticipant):
        return deep_clone_state(component.state_dict())
    if isinstance(component, Mapping):
        return deep_clone_state(component)
    raise TypeError("checkpoint components must expose state_dict or be mappings")


def _restore_component(component: object, state: Any) -> None:
    cloned = deep_clone_state(state)
    if isinstance(component, StateDictParticipant):
        if isinstance(component, nn.Module):
            component.load_state_dict(cloned, strict=True)
        else:
            component.load_state_dict(cloned)
        return
    if isinstance(component, MutableMapping):
        component.clear()
        component.update(cloned)
        return
    raise CheckpointIntegrityError("target component cannot restore the checkpoint state")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        torch.save(dict(payload), temporary_path)
        with temporary_path.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def save_checkpoint_v2(
    path: Path,
    targets: CheckpointV2Targets,
    *,
    step: int,
    audit: Sequence[Mapping[str, Any]],
    upstream_hashes: Mapping[str, str],
    metadata: Mapping[str, Any] | None = None,
) -> CheckpointWriteReport:
    """Guarda de forma atomica todos los estados que afectan reanudacion."""

    if step < 0:
        raise ValueError("checkpoint step cannot be negative")
    upstream = _validate_upstream_hashes(upstream_hashes)
    named_components = targets.named_components()
    components = {name: _component_state(component) for name, component in named_components}
    component_hashes = {name: state_sha256(state) for name, state in components.items()}
    generator_states = {
        name: generator.get_state().detach().clone()
        for name, generator in sorted(targets.dataloader_generators.items())
    }
    upstream_aggregate = state_sha256(upstream)
    payload_without_hash: dict[str, Any] = {
        "schema": CHECKPOINT_SCHEMA,
        "step": step,
        "components": components,
        "component_sha256": component_hashes,
        "dataloader_generators": generator_states,
        "rng": _rng_to_payload(capture_rng_state()),
        "curriculum_present": "curriculum" in components,
        "bank_present": "bank" in components,
        "controller_present": "controller" in components,
        "audit": [deep_clone_state(dict(item)) for item in audit],
        "upstream_hashes": upstream,
        "upstream_aggregate_sha256": upstream_aggregate,
        "metadata": deep_clone_state(dict(metadata or {})),
    }
    payload_hash = state_sha256(payload_without_hash)
    envelope = dict(payload_without_hash)
    envelope["payload_sha256"] = payload_hash
    _atomic_torch_save(envelope, path)
    return CheckpointWriteReport(
        path=path.resolve(),
        file_sha256=_file_sha256(path),
        payload_sha256=payload_hash,
        upstream_aggregate_sha256=upstream_aggregate,
        component_sha256=component_hashes,
    )


def load_checkpoint_v2(
    path: Path,
    targets: CheckpointV2Targets,
    *,
    expected_upstream_hashes: Mapping[str, str],
) -> CheckpointLoadReport:
    """Verifica antes de mutar y luego prueba que la restauracion fue exacta."""

    raw = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict) or raw.get("schema") != CHECKPOINT_SCHEMA:
        raise CheckpointIntegrityError("unsupported checkpoint v2 schema")
    payload = cast(dict[str, Any], raw)
    stored_payload_hash = str(payload.get("payload_sha256", ""))
    _validate_sha256(stored_payload_hash, "payload_sha256")
    payload_without_hash = {key: value for key, value in payload.items() if key != "payload_sha256"}
    actual_payload_hash = state_sha256(payload_without_hash)
    if actual_payload_hash != stored_payload_hash:
        raise CheckpointIntegrityError("checkpoint payload hash mismatch")

    expected_upstream = _validate_upstream_hashes(expected_upstream_hashes)
    stored_upstream = cast(dict[str, str], payload["upstream_hashes"])
    if stored_upstream != expected_upstream:
        raise CheckpointIntegrityError("checkpoint upstream hashes do not match")
    upstream_aggregate = str(payload["upstream_aggregate_sha256"])
    if upstream_aggregate != state_sha256(stored_upstream):
        raise CheckpointIntegrityError("checkpoint upstream aggregate hash mismatch")

    named_components = dict(targets.named_components())
    stored_components = cast(dict[str, Any], payload["components"])
    if set(stored_components) != set(named_components):
        raise CheckpointIntegrityError("checkpoint component set does not match targets")
    stored_component_hashes = cast(dict[str, str], payload["component_sha256"])
    calculated_component_hashes = {
        name: state_sha256(state) for name, state in stored_components.items()
    }
    if calculated_component_hashes != stored_component_hashes:
        raise CheckpointIntegrityError("checkpoint component hash mismatch")

    stored_generators = cast(dict[str, Tensor], payload["dataloader_generators"])
    if set(stored_generators) != set(targets.dataloader_generators):
        raise CheckpointIntegrityError("DataLoader generator set does not match")

    # Las comprobaciones anteriores ocurren antes de cualquier mutacion externa.
    for name, component in named_components.items():
        _restore_component(component, stored_components[name])
    for name, generator in targets.dataloader_generators.items():
        generator.set_state(stored_generators[name].detach().cpu())
    restore_rng_state(_rng_from_payload(cast(Mapping[str, Any], payload["rng"])))

    restored_hashes = {
        name: state_sha256(_component_state(component))
        for name, component in named_components.items()
    }
    restored_generator_hashes = {
        name: state_sha256(generator.get_state())
        for name, generator in targets.dataloader_generators.items()
    }
    expected_generator_hashes = {
        name: state_sha256(state) for name, state in stored_generators.items()
    }
    exact = (
        restored_hashes == stored_component_hashes
        and restored_generator_hashes == expected_generator_hashes
    )
    if not exact:
        raise CheckpointIntegrityError("checkpoint restore was not exact")

    raw_audit = cast(Sequence[Mapping[str, Any]], payload["audit"])
    return CheckpointLoadReport(
        path=path.resolve(),
        file_sha256=_file_sha256(path),
        payload_sha256=stored_payload_hash,
        upstream_aggregate_sha256=upstream_aggregate,
        component_sha256=stored_component_hashes,
        step=int(payload["step"]),
        audit=tuple(dict(deep_clone_state(item)) for item in raw_audit),
        metadata=dict(cast(Mapping[str, Any], deep_clone_state(payload["metadata"]))),
        exact_restore=True,
    )
