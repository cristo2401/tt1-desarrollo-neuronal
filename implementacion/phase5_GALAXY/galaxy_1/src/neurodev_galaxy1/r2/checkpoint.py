"""Atomic, complete and fail-closed GALAXY.1-R2 checkpoints."""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import torch
from torch import Tensor

from .integrity import (
    capture_rng_state,
    deep_clone,
    restore_rng_state,
    rng_from_payload,
    rng_to_payload,
    state_sha256,
)
from .ir import Program
from .transaction import RuntimeBundle
from .verify import verify_program

CHECKPOINT_SCHEMA: Final = "phase5-galaxy1-r2-complete-checkpoint-v2"


class CheckpointIntegrityError(RuntimeError):
    """A checkpoint failed validation before or during exact restoration."""


@dataclass(frozen=True, slots=True)
class CheckpointWriteReport:
    path: Path
    file_sha256: str
    payload_sha256: str
    bundle_sha256: str
    component_sha256: dict[str, str]


@dataclass(frozen=True, slots=True)
class CheckpointLoadReport:
    path: Path
    file_sha256: str
    payload_sha256: str
    bundle_sha256: str
    exact_restore: bool
    step: int


def save_checkpoint(
    path: Path,
    bundle: RuntimeBundle,
    *,
    step: int,
    backend_manifest: Mapping[str, Any],
    metadata: Mapping[str, Any] | None = None,
) -> CheckpointWriteReport:
    if step < 0:
        raise ValueError("checkpoint step cannot be negative")
    if not bundle.generators:
        raise ValueError("complete checkpoint requires at least one named data generator")
    components = _bundle_components(bundle)
    component_hashes = {name: state_sha256(value) for name, value in components.items()}
    payload_without_hash: dict[str, Any] = {
        "schema": CHECKPOINT_SCHEMA,
        "step": step,
        "program": {
            "source": bundle.verified.source_program.to_dict(),
            "physical": bundle.verified.physical_program.to_dict(),
            "verified": bundle.verified.to_dict(),
            "normalization_certificate": bundle.verified.canonical.normalization.to_dict(),
        },
        "components": components,
        "component_sha256": component_hashes,
        "generators": {
            name: generator.get_state().detach().clone()
            for name, generator in sorted(bundle.generators.items())
        },
        "rng": rng_to_payload(capture_rng_state()),
        "backend_manifest": deep_clone(dict(backend_manifest)),
        "metadata": deep_clone(dict(metadata or {})),
        "bundle_sha256": bundle.sha256(),
    }
    payload_hash = state_sha256(payload_without_hash)
    envelope = dict(payload_without_hash)
    envelope["payload_sha256"] = payload_hash
    _atomic_no_clobber_torch_save(envelope, path)
    return CheckpointWriteReport(
        path.resolve(),
        _file_sha256(path),
        payload_hash,
        bundle.sha256(),
        component_hashes,
    )


def load_checkpoint(
    path: Path,
    bundle: RuntimeBundle,
    *,
    expected_backend_manifest: Mapping[str, Any],
) -> CheckpointLoadReport:
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict) or raw.get("schema") != CHECKPOINT_SCHEMA:
        raise CheckpointIntegrityError("unsupported checkpoint schema")
    payload = cast(dict[str, Any], raw)
    expected_keys = {
        "schema",
        "step",
        "program",
        "components",
        "component_sha256",
        "generators",
        "rng",
        "backend_manifest",
        "metadata",
        "bundle_sha256",
        "payload_sha256",
    }
    if set(payload) != expected_keys:
        raise CheckpointIntegrityError("checkpoint envelope keys mismatch")
    stored_payload_hash = str(payload["payload_sha256"])
    without_hash = {name: value for name, value in payload.items() if name != "payload_sha256"}
    if state_sha256(without_hash) != stored_payload_hash:
        raise CheckpointIntegrityError("checkpoint payload hash mismatch")
    if payload["backend_manifest"] != dict(expected_backend_manifest):
        raise CheckpointIntegrityError("checkpoint backend manifest mismatch")

    program_payload = cast(dict[str, Any], payload["program"])
    if set(program_payload) != {"source", "physical", "verified", "normalization_certificate"}:
        raise CheckpointIntegrityError("checkpoint program keys mismatch")
    physical = Program.from_dict(cast(Mapping[str, object], program_payload["physical"]))
    reverified = verify_program(physical, budget=bundle.verified.budget)
    if reverified.program_sha256 != bundle.verified.program_sha256:
        raise CheckpointIntegrityError("checkpoint physical IR does not match the target program")
    verified_payload = cast(dict[str, Any], program_payload["verified"])
    if str(verified_payload.get("canonical_program_sha256")) != bundle.verified.program_sha256:
        raise CheckpointIntegrityError("checkpoint verified program hash mismatch")

    stored_components = cast(dict[str, Any], payload["components"])
    stored_hashes = cast(dict[str, str], payload["component_sha256"])
    if set(stored_components) != set(stored_hashes):
        raise CheckpointIntegrityError("checkpoint component manifest mismatch")
    calculated_hashes = {name: state_sha256(value) for name, value in stored_components.items()}
    if calculated_hashes != stored_hashes:
        raise CheckpointIntegrityError("checkpoint component content hash mismatch")
    expected_component_names = set(_bundle_components(bundle))
    if set(stored_components) != expected_component_names:
        raise CheckpointIntegrityError("checkpoint and target component sets differ")
    generators = cast(dict[str, Tensor], payload["generators"])
    if set(generators) != set(bundle.generators):
        raise CheckpointIntegrityError("checkpoint generator set differs from target")

    # No target mutation is allowed before all validation above succeeds.
    rollback_components = _bundle_components(bundle)
    rollback_generators = {
        name: generator.get_state().detach().clone()
        for name, generator in bundle.generators.items()
    }
    rollback_rng = capture_rng_state()
    try:
        _restore_bundle_components(bundle, stored_components)
        for name, value in generators.items():
            bundle.generators[name].set_state(value.detach().cpu())
        restore_rng_state(rng_from_payload(cast(Mapping[str, Any], payload["rng"])))
        restored_hash = bundle.sha256()
        expected_bundle_hash = str(payload["bundle_sha256"])
        if restored_hash != expected_bundle_hash:
            raise CheckpointIntegrityError(
                f"restored bundle hash mismatch: expected={expected_bundle_hash}, got={restored_hash}"
            )
    except Exception:
        _restore_bundle_components(bundle, rollback_components)
        for name, value in rollback_generators.items():
            bundle.generators[name].set_state(value)
        restore_rng_state(rollback_rng)
        raise
    return CheckpointLoadReport(
        path.resolve(),
        _file_sha256(path),
        stored_payload_hash,
        bundle.sha256(),
        exact_restore=True,
        step=int(payload["step"]),
    )


def inspect_checkpoint(path: Path) -> dict[str, Any]:
    """Read and validate the envelope without constructing or mutating an organism."""

    raw = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict) or raw.get("schema") != CHECKPOINT_SCHEMA:
        raise CheckpointIntegrityError("unsupported checkpoint schema")
    payload = cast(dict[str, Any], raw)
    stored = str(payload.get("payload_sha256", ""))
    without_hash = {name: value for name, value in payload.items() if name != "payload_sha256"}
    if state_sha256(without_hash) != stored:
        raise CheckpointIntegrityError("checkpoint payload hash mismatch")
    return {
        "schema": CHECKPOINT_SCHEMA,
        "step": int(payload["step"]),
        "payload_sha256": stored,
        "bundle_sha256": str(payload["bundle_sha256"]),
        "file_sha256": _file_sha256(path),
        "program_sha256": str(
            cast(dict[str, Any], cast(dict[str, Any], payload["program"])["verified"])[
                "canonical_program_sha256"
            ]
        ),
    }


def _bundle_components(bundle: RuntimeBundle) -> dict[str, Any]:
    components: dict[str, Any] = {
        "model": deep_clone(bundle.model.state_dict()),
        "optimizer": deep_clone(bundle.optimizer.state_dict()),
        "state": deep_clone(bundle.state),
        "cursor": deep_clone(bundle.cursor),
        "audit": deep_clone(bundle.audit),
        "scheduler": _component_state(bundle.scheduler),
        "scaler": _component_state(bundle.scaler),
    }
    for name, component in sorted(bundle.additional.items()):
        if name in components:
            raise ValueError(f"additional checkpoint component uses a reserved name: {name}")
        components[f"additional.{name}"] = _component_state(component)
    return components


def _restore_bundle_components(bundle: RuntimeBundle, components: Mapping[str, Any]) -> None:
    bundle.model.load_state_dict(deep_clone(components["model"]), strict=True)
    bundle.optimizer.load_state_dict(deep_clone(components["optimizer"]))
    bundle.state.clear()
    bundle.state.update(deep_clone(components["state"]))
    bundle.cursor.clear()
    bundle.cursor.update(deep_clone(components["cursor"]))
    bundle.audit.clear()
    bundle.audit.extend(deep_clone(components["audit"]))
    _restore_component(bundle.scheduler, components["scheduler"])
    _restore_component(bundle.scaler, components["scaler"])
    for name, component in bundle.additional.items():
        _restore_component(component, components[f"additional.{name}"])


def _component_state(component: Any | None) -> Any:
    if component is None:
        return None
    if hasattr(component, "state_dict"):
        return deep_clone(component.state_dict())
    if isinstance(component, Mapping):
        return deep_clone(component)
    raise TypeError("checkpoint components must expose state_dict or be mappings")


def _restore_component(component: Any | None, state: Any) -> None:
    if component is None:
        if state is not None:
            raise CheckpointIntegrityError("checkpoint has state for an absent component")
        return
    if hasattr(component, "load_state_dict"):
        component.load_state_dict(deep_clone(state))
        return
    if isinstance(component, dict):
        component.clear()
        component.update(deep_clone(state))
        return
    raise CheckpointIntegrityError("target component cannot restore checkpoint state")


def _atomic_no_clobber_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(dict(payload), temporary)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as error:
            raise FileExistsError(f"refusing to overwrite checkpoint: {path}") from error
        directory_descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        if temporary.exists():
            temporary.unlink()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
