"""Transactional, component-explicit inheritance for Phase 5-SOL.1.

This module deliberately knows nothing about the concurrent organism implementation.
Consumers expose small :class:`Protocol` adapters whose component snapshots use canonical
local keys and map those keys to the body's full ``state_dict`` keys.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, cast, runtime_checkable

import torch
from torch import Tensor

from neurodev_phase5sol1.provenance import (
    CheckpointVerificationError,
    StateDiff,
    UpstreamManifest,
    VerifiedCheckpointFile,
    diff_tensor_states,
    load_upstream_manifest,
    tensor_state_sha256,
    verify_checkpoint_file,
)


class HeritableComponent(StrEnum):
    SENSOR_PACKAGE = "SENSOR_PACKAGE"
    STRUCTURAL_DNA = "STRUCTURAL_DNA"
    SKILL_WEIGHTS = "SKILL_WEIGHTS"
    REGULATORY_POLICY = "REGULATORY_POLICY"
    SLOW_PROTOTYPES = "SLOW_PROTOTYPES"


ALL_HERITABLE_COMPONENTS = tuple(HeritableComponent)


@dataclass(frozen=True, slots=True)
class ComponentSnapshot:
    """Portable state for one registered component.

    ``tensors`` uses component-local canonical keys. ``body_state_keys`` maps each local
    key to the corresponding key in a fresh body's complete state. Historical snapshots
    may leave the mapping empty until bound to a destination template.
    """

    component: HeritableComponent
    tensors: dict[str, Tensor]
    body_state_keys: dict[str, str]
    metadata: dict[str, str]

    def __post_init__(self) -> None:
        if not self.tensors:
            raise ValueError(f"component {self.component.value} cannot be empty")
        if any(not key for key in self.tensors):
            raise ValueError("component tensor keys cannot be empty")
        if self.body_state_keys and set(self.body_state_keys) != set(self.tensors):
            raise ValueError("body_state_keys must map every and only component tensor")
        if len(set(self.body_state_keys.values())) != len(self.body_state_keys):
            raise ValueError("body_state_keys must be one-to-one")
        for key, tensor in self.tensors.items():
            if not isinstance(tensor, Tensor):
                raise TypeError(f"component value {key} is not a tensor")

    def detached_clone(self) -> ComponentSnapshot:
        return ComponentSnapshot(
            component=self.component,
            tensors={
                key: value.detach().cpu().clone() for key, value in self.tensors.items()
            },
            body_state_keys=dict(self.body_state_keys),
            metadata=dict(self.metadata),
        )


@dataclass(frozen=True, slots=True)
class DonorBundle:
    donor_id: int
    components: dict[HeritableComponent, ComponentSnapshot]
    provenance: dict[str, str]

    def component(self, name: HeritableComponent) -> ComponentSnapshot:
        try:
            snapshot = self.components[name]
        except KeyError as error:
            raise ValueError(
                f"donor {self.donor_id} has no {name.value} component"
            ) from error
        if snapshot.component is not name:
            raise ValueError("donor component registry is internally inconsistent")
        return snapshot


@runtime_checkable
class ComponentCarrier(Protocol):
    """Adapter implemented by a SOL.1 body, without importing its concrete core."""

    def export_component(self, component: HeritableComponent) -> ComponentSnapshot:
        """Return a detached snapshot and its full-body key bindings."""

    def import_component(self, snapshot: ComponentSnapshot) -> None:
        """Strictly replace one registered component."""

    def state_dict(self) -> Mapping[str, Tensor]:
        """Return the body's complete tensor state for causal diff auditing."""


@runtime_checkable
class FreshBodyFactory(Protocol):
    def fresh_body(self, *, seed: int) -> ComponentCarrier:
        """Construct a new body deterministically from an explicit seed."""


@dataclass(frozen=True, slots=True)
class VerifiedHistoricalSensor:
    donor_id: int
    snapshot: ComponentSnapshot
    checkpoint_file: VerifiedCheckpointFile
    manifest_sha256: str
    checkpoint_schema: str
    condition: str
    family_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MutationAudit:
    before_sha256: str
    after_sha256: str
    authorized_body_keys: tuple[str, ...]
    changed_body_keys: tuple[str, ...]
    component_before_sha256: dict[str, str]
    component_after_sha256: dict[str, str]
    state_diff: StateDiff
    rollback_verified_on_failure: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "before_sha256": self.before_sha256,
            "after_sha256": self.after_sha256,
            "authorized_body_keys": list(self.authorized_body_keys),
            "changed_body_keys": list(self.changed_body_keys),
            "component_before_sha256": dict(self.component_before_sha256),
            "component_after_sha256": dict(self.component_after_sha256),
            "state_diff": {
                "changed": list(self.state_diff.changed),
                "left_only": list(self.state_diff.left_only),
                "right_only": list(self.state_diff.right_only),
            },
            "rollback_verified_on_failure": self.rollback_verified_on_failure,
        }


@dataclass(frozen=True, slots=True)
class HistoricalLoadAudit:
    donor_id: int
    checkpoint_path: str
    checkpoint_sha256: str
    manifest_sha256: str
    imported_component: str
    source_component_sha256: str
    mutation: MutationAudit
    excluded_historical_state: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "donor_id": self.donor_id,
            "checkpoint_path": self.checkpoint_path,
            "checkpoint_sha256": self.checkpoint_sha256,
            "manifest_sha256": self.manifest_sha256,
            "imported_component": self.imported_component,
            "source_component_sha256": self.source_component_sha256,
            "mutation": self.mutation.to_dict(),
            "excluded_historical_state": list(self.excluded_historical_state),
        }


def component_sha256(snapshot: ComponentSnapshot) -> str:
    state_digest = tensor_state_sha256(snapshot.tensors)
    metadata = "\n".join(f"{key}={value}" for key, value in sorted(snapshot.metadata.items()))
    payload = f"{snapshot.component.value}\n{state_digest}\n{metadata}".encode()
    return hashlib.sha256(payload).hexdigest()


def read_p589_sensor_package(
    manifest_path: Path,
    donor_id: int,
    *,
    repository_root: Path | None = None,
) -> VerifiedHistoricalSensor:
    """Verify bytes and payload fully, then return only the permitted sensor state."""

    manifest = load_upstream_manifest(manifest_path, repository_root=repository_root)
    verified_file = verify_checkpoint_file(manifest, donor_id)
    try:
        raw = torch.load(verified_file.path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise CheckpointVerificationError(
            f"cannot deserialize verified donor {donor_id}"
        ) from error
    if not isinstance(raw, Mapping):
        raise CheckpointVerificationError("Phase 5.89 checkpoint must be a mapping")
    snapshot = validate_p589_checkpoint_payload(
        cast(Mapping[str, Any], raw), manifest, verified_file
    )
    return VerifiedHistoricalSensor(
        donor_id=donor_id,
        snapshot=snapshot,
        checkpoint_file=verified_file,
        manifest_sha256=manifest.manifest_sha256,
        checkpoint_schema=manifest.checkpoint_schema,
        condition=manifest.condition,
        family_names=tuple(item.name for item in manifest.families),
    )


def validate_p589_checkpoint_payload(
    payload: Mapping[str, Any],
    manifest: UpstreamManifest,
    verified_file: VerifiedCheckpointFile,
) -> ComponentSnapshot:
    """Validate schema, treatment, donor, interfaces, and the exact sensory ABI."""

    record = verified_file.record
    if payload.get("schema") != manifest.checkpoint_schema:
        raise CheckpointVerificationError("unsupported Phase 5.89 checkpoint schema")
    if payload.get("condition") != manifest.condition:
        raise CheckpointVerificationError("checkpoint is not GATED_MODAL_STAGED")
    if payload.get("seed") != record.seed:
        raise CheckpointVerificationError("checkpoint seed does not match pinned donor")
    expected_families = [item.checkpoint_payload() for item in manifest.families]
    if payload.get(manifest.families_field) != expected_families:
        raise CheckpointVerificationError(
            "checkpoint family order, names, domains, or input/output shapes changed"
        )
    raw_state = payload.get(manifest.state_field)
    if not isinstance(raw_state, Mapping):
        raise CheckpointVerificationError("checkpoint has no model_state_dict mapping")
    state = cast(Mapping[object, object], raw_state)
    if not all(isinstance(key, str) for key in state):
        raise CheckpointVerificationError("checkpoint state keys must be strings")
    sensor_keys = {
        cast(str, key)
        for key in state
        if cast(str, key).startswith(manifest.allowed_state_prefixes)
    }
    expected_keys = set(manifest.sensor_tensors)
    if sensor_keys != expected_keys:
        missing = sorted(expected_keys - sensor_keys)
        unexpected = sorted(sensor_keys - expected_keys)
        raise CheckpointVerificationError(
            f"sensory tensor registry mismatch; missing={missing}, unexpected={unexpected}"
        )
    tensors: dict[str, Tensor] = {}
    for source_key, contract in manifest.sensor_tensors.items():
        value = state[source_key]
        if not isinstance(value, Tensor):
            raise CheckpointVerificationError(f"{source_key} is not a tensor")
        if tuple(value.shape) != contract.shape or str(value.dtype) != contract.dtype:
            raise CheckpointVerificationError(
                f"shape/dtype mismatch for {source_key}: "
                f"got {tuple(value.shape)} {value.dtype}"
            )
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise CheckpointVerificationError(f"non-finite historical tensor {source_key}")
        local_key = source_key.removeprefix("genome.")
        if local_key in tensors:
            raise CheckpointVerificationError("historical key projection is not one-to-one")
        tensors[local_key] = value.detach().cpu().clone()
    return ComponentSnapshot(
        component=HeritableComponent.SENSOR_PACKAGE,
        tensors=tensors,
        body_state_keys={},
        metadata={
            "source_phase": "5.89",
            "donor_id": str(record.donor_id),
            "checkpoint_sha256": verified_file.actual_sha256,
            "condition": manifest.condition,
            "attribution": "linear+modal+family_gates_only",
        },
    )


def bind_snapshot_to_target(
    source: ComponentSnapshot,
    target_template: ComponentSnapshot,
    *,
    bindings: Mapping[str, str] | None = None,
) -> ComponentSnapshot:
    """Validate and re-key a donor snapshot without touching the destination."""

    if source.component is not target_template.component:
        raise ValueError("source and target components differ")
    if not target_template.body_state_keys:
        raise ValueError("target component must expose complete body_state_keys")
    mapping = (
        dict(bindings)
        if bindings is not None
        else {key: key for key in target_template.tensors}
    )
    if set(mapping) != set(target_template.tensors):
        raise ValueError("bindings must cover every target component key")
    if set(mapping.values()) != set(source.tensors):
        raise ValueError("bindings must consume every source component key exactly once")
    tensors: dict[str, Tensor] = {}
    for target_key, source_key in mapping.items():
        donor_value = source.tensors[source_key]
        target_value = target_template.tensors[target_key]
        if donor_value.shape != target_value.shape or donor_value.dtype != target_value.dtype:
            raise ValueError(
                f"component tensor mismatch {source_key} -> {target_key}: "
                f"{tuple(donor_value.shape)} {donor_value.dtype} versus "
                f"{tuple(target_value.shape)} {target_value.dtype}"
            )
        tensors[target_key] = donor_value.detach().cpu().clone()
    metadata = dict(target_template.metadata)
    metadata.update(source.metadata)
    return ComponentSnapshot(
        component=source.component,
        tensors=tensors,
        body_state_keys=dict(target_template.body_state_keys),
        metadata=metadata,
    )


def load_p589_sensor_package(
    target: ComponentCarrier,
    manifest_path: Path,
    donor_id: int,
    *,
    repository_root: Path | None = None,
    bindings: Mapping[str, str] | None = None,
) -> HistoricalLoadAudit:
    """Load only the pinned sensor package, transactionally.

    Hash and payload validation plus target alignment complete before the first mutation.
    If the target adapter raises while importing, its prior component snapshots are restored
    and the complete body hash is verified.
    """

    historical = read_p589_sensor_package(
        manifest_path, donor_id, repository_root=repository_root
    )
    template = target.export_component(HeritableComponent.SENSOR_PACKAGE).detached_clone()
    prepared = bind_snapshot_to_target(
        historical.snapshot, template, bindings=bindings
    )
    mutation = transactional_import(target, (prepared,))
    return HistoricalLoadAudit(
        donor_id=donor_id,
        checkpoint_path=str(historical.checkpoint_file.path),
        checkpoint_sha256=historical.checkpoint_file.actual_sha256,
        manifest_sha256=historical.manifest_sha256,
        imported_component=HeritableComponent.SENSOR_PACKAGE.value,
        source_component_sha256=component_sha256(historical.snapshot),
        mutation=mutation,
        excluded_historical_state=(
            "genome.substrate.*",
            "genome.fusion_gate",
            "adapters.*",
            "heads.*",
            "branches.*",
            "optimizer_state_dict",
            "replay",
        ),
    )


def transactional_import(
    target: ComponentCarrier, snapshots: tuple[ComponentSnapshot, ...]
) -> MutationAudit:
    """Validate all replacements, commit them, and roll back any partial failure."""

    if len({snapshot.component for snapshot in snapshots}) != len(snapshots):
        raise ValueError("a transaction cannot replace one component twice")
    before_state = _clone_state(target.state_dict())
    before_hash = tensor_state_sha256(before_state)
    originals: list[ComponentSnapshot] = []
    prepared: list[ComponentSnapshot] = []
    authorized: set[str] = set()
    before_components: dict[str, str] = {}
    for snapshot in snapshots:
        original = target.export_component(snapshot.component).detached_clone()
        bound = bind_snapshot_to_target(snapshot, original)
        originals.append(original)
        prepared.append(bound)
        authorized.update(bound.body_state_keys.values())
        before_components[snapshot.component.value] = component_sha256(original)

    try:
        for snapshot in prepared:
            target.import_component(snapshot)
        after_state = _clone_state(target.state_dict())
        diff = diff_tensor_states(before_state, after_state)
        unauthorized = (
            set(diff.changed) | set(diff.left_only) | set(diff.right_only)
        ) - authorized
        if unauthorized:
            raise RuntimeError(
                "component import changed unauthorized body state: "
                + ", ".join(sorted(unauthorized))
            )
    except Exception as error:  # noqa: BLE001 - adapter failures require atomic rollback
        _restore_or_raise(target, originals, before_state, before_hash, error)
        raise AssertionError("unreachable")

    after_components = {
        snapshot.component.value: component_sha256(
            target.export_component(snapshot.component)
        )
        for snapshot in prepared
    }
    return MutationAudit(
        before_sha256=before_hash,
        after_sha256=tensor_state_sha256(after_state),
        authorized_body_keys=tuple(sorted(authorized)),
        changed_body_keys=diff.changed,
        component_before_sha256=before_components,
        component_after_sha256=after_components,
        state_diff=diff,
        rollback_verified_on_failure=True,
    )


def compose_donor_bundle(
    donor_id: int,
    sensor: VerifiedHistoricalSensor,
    learned_components: Mapping[HeritableComponent, ComponentSnapshot],
    *,
    provenance: Mapping[str, str] | None = None,
) -> DonorBundle:
    if sensor.donor_id != donor_id:
        raise ValueError("historical sensor donor does not match genome donor")
    components = dict(learned_components)
    if HeritableComponent.SENSOR_PACKAGE in components:
        raise ValueError("historical sensor package must have a single authority")
    components[HeritableComponent.SENSOR_PACKAGE] = sensor.snapshot.detached_clone()
    metadata = dict(provenance or {})
    metadata.update(
        {
            "p589_checkpoint_sha256": sensor.checkpoint_file.actual_sha256,
            "upstream_manifest_sha256": sensor.manifest_sha256,
        }
    )
    return DonorBundle(donor_id=donor_id, components=components, provenance=metadata)


def _clone_state(state: Mapping[str, Tensor]) -> dict[str, Tensor]:
    result: dict[str, Tensor] = {}
    for key, value in state.items():
        if not isinstance(key, str) or not isinstance(value, Tensor):
            raise TypeError("body state_dict must be a string-to-tensor mapping")
        result[key] = value.detach().cpu().clone()
    return result


def _restore_or_raise(
    target: ComponentCarrier,
    originals: list[ComponentSnapshot],
    before_state: Mapping[str, Tensor],
    before_hash: str,
    original_error: Exception,
) -> None:
    try:
        for snapshot in reversed(originals):
            target.import_component(snapshot)
        restored = _clone_state(target.state_dict())
        if (
            tensor_state_sha256(restored) != before_hash
            or not diff_tensor_states(before_state, restored).is_empty
        ):
            raise RuntimeError("rollback completed but did not restore exact body bytes")
    except Exception as rollback_error:
        raise RuntimeError(
            "component transaction failed and exact rollback could not be verified"
        ) from rollback_error
    raise original_error
