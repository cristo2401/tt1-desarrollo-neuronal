"""Strict provenance boundary for historical Phase 5.89 artifacts.

The manifest is intentionally checked against constants in code.  A locally edited
manifest therefore cannot silently authorize a different checkpoint, condition, family
contract, or tensor surface.  Checkpoint bytes are verified lazily, immediately before
deserialization.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from torch import Tensor, uint8

MANIFEST_SCHEMA: Final = "phase5-sol1-upstream-manifest-v1"
P589_CHECKPOINT_SCHEMA: Final = "phase5.89-checkpoint-v1"
P589_CONDITION: Final = "GATED_MODAL_STAGED"
P589_STATE_FIELD: Final = "model_state_dict"
P589_FAMILIES_FIELD: Final = "families"
P589_ALLOWED_PREFIXES: Final = (
    "genome.linear.",
    "genome.modal.",
    "genome.gates.",
)
P589_DONOR_IDS: Final = tuple(range(9001, 9009))

_EXPECTED_SHA256: Final[dict[int, str]] = {
    9001: "de385725c86a7731d4b96ee3b1dc67c101ce540cee1d689e8c116a30b54d5e52",
    9002: "8af35163549fa336613b0bff58753a804ab7b57cb3dab10ee177b814f2954637",
    9003: "3f5cb230fb53d72b0f2479945d2f902c9eb62a4365b2421e25ebfb8ef6d9770d",
    9004: "59fd4938b50b02de27b747f1fd2f20574e086e2c7843655a3519c8dcebbbce14",
    9005: "87f783d02fe7b06eeab07a68154af4d4e725c7d161cd0fa30af0bdd3cacb6b23",
    9006: "a82c9c18436f11d56569e663ec8f8dcb713d594e71241d90c20562dcc9adaa92",
    9007: "500451bb1d0858334e6e1bb8c5c474c7f1629ebf4159fa5edf770540d2515609",
    9008: "66450b6c16f9f7feecacfbb1115d512c39f8632bf47ff2ed21fd65b940d80942",
}


class ManifestError(ValueError):
    """The pinned upstream manifest does not match its code-level contract."""


class CheckpointVerificationError(ValueError):
    """A checkpoint failed an integrity or provenance check."""


@dataclass(frozen=True, slots=True)
class FamilyContract:
    name: str
    input_features: int
    outputs: int
    domain: str
    input_shape: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.input_features < 1 or self.outputs < 1:
            raise ManifestError("family dimensions must be positive")
        if not self.input_shape or any(item < 1 for item in self.input_shape):
            raise ManifestError("family input_shape must contain positive dimensions")
        if math.prod(self.input_shape) != self.input_features:
            raise ManifestError(
                f"input_shape for {self.name} does not multiply to input_features"
            )

    def checkpoint_payload(self) -> dict[str, object]:
        """Fields physically recorded by the historical checkpoint."""

        return {
            "name": self.name,
            "input_features": self.input_features,
            "outputs": self.outputs,
            "domain": self.domain,
        }


EXPECTED_P589_FAMILIES: Final = (
    FamilyContract("text20", 4096, 20, "text", (4096,)),
    FamilyContract("har", 1152, 6, "time_series", (128, 9)),
    FamilyContract("k49lt", 784, 49, "imbalanced_vision", (1, 28, 28)),
    FamilyContract("cifar100", 3072, 100, "hard_vision", (3, 32, 32)),
    FamilyContract("cartpole", 4, 2, "reinforcement_learning", (4,)),
    FamilyContract("acrobot", 6, 3, "reinforcement_learning", (6,)),
)


@dataclass(frozen=True, slots=True)
class TensorContract:
    shape: tuple[int, ...]
    dtype: str

    def __post_init__(self) -> None:
        if any(item < 0 for item in self.shape):
            raise ManifestError("tensor shapes cannot contain negative dimensions")
        if self.dtype != "torch.float32":
            raise ManifestError("the pinned Phase 5.89 package must be float32")


def _expected_sensor_tensors() -> dict[str, TensorContract]:
    tensors: dict[str, TensorContract] = {}
    for family in EXPECTED_P589_FAMILIES:
        prefix = f"genome.linear.{family.name}.projection"
        tensors[f"{prefix}.weight"] = TensorContract((128, family.input_features), "torch.float32")
        tensors[f"{prefix}.bias"] = TensorContract((128,), "torch.float32")
    tensors.update(
        {
            "genome.modal.temporal.network.0.weight": TensorContract(
                (32, 9, 5), "torch.float32"
            ),
            "genome.modal.temporal.network.0.bias": TensorContract((32,), "torch.float32"),
            "genome.modal.temporal.network.2.weight": TensorContract(
                (32, 32, 3), "torch.float32"
            ),
            "genome.modal.temporal.network.2.bias": TensorContract((32,), "torch.float32"),
            "genome.modal.temporal.projection.weight": TensorContract(
                (16, 32), "torch.float32"
            ),
            "genome.modal.temporal.projection.bias": TensorContract((16,), "torch.float32"),
            "genome.modal.vision.network.0.weight": TensorContract(
                (16, 1, 3, 3), "torch.float32"
            ),
            "genome.modal.vision.network.0.bias": TensorContract((16,), "torch.float32"),
            "genome.modal.vision.network.2.weight": TensorContract(
                (32, 16, 3, 3), "torch.float32"
            ),
            "genome.modal.vision.network.2.bias": TensorContract((32,), "torch.float32"),
            "genome.modal.vision.projection.weight": TensorContract(
                (16, 32), "torch.float32"
            ),
            "genome.modal.vision.projection.bias": TensorContract((16,), "torch.float32"),
            "genome.modal.rl.network.0.weight": TensorContract((64, 6), "torch.float32"),
            "genome.modal.rl.network.0.bias": TensorContract((64,), "torch.float32"),
            "genome.modal.rl.network.2.weight": TensorContract((128, 64), "torch.float32"),
            "genome.modal.rl.network.2.bias": TensorContract((128,), "torch.float32"),
        }
    )
    for family_name in ("har", "k49lt", "cifar100", "cartpole", "acrobot"):
        tensors[f"genome.gates.{family_name}"] = TensorContract((), "torch.float32")
    return tensors


EXPECTED_P589_SENSOR_TENSORS: Final = _expected_sensor_tensors()


@dataclass(frozen=True, slots=True)
class UpstreamCheckpoint:
    donor_id: int
    seed: int
    path: str
    sha256: str
    schema: str
    condition: str


@dataclass(frozen=True, slots=True)
class ExternalBaselineDeclaration:
    name: str
    execution_boundary: str
    bridge_equivalent: bool
    permitted_bridge_component: str


@dataclass(frozen=True, slots=True)
class UpstreamManifest:
    source_path: Path
    repository_root: Path
    manifest_sha256: str
    checkpoint_schema: str
    condition: str
    state_field: str
    families_field: str
    allowed_state_prefixes: tuple[str, ...]
    families: tuple[FamilyContract, ...]
    sensor_tensors: dict[str, TensorContract]
    checkpoints: dict[int, UpstreamCheckpoint]
    baseline: ExternalBaselineDeclaration

    def checkpoint(self, donor_id: int) -> UpstreamCheckpoint:
        try:
            return self.checkpoints[donor_id]
        except KeyError as error:
            raise ManifestError(f"unknown Phase 5.89 donor {donor_id}") from error

    def resolve_checkpoint(self, donor_id: int) -> Path:
        record = self.checkpoint(donor_id)
        resolved = (self.repository_root / record.path).resolve()
        try:
            resolved.relative_to(self.repository_root)
        except ValueError as error:
            raise ManifestError("upstream checkpoint escapes repository_root") from error
        return resolved


@dataclass(frozen=True, slots=True)
class VerifiedCheckpointFile:
    record: UpstreamCheckpoint
    path: Path
    actual_sha256: str


@dataclass(frozen=True, slots=True)
class StateDiff:
    changed: tuple[str, ...]
    left_only: tuple[str, ...]
    right_only: tuple[str, ...]

    @property
    def is_empty(self) -> bool:
        return not (self.changed or self.left_only or self.right_only)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def tensor_state_sha256(
    state: Mapping[str, Tensor], *, exclude: frozenset[str] = frozenset()
) -> str:
    """Hash keys, shape, dtype, and exact bytes in a tensor state mapping."""

    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        if key in exclude:
            continue
        tensor = value.detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
        # Byte view supports bfloat16 and scalar tensors, unlike NumPy conversion of
        # the original dtype. Reshaping first makes the scalar case well-defined.
        digest.update(tensor.reshape(-1).view(uint8).numpy().tobytes())
    return digest.hexdigest()


def diff_tensor_states(left: Mapping[str, Tensor], right: Mapping[str, Tensor]) -> StateDiff:
    left_keys = set(left)
    right_keys = set(right)
    common = left_keys & right_keys
    changed = tuple(
        sorted(
            key
            for key in common
            if left[key].shape != right[key].shape
            or left[key].dtype != right[key].dtype
            or not left[key].detach().cpu().equal(right[key].detach().cpu())
        )
    )
    return StateDiff(
        changed=changed,
        left_only=tuple(sorted(left_keys - right_keys)),
        right_only=tuple(sorted(right_keys - left_keys)),
    )


def load_upstream_manifest(
    path: Path, *, repository_root: Path | None = None
) -> UpstreamManifest:
    source_path = path.resolve()
    try:
        raw = json.loads(source_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ManifestError(f"cannot read upstream manifest: {source_path}") from error
    if not isinstance(raw, dict):
        raise ManifestError("upstream manifest must be a JSON object")
    payload = dict(raw)
    if payload.get("schema_version") != MANIFEST_SCHEMA:
        raise ManifestError("unsupported upstream manifest schema")
    root = (
        repository_root.resolve()
        if repository_root is not None
        else source_path.parents[2].resolve()
    )
    contract = _required_mapping(payload, "checkpoint_contract")
    if contract.get("schema") != P589_CHECKPOINT_SCHEMA:
        raise ManifestError("manifest does not pin the Phase 5.89 checkpoint schema")
    if contract.get("condition") != P589_CONDITION:
        raise ManifestError("manifest does not pin GATED_MODAL_STAGED")
    if contract.get("state_field") != P589_STATE_FIELD:
        raise ManifestError("unexpected Phase 5.89 state field")
    if contract.get("families_field") != P589_FAMILIES_FIELD:
        raise ManifestError("unexpected Phase 5.89 families field")
    prefixes = _string_tuple(contract.get("allowed_state_prefixes"), "allowed_state_prefixes")
    if prefixes != P589_ALLOWED_PREFIXES:
        raise ManifestError("manifest changed the allowed sensory prefix surface")

    families = _parse_families(contract.get("families"))
    if families != EXPECTED_P589_FAMILIES:
        raise ManifestError("manifest changed the six-family Phase 5.89 contract")
    sensor_tensors = _parse_tensor_contract(contract.get("sensor_tensors"))
    if sensor_tensors != EXPECTED_P589_SENSOR_TENSORS:
        raise ManifestError("manifest changed the exact Phase 5.89 sensory tensor contract")

    records = _parse_checkpoints(payload.get("checkpoints"))
    baseline = _parse_baseline(payload.get("baseline"))
    if baseline != ExternalBaselineDeclaration(
        name="P589_GATED_MODAL_STAGED_ORIGINAL",
        execution_boundary="EXTERNAL_PROCESS",
        bridge_equivalent=False,
        permitted_bridge_component="SENSOR_PACKAGE_ONLY",
    ):
        raise ManifestError("Phase 5.89 baseline declaration is not strict enough")
    return UpstreamManifest(
        source_path=source_path,
        repository_root=root,
        manifest_sha256=canonical_json_sha256(payload),
        checkpoint_schema=P589_CHECKPOINT_SCHEMA,
        condition=P589_CONDITION,
        state_field=P589_STATE_FIELD,
        families_field=P589_FAMILIES_FIELD,
        allowed_state_prefixes=P589_ALLOWED_PREFIXES,
        families=families,
        sensor_tensors=sensor_tensors,
        checkpoints=records,
        baseline=baseline,
    )


def verify_checkpoint_file(
    manifest: UpstreamManifest, donor_id: int
) -> VerifiedCheckpointFile:
    record = manifest.checkpoint(donor_id)
    path = manifest.resolve_checkpoint(donor_id)
    if not path.is_file():
        raise CheckpointVerificationError(f"missing pinned checkpoint: {path}")
    actual = sha256_file(path)
    if actual != record.sha256:
        raise CheckpointVerificationError(
            f"SHA-256 mismatch for donor {donor_id}: expected {record.sha256}, got {actual}"
        )
    return VerifiedCheckpointFile(record=record, path=path, actual_sha256=actual)


def _required_mapping(payload: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = payload.get(key)
    if not isinstance(value, Mapping):
        raise ManifestError(f"manifest field {key} must be an object")
    return value


def _string_tuple(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ManifestError(f"manifest field {name} must be a string list")
    return tuple(value)


def _parse_families(value: object) -> tuple[FamilyContract, ...]:
    if not isinstance(value, list):
        raise ManifestError("families must be a list")
    result: list[FamilyContract] = []
    for raw in value:
        if not isinstance(raw, Mapping):
            raise ManifestError("each family contract must be an object")
        shape = raw.get("input_shape")
        if not isinstance(shape, list) or not all(
            isinstance(item, int) and not isinstance(item, bool) for item in shape
        ):
            raise ManifestError("family input_shape must be an integer list")
        try:
            result.append(
                FamilyContract(
                    name=_required_string(raw, "name"),
                    input_features=_required_int(raw, "input_features"),
                    outputs=_required_int(raw, "outputs"),
                    domain=_required_string(raw, "domain"),
                    input_shape=tuple(shape),
                )
            )
        except KeyError as error:
            raise ManifestError("incomplete family contract") from error
    return tuple(result)


def _parse_tensor_contract(value: object) -> dict[str, TensorContract]:
    if not isinstance(value, Mapping):
        raise ManifestError("sensor_tensors must be an object")
    result: dict[str, TensorContract] = {}
    for key, raw in value.items():
        if not isinstance(key, str) or not isinstance(raw, Mapping):
            raise ManifestError("invalid sensor tensor contract entry")
        shape = raw.get("shape")
        if not isinstance(shape, list) or not all(
            isinstance(item, int) and not isinstance(item, bool) for item in shape
        ):
            raise ManifestError(f"invalid tensor shape for {key}")
        result[key] = TensorContract(tuple(shape), _required_string(raw, "dtype"))
    return result


def _parse_checkpoints(value: object) -> dict[int, UpstreamCheckpoint]:
    if not isinstance(value, list):
        raise ManifestError("checkpoints must be a list")
    result: dict[int, UpstreamCheckpoint] = {}
    for raw in value:
        if not isinstance(raw, Mapping):
            raise ManifestError("checkpoint entries must be objects")
        donor_id = _required_int(raw, "donor_id")
        record = UpstreamCheckpoint(
            donor_id=donor_id,
            seed=_required_int(raw, "seed"),
            path=_required_string(raw, "path"),
            sha256=_required_string(raw, "sha256"),
            schema=_required_string(raw, "schema"),
            condition=_required_string(raw, "condition"),
        )
        if donor_id in result:
            raise ManifestError(f"duplicate donor {donor_id}")
        result[donor_id] = record
    if tuple(sorted(result)) != P589_DONOR_IDS:
        raise ManifestError("manifest must contain exactly donors 9001 through 9008")
    for donor_id, record in result.items():
        expected_path = (
            "phase5_89/artifacts/canonical/lifetimes/"
            f"{donor_id}_GATED_MODAL_STAGED.pt"
        )
        if (
            record.seed != donor_id
            or record.path != expected_path
            or record.sha256 != _EXPECTED_SHA256[donor_id]
            or record.schema != P589_CHECKPOINT_SCHEMA
            or record.condition != P589_CONDITION
        ):
            raise ManifestError(f"checkpoint record {donor_id} is not exactly pinned")
    return result


def _parse_baseline(value: object) -> ExternalBaselineDeclaration:
    if not isinstance(value, Mapping):
        raise ManifestError("baseline must be an object")
    bridge = value.get("bridge_equivalent")
    if not isinstance(bridge, bool):
        raise ManifestError("baseline bridge_equivalent must be boolean")
    return ExternalBaselineDeclaration(
        name=_required_string(value, "name"),
        execution_boundary=_required_string(value, "execution_boundary"),
        bridge_equivalent=bridge,
        permitted_bridge_component=_required_string(value, "permitted_bridge_component"),
    )


def _required_string(payload: Mapping[str, Any], key: str) -> str:
    value = payload[key]
    if not isinstance(value, str) or not value:
        raise ManifestError(f"field {key} must be a non-empty string")
    return value


def _required_int(payload: Mapping[str, Any], key: str) -> int:
    value = payload[key]
    if not isinstance(value, int) or isinstance(value, bool):
        raise ManifestError(f"field {key} must be an integer")
    return value
