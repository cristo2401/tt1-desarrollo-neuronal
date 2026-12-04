"""Retrospective six-family ecology with sealed evaluation boundaries.

The four supervised archives are legacy monolithic ``torch.save`` containers.
Their bytes may be hash-verified and memory-mapped, but this module selects,
materialises and returns only historical ``train`` or ``development`` rows.  It
never resolves the sealed-test descriptors and has no validation/test exposure.
RL transitions are generated online through injected protocols; this module does
not create environments, download assets or contain sealed evaluation seeds.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, Protocol, cast, runtime_checkable

import torch
from neurodev_phase5sol.primitives import (
    PrimitiveBatch,
    PrimitiveLayout,
    PrimitiveRole,
    PrimitiveSource,
)
from torch import Tensor, nn
from torch.utils.data import Dataset

from .contracts import MODEL_DIMENSION, TOKEN_COUNT, canonical_coords, validate_primitive_batch

ECOLOGY_SCHEMA: Final = "phase5-sol1-retrospective-ecology-v1"
MANIFEST_SCHEMA: Final = "phase5-sol1-local-family-manifest-v1"
TRANSITION_SCHEMA: Final = "phase5-sol1-runtime-transition-stream-v1"
SCHEDULE_SCHEMA: Final = "phase5-sol1-williams-schedule-v1"
LEGACY_ACCESS_STATUS: Final = (
    "LEGACY_CONTAINER_MAPPED_VALIDATION_INDICES_NOT_MATERIALIZED"
)
RL_INTERNAL_DEVELOPMENT_SEED_OFFSET: Final = 1_000_003

_HISTORICAL_SCHEMA: Final = "3.5.1"
_MANIFEST_KEYS: Final = frozenset(
    {
        "schema_version",
        "scenario",
        "domain",
        "source",
        "seed",
        "input_features",
        "classes",
        "class_names",
        "primary_metric",
        "prepared_file",
        "prepared_sha256",
        "preprocessor_file",
        "preprocessor_sha256",
        "source_train_sha256",
        "split_counts",
        "train_class_counts",
        "imbalance_ratio",
        "sealed_test_descriptor",
        "manifest_hash",
    }
)


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """Hash a file with bounded memory and no format deserialisation."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


class EcologyFamily(StrEnum):
    TEXT20 = "text20"
    HAR = "har"
    K49LT = "k49lt"
    CIFAR100 = "cifar100"
    CARTPOLE = "cartpole"
    ACROBOT = "acrobot"


class EcologyExposure(StrEnum):
    """Only data exposures legal during retrospective SOL.1 development."""

    TRAIN = "TRAIN"
    INTERNAL_DEVELOPMENT = "INTERNAL_DEVELOPMENT"


class AdapterKind(StrEnum):
    TEXT_FEATURE_SET = "TEXT_FEATURE_SET"
    HAR_TEMPORAL_CHUNKS = "HAR_TEMPORAL_CHUNKS"
    K49_GRID_PATCHES = "K49_GRID_PATCHES"
    CIFAR100_GRID_PATCHES = "CIFAR100_GRID_PATCHES"
    RL_STATE_SET = "RL_STATE_SET"
    RL_TRANSITION_SEQUENCE = "RL_TRANSITION_SEQUENCE"


class ForbiddenExposureError(PermissionError):
    """A validation or test request was rejected before archive/environment access."""


@dataclass(frozen=True, slots=True)
class SupervisedFamilySpec:
    family: EcologyFamily
    domain: str
    input_features: int
    output_dimension: int
    adapter_kind: AdapterKind
    layout: PrimitiveLayout
    source_type: PrimitiveSource
    manifest_file_sha256: str
    manifest_payload_sha256: str
    prepared_sha256: str

    def __post_init__(self) -> None:
        if self.family not in {
            EcologyFamily.TEXT20,
            EcologyFamily.HAR,
            EcologyFamily.K49LT,
            EcologyFamily.CIFAR100,
        }:
            raise ValueError("supervised family spec requires a supervised family")
        if not self.domain:
            raise ValueError("domain is required")
        if self.input_features < 1 or self.output_dimension < 1:
            raise ValueError("supervised dimensions must be positive")
        for digest in (
            self.manifest_file_sha256,
            self.manifest_payload_sha256,
            self.prepared_sha256,
        ):
            if not _is_sha256(digest):
                raise ValueError("supervised SHA-256 pins must be lowercase hexadecimal")

    def to_dict(self) -> dict[str, object]:
        return {
            "family": self.family.value,
            "domain": self.domain,
            "input_features": self.input_features,
            "output_dimension": self.output_dimension,
            "adapter_kind": self.adapter_kind.value,
            "layout": self.layout.name,
            "source_type": self.source_type.name,
            "manifest_file_sha256": self.manifest_file_sha256,
            "manifest_payload_sha256": self.manifest_payload_sha256,
            "prepared_sha256": self.prepared_sha256,
        }

    def sha256(self) -> str:
        return _canonical_sha256(self.to_dict())


def reference_supervised_specs() -> tuple[SupervisedFamilySpec, ...]:
    """Pinned Phase 3.5 sources in canonical ecology order."""

    return (
        SupervisedFamilySpec(
            EcologyFamily.TEXT20,
            "text",
            4096,
            20,
            AdapterKind.TEXT_FEATURE_SET,
            PrimitiveLayout.SET,
            PrimitiveSource.LANGUAGE,
            "bccbc234e533182f5bf25dce507ec439a28a78122f4d6353d2e16c4e63c0a818",
            "71eeb384e7d7e342a06c4fcc078dbdd1fc1405002f0dda4521f8f97f940a93af",
            "835c31e99c09102559fe2f73d4fa5b011ace651da7fb5690440d3a6a25307fde",
        ),
        SupervisedFamilySpec(
            EcologyFamily.HAR,
            "time_series",
            1152,
            6,
            AdapterKind.HAR_TEMPORAL_CHUNKS,
            PrimitiveLayout.SEQUENCE,
            PrimitiveSource.TEMPORAL,
            "528fc6940361b55b3b4a97e62135327895153b963e553437d961512c6092315e",
            "5f6a03ef7b6e0113b162c8184f586f22bf6882db313cdefbed801a41af4aeaf0",
            "59801039c4fb7d4464a5644a31b19c0186a43a33c15dfffd597f76fe832b8f06",
        ),
        SupervisedFamilySpec(
            EcologyFamily.K49LT,
            "imbalanced_vision",
            784,
            49,
            AdapterKind.K49_GRID_PATCHES,
            PrimitiveLayout.GRID,
            PrimitiveSource.VISION,
            "4e867d9cf4ba654e00e4d4c161a78ad8f77d8b5f45498efaa0565ddbd1e6c2b6",
            "3005d7589823a831e7bee304fa93a90efb2fd40ee4aeb38cc0f3b45cf8ceeb5e",
            "e6e4257b5c53ba2b8e1427b38ab5673e2bc07d7c26d62e32d267962c9ea29611",
        ),
        SupervisedFamilySpec(
            EcologyFamily.CIFAR100,
            "hard_vision",
            3072,
            100,
            AdapterKind.CIFAR100_GRID_PATCHES,
            PrimitiveLayout.GRID,
            PrimitiveSource.VISION,
            "a119d85e37b7bc49e167f2de8041b9fab7d4949eeb19c73a09589ef8f49f2f95",
            "8b8279976ba6be35cfccc33a5b4a5af7d7d5c9507f63632d1d82e0a284c1281c",
            "7b7e40a2a5dbb3aac7717fd25cba11b915e9c850fba4c938e8647def178fcd5a",
        ),
    )


@dataclass(frozen=True, slots=True)
class SupervisedManifestAudit:
    spec: SupervisedFamilySpec
    manifest_path: Path
    prepared_path: Path
    preprocessor_path: Path | None
    train_count: int
    internal_development_count: int
    manifest_file_sha256: str
    manifest_payload_sha256: str
    prepared_sha256: str
    preprocessor_sha256: str | None
    prepared_verified: bool
    schema: str = MANIFEST_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != MANIFEST_SCHEMA:
            raise ValueError(f"unsupported ecology manifest schema: {self.schema}")
        if self.train_count < 1 or self.internal_development_count < 1:
            raise ValueError("both allowed supervised splits must be non-empty")
        if self.manifest_file_sha256 != self.spec.manifest_file_sha256:
            raise ValueError("manifest file SHA differs from pinned family spec")
        if self.manifest_payload_sha256 != self.spec.manifest_payload_sha256:
            raise ValueError("manifest payload SHA differs from pinned family spec")
        if self.prepared_sha256 != self.spec.prepared_sha256:
            raise ValueError("prepared SHA differs from pinned family spec")

    @property
    def allowed_split_counts(self) -> dict[EcologyExposure, int]:
        return {
            EcologyExposure.TRAIN: self.train_count,
            EcologyExposure.INTERNAL_DEVELOPMENT: self.internal_development_count,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "family_spec": self.spec.to_dict(),
            "manifest_path": str(self.manifest_path),
            "prepared_path": str(self.prepared_path),
            "preprocessor_path": (
                str(self.preprocessor_path) if self.preprocessor_path is not None else None
            ),
            "allowed_split_counts": {
                exposure.value: count for exposure, count in self.allowed_split_counts.items()
            },
            "manifest_file_sha256": self.manifest_file_sha256,
            "manifest_payload_sha256": self.manifest_payload_sha256,
            "prepared_sha256": self.prepared_sha256,
            "preprocessor_sha256": self.preprocessor_sha256,
            "prepared_verified": self.prepared_verified,
            "allowed_exposures": [exposure.value for exposure in EcologyExposure],
            "validation_exposed": False,
            "sealed_test_exposed": False,
            "legacy_access_status": LEGACY_ACCESS_STATUS,
            "confirmatory": False,
            "retrospective": True,
        }

    def sha256(self) -> str:
        return _canonical_sha256(self.to_dict())


def audit_supervised_manifest(
    data_root: Path,
    spec: SupervisedFamilySpec,
    *,
    verify_prepared: bool = True,
) -> SupervisedManifestAudit:
    """Verify pinned manifest/preprocessor and optionally stream-hash its archive."""

    manifest_path = (data_root / spec.family.value / "manifest.json").resolve()
    expected_parent = (data_root / spec.family.value).resolve()
    if manifest_path.parent != expected_parent:
        raise ValueError("manifest path escaped the family directory")
    manifest_file_sha256 = sha256_file(manifest_path)
    if manifest_file_sha256 != spec.manifest_file_sha256:
        raise ValueError(f"{spec.family.value} manifest file SHA-256 mismatch")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload = _string_object_mapping(raw, "manifest")
    if frozenset(payload) != _MANIFEST_KEYS:
        raise ValueError("historical manifest keys mismatch")
    claimed_payload_hash = _string(payload["manifest_hash"], "manifest_hash")
    unhashed = {key: value for key, value in payload.items() if key != "manifest_hash"}
    actual_payload_hash = _canonical_sha256(unhashed)
    if claimed_payload_hash != actual_payload_hash:
        raise ValueError("historical manifest canonical hash mismatch")
    if actual_payload_hash != spec.manifest_payload_sha256:
        raise ValueError("historical manifest differs from pinned payload")
    if _string(payload["schema_version"], "schema_version") != _HISTORICAL_SCHEMA:
        raise ValueError("unsupported historical manifest schema")
    if _string(payload["scenario"], "scenario") != spec.family.value:
        raise ValueError("historical scenario differs from family spec")
    if _string(payload["domain"], "domain") != spec.domain:
        raise ValueError("historical domain differs from family spec")
    if _integer(payload["input_features"], "input_features") != spec.input_features:
        raise ValueError("historical input dimension differs from family spec")
    if _integer(payload["classes"], "classes") != spec.output_dimension:
        raise ValueError("historical class count differs from family spec")
    class_names = _object_list(payload["class_names"], "class_names")
    if len(class_names) != spec.output_dimension or not all(
        isinstance(name, str) and name for name in class_names
    ):
        raise ValueError("historical class names are invalid")

    declared_prepared_sha = _string(payload["prepared_sha256"], "prepared_sha256")
    if declared_prepared_sha != spec.prepared_sha256:
        raise ValueError("manifest prepared SHA differs from pinned family spec")
    prepared_name = _safe_filename(payload["prepared_file"], "prepared_file")
    prepared_path = expected_parent / prepared_name
    if not prepared_path.is_file():
        raise FileNotFoundError(prepared_path)
    prepared_verified = False
    if verify_prepared:
        if sha256_file(prepared_path) != declared_prepared_sha:
            raise ValueError("prepared archive SHA-256 mismatch")
        prepared_verified = True

    preprocessor_path: Path | None = None
    preprocessor_sha: str | None = None
    raw_preprocessor = payload["preprocessor_file"]
    raw_preprocessor_sha = payload["preprocessor_sha256"]
    if raw_preprocessor is not None or raw_preprocessor_sha is not None:
        preprocessor_name = _safe_filename(raw_preprocessor, "preprocessor_file")
        preprocessor_sha = _string(raw_preprocessor_sha, "preprocessor_sha256")
        preprocessor_path = expected_parent / preprocessor_name
        if not preprocessor_path.is_file() or sha256_file(preprocessor_path) != preprocessor_sha:
            raise ValueError("preprocessor SHA-256 mismatch")

    raw_counts = _string_object_mapping(payload["split_counts"], "split_counts")
    if frozenset(raw_counts) != {"train", "development", "validation"}:
        raise ValueError("historical split-count keys mismatch")
    train_count = _integer(raw_counts["train"], "split_counts.train")
    development_count = _integer(raw_counts["development"], "split_counts.development")
    return SupervisedManifestAudit(
        spec=spec,
        manifest_path=manifest_path,
        prepared_path=prepared_path,
        preprocessor_path=preprocessor_path,
        train_count=train_count,
        internal_development_count=development_count,
        manifest_file_sha256=manifest_file_sha256,
        manifest_payload_sha256=actual_payload_hash,
        prepared_sha256=declared_prepared_sha,
        preprocessor_sha256=preprocessor_sha,
        prepared_verified=prepared_verified,
    )


class AllowedSupervisedDataset(Dataset[tuple[Tensor, Tensor]]):
    """Materialised rows from exactly one legal retrospective exposure."""

    def __init__(
        self,
        *,
        audit: SupervisedManifestAudit,
        exposure: EcologyExposure,
        features: Tensor,
        labels: Tensor,
        source_indices: Tensor,
        class_weights: Tensor,
    ) -> None:
        if not isinstance(exposure, EcologyExposure):
            raise ForbiddenExposureError("only TRAIN and INTERNAL_DEVELOPMENT are legal")
        if features.ndim != 2 or features.shape[1] != audit.spec.input_features:
            raise ValueError("allowed feature shape differs from family spec")
        if labels.shape != (features.shape[0],) or labels.dtype is not torch.long:
            raise ValueError("allowed labels must be int64 and align with features")
        if source_indices.shape != labels.shape or source_indices.dtype is not torch.long:
            raise ValueError("allowed source indices must be int64 and align with labels")
        if class_weights.shape != (audit.spec.output_dimension,):
            raise ValueError("class weights differ from family output dimension")
        expected = audit.allowed_split_counts[exposure]
        if len(labels) != expected:
            raise ValueError("materialised split count differs from audited manifest")
        if not features.is_floating_point() or not bool(torch.isfinite(features).all()):
            raise ValueError("allowed features must be finite floating tensors")
        if bool(((labels < 0) | (labels >= audit.spec.output_dimension)).any()):
            raise ValueError("allowed labels lie outside the family output space")
        self.audit = audit
        self.exposure = exposure
        self._features = features.contiguous()
        self._labels = labels.contiguous()
        self._source_indices = source_indices.contiguous()
        self.class_weights = class_weights.to(torch.float32).contiguous()
        if not bool(torch.isfinite(self.class_weights).all()) or bool(
            (self.class_weights <= 0.0).any()
        ):
            raise ValueError("class weights must be finite and positive")

    def __len__(self) -> int:
        return int(self._labels.shape[0])

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return self._features[index].clone(), self._labels[index].clone()

    @property
    def dataset_sha256(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.audit.prepared_sha256.encode("ascii"))
        digest.update(self.exposure.value.encode("ascii"))
        indices = self._source_indices.detach().cpu().contiguous()
        digest.update(indices.numpy().tobytes())
        return digest.hexdigest()

    def to_dict(self) -> dict[str, object]:
        return {
            "family": self.audit.spec.family.value,
            "exposure": self.exposure.value,
            "samples": len(self),
            "input_features": self.audit.spec.input_features,
            "output_dimension": self.audit.spec.output_dimension,
            "dataset_sha256": self.dataset_sha256,
            "source_manifest_sha256": self.audit.manifest_payload_sha256,
            "source_prepared_sha256": self.audit.prepared_sha256,
            "legacy_access_status": LEGACY_ACCESS_STATUS,
            "validation_exposed": False,
            "sealed_test_exposed": False,
            "confirmatory": False,
        }


def load_allowed_supervised_split(
    audit: SupervisedManifestAudit,
    exposure: EcologyExposure,
) -> AllowedSupervisedDataset:
    """Map a verified legacy archive and clone only one allowed split.

    ``mmap=True`` avoids eagerly reading the monolithic feature storage.  We access
    only the two legal index tensors to check their disjointness, then select and
    clone the requested rows.  The validation index tensor is never selected,
    inspected or returned.
    """

    if not isinstance(exposure, EcologyExposure):
        raise ForbiddenExposureError("only TRAIN and INTERNAL_DEVELOPMENT are legal")
    if not audit.prepared_verified:
        raise RuntimeError("prepared SHA must be verified before archive mapping")
    loaded = torch.load(
        audit.prepared_path,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    payload = _string_object_mapping(loaded, "prepared archive")
    if _string(payload.get("schema_version"), "schema_version") != _HISTORICAL_SCHEMA:
        raise ValueError("prepared archive schema mismatch")
    if _string(payload.get("scenario"), "scenario") != audit.spec.family.value:
        raise ValueError("prepared archive scenario mismatch")
    features = _tensor(payload.get("features"), "features")
    labels = _tensor(payload.get("labels"), "labels")
    class_weights = _tensor(payload.get("class_weights"), "class_weights")
    splits = _string_object_mapping(payload.get("splits"), "splits")

    train_indices = _allowed_indices(splits, "train", audit.train_count, len(features))
    development_indices = _allowed_indices(
        splits,
        "development",
        audit.internal_development_count,
        len(features),
    )
    if bool(torch.isin(train_indices, development_indices).any()):
        raise ValueError("allowed historical splits overlap")
    selected = (
        train_indices if exposure is EcologyExposure.TRAIN else development_indices
    )
    if features.ndim != 2 or features.shape[1] != audit.spec.input_features:
        raise ValueError("prepared feature shape differs from family spec")
    if labels.shape != (features.shape[0],):
        raise ValueError("prepared labels do not align with features")
    selected_features = features.index_select(0, selected).to(torch.float32).clone()
    selected_labels = labels.index_select(0, selected).to(torch.long).clone()
    selected_indices = selected.clone()
    selected_weights = class_weights.to(torch.float32).clone()
    del payload, loaded, features, labels, class_weights, splits
    return AllowedSupervisedDataset(
        audit=audit,
        exposure=exposure,
        features=selected_features,
        labels=selected_labels,
        source_indices=selected_indices,
        class_weights=selected_weights,
    )


class FreshPrimitiveAdapter(nn.Module):
    """Base class for non-heritable, per-interface sensory projections."""

    family: EcologyFamily
    layout: PrimitiveLayout
    source_type: PrimitiveSource
    input_features: int

    def _finish(self, values: Tensor, valid: Tensor | None = None) -> PrimitiveBatch:
        if values.ndim != 3 or tuple(values.shape[1:]) != (TOKEN_COUNT, MODEL_DIMENSION):
            raise ValueError("fresh adapter must emit [batch, 8, 48]")
        if not values.is_floating_point() or not bool(torch.isfinite(values).all()):
            raise ValueError("fresh adapter output must be finite and floating")
        if valid is None:
            valid = torch.ones(
                (values.shape[0], TOKEN_COUNT),
                dtype=torch.bool,
                device=values.device,
            )
        if valid.shape != (values.shape[0], TOKEN_COUNT) or valid.dtype is not torch.bool:
            raise ValueError("adapter valid mask must be boolean [batch, 8]")
        values = values.masked_fill(~valid.unsqueeze(-1), 0.0)
        reliability = valid.unsqueeze(-1).to(values.dtype)
        batch = PrimitiveBatch(
            values=values,
            valid=valid,
            role=torch.full_like(valid, int(PrimitiveRole.PHENOTYPE), dtype=torch.long),
            layout=torch.full_like(valid, int(self.layout), dtype=torch.long),
            coords=canonical_coords(self.layout, values.shape[0], like=values),
            source_type=torch.full_like(valid, int(self.source_type), dtype=torch.long),
            reliability=reliability,
        )
        validate_primitive_batch(batch)
        return batch


class TextSetAdapter(FreshPrimitiveAdapter):
    family = EcologyFamily.TEXT20
    layout = PrimitiveLayout.SET
    source_type = PrimitiveSource.LANGUAGE
    input_features = 4096

    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(self.input_features // TOKEN_COUNT, MODEL_DIMENSION)

    def forward(self, observations: Tensor, valid: Tensor | None = None) -> PrimitiveBatch:
        _validate_flat_observations(observations, self.input_features)
        if valid is not None:
            raise ValueError("text adapter does not accept a caller mask")
        chunks = observations.to(torch.float32).reshape(observations.shape[0], TOKEN_COUNT, -1)
        return self._finish(cast(Tensor, self.projection(chunks)))


class HARTemporalAdapter(FreshPrimitiveAdapter):
    family = EcologyFamily.HAR
    layout = PrimitiveLayout.SEQUENCE
    source_type = PrimitiveSource.TEMPORAL
    input_features = 9 * 128

    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(9 * 16, MODEL_DIMENSION)

    def forward(self, observations: Tensor, valid: Tensor | None = None) -> PrimitiveBatch:
        _validate_flat_observations(observations, self.input_features)
        if valid is not None:
            raise ValueError("HAR adapter does not accept a caller mask")
        series = observations.to(torch.float32).reshape(observations.shape[0], 9, 128)
        chronological = series.reshape(observations.shape[0], 9, TOKEN_COUNT, 16)
        tokens = chronological.permute(0, 2, 1, 3).reshape(observations.shape[0], TOKEN_COUNT, -1)
        return self._finish(cast(Tensor, self.projection(tokens)))


class GridPatchAdapter(FreshPrimitiveAdapter):
    channels: int
    height: int
    width: int

    def __init__(self, *, channels: int, height: int, width: int) -> None:
        super().__init__()
        if height % 2 != 0 or width % 4 != 0:
            raise ValueError("grid dimensions must divide into a 2x4 primitive grid")
        self.channels = channels
        self.height = height
        self.width = width
        patch_features = channels * (height // 2) * (width // 4)
        self.projection = nn.Linear(patch_features, MODEL_DIMENSION)

    def forward(self, observations: Tensor, valid: Tensor | None = None) -> PrimitiveBatch:
        _validate_flat_observations(observations, self.input_features)
        if valid is not None:
            raise ValueError("grid adapter does not accept a caller mask")
        images = observations.to(torch.float32).reshape(
            observations.shape[0], self.channels, self.height, self.width
        )
        patches = images.unfold(2, self.height // 2, self.height // 2).unfold(
            3, self.width // 4, self.width // 4
        )
        tokens = patches.permute(0, 2, 3, 1, 4, 5).reshape(
            observations.shape[0], TOKEN_COUNT, -1
        )
        return self._finish(cast(Tensor, self.projection(tokens)))


class K49GridAdapter(GridPatchAdapter):
    family = EcologyFamily.K49LT
    layout = PrimitiveLayout.GRID
    source_type = PrimitiveSource.VISION
    input_features = 28 * 28

    def __init__(self) -> None:
        super().__init__(channels=1, height=28, width=28)


class CIFAR100GridAdapter(GridPatchAdapter):
    family = EcologyFamily.CIFAR100
    layout = PrimitiveLayout.GRID
    source_type = PrimitiveSource.VISION
    input_features = 3 * 32 * 32

    def __init__(self) -> None:
        super().__init__(channels=3, height=32, width=32)


class RLStateSetAdapter(FreshPrimitiveAdapter):
    family = EcologyFamily.CARTPOLE
    layout = PrimitiveLayout.SET
    source_type = PrimitiveSource.CONTROL

    def __init__(self, observation_dimension: int = 4) -> None:
        super().__init__()
        if not 1 <= observation_dimension <= TOKEN_COUNT:
            raise ValueError("set-state dimension must lie in [1, 8]")
        self.input_features = observation_dimension
        self.projection = nn.Linear(1, MODEL_DIMENSION)
        self.slot_embedding = nn.Parameter(torch.empty(TOKEN_COUNT, MODEL_DIMENSION))
        nn.init.normal_(self.slot_embedding, mean=0.0, std=0.02)

    def forward(self, observations: Tensor, valid: Tensor | None = None) -> PrimitiveBatch:
        _validate_flat_observations(observations, self.input_features)
        if valid is not None:
            raise ValueError("set-state adapter derives its validity mask")
        scalars = torch.zeros(
            (observations.shape[0], TOKEN_COUNT, 1),
            dtype=torch.float32,
            device=observations.device,
        )
        scalars[:, : self.input_features, 0] = observations.to(torch.float32)
        mask = torch.zeros(
            (observations.shape[0], TOKEN_COUNT),
            dtype=torch.bool,
            device=observations.device,
        )
        mask[:, : self.input_features] = True
        projected = cast(Tensor, self.projection(scalars)) + self.slot_embedding.unsqueeze(0)
        return self._finish(projected, mask)


class RLTransitionSequenceAdapter(FreshPrimitiveAdapter):
    family = EcologyFamily.ACROBOT
    layout = PrimitiveLayout.SEQUENCE
    source_type = PrimitiveSource.CONTROL

    def __init__(self, observation_dimension: int = 6) -> None:
        super().__init__()
        if observation_dimension < 1:
            raise ValueError("sequence-state dimension must be positive")
        self.input_features = observation_dimension
        self.projection = nn.Linear(observation_dimension, MODEL_DIMENSION)

    def forward(self, observations: Tensor, valid: Tensor | None = None) -> PrimitiveBatch:
        if (
            observations.ndim != 3
            or observations.shape[1] != TOKEN_COUNT
            or observations.shape[2] != self.input_features
        ):
            raise ValueError("RL sequence observations must be [batch, 8, state_dimension]")
        if not observations.is_floating_point() or not bool(torch.isfinite(observations).all()):
            raise ValueError("RL sequence observations must be finite and floating")
        return self._finish(cast(Tensor, self.projection(observations.to(torch.float32))), valid)


class FreshTaskHead(nn.Module):
    """Per-interface head, deliberately instantiated outside every genome."""

    def __init__(self, output_dimension: int) -> None:
        super().__init__()
        if output_dimension < 1:
            raise ValueError("head output dimension must be positive")
        self.output_dimension = output_dimension
        self.norm = nn.LayerNorm(MODEL_DIMENSION)
        self.linear = nn.Linear(MODEL_DIMENSION, output_dimension)

    def forward(self, hidden: Tensor, valid: Tensor) -> Tensor:
        if hidden.ndim != 3 or tuple(hidden.shape[1:]) != (TOKEN_COUNT, MODEL_DIMENSION):
            raise ValueError("fresh head requires hidden [batch, 8, 48]")
        if valid.shape != hidden.shape[:2] or valid.dtype is not torch.bool:
            raise ValueError("fresh head requires boolean valid [batch, 8]")
        if not bool(valid.any(dim=1).all()):
            raise ValueError("fresh head requires one valid token per example")
        weights = valid.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return cast(Tensor, self.linear(self.norm(pooled)))


class FreshEcologyInterface(nn.Module):
    """Fresh sensory adapter and task head; neither object belongs to a genome."""

    def __init__(
        self,
        *,
        family: EcologyFamily,
        adapter: FreshPrimitiveAdapter,
        head: FreshTaskHead,
        initialization_seed: int,
    ) -> None:
        super().__init__()
        self.family = family
        self.adapter = adapter
        self.head = head
        self.initialization_seed = initialization_seed

    def encode(self, observations: Tensor, valid: Tensor | None = None) -> PrimitiveBatch:
        return cast(PrimitiveBatch, self.adapter(observations, valid))

    def readout(self, hidden: Tensor, valid: Tensor) -> Tensor:
        return cast(Tensor, self.head(hidden, valid))

    def assert_disjoint_from(self, inherited_parameters: Iterable[nn.Parameter]) -> None:
        inherited_ids = {id(parameter) for parameter in inherited_parameters}
        fresh_ids = {id(parameter) for parameter in self.parameters()}
        if inherited_ids & fresh_ids:
            raise RuntimeError("fresh ecology interface overlaps inherited/genome parameters")

    @property
    def state_sha256(self) -> str:
        digest = hashlib.sha256()
        for name, tensor in sorted(self.state_dict().items()):
            value = tensor.detach().cpu().contiguous()
            digest.update(name.encode("utf-8"))
            digest.update(str(value.dtype).encode("ascii"))
            digest.update(str(tuple(value.shape)).encode("ascii"))
            digest.update(value.numpy().tobytes())
        return digest.hexdigest()

    def to_dict(self) -> dict[str, object]:
        return {
            "family": self.family.value,
            "adapter": type(self.adapter).__name__,
            "layout": self.adapter.layout.name,
            "source_type": self.adapter.source_type.name,
            "input_shape": self._input_shape(),
            "primitive_shape": [TOKEN_COUNT, MODEL_DIMENSION],
            "head_output_dimension": self.head.output_dimension,
            "initialization_seed": self.initialization_seed,
            "state_sha256": self.state_sha256,
            "adapter_fresh": True,
            "head_fresh": True,
            "inside_genome": False,
        }

    def _input_shape(self) -> list[int | str]:
        if isinstance(self.adapter, RLTransitionSequenceAdapter):
            return [TOKEN_COUNT, self.adapter.input_features]
        return [self.adapter.input_features]


class FreshEcologyHeads(nn.Module):
    """All six task heads, fresh and explicitly disjoint from inherited state."""

    def __init__(self, *, initialization_seed: int) -> None:
        super().__init__()
        if isinstance(initialization_seed, bool) or not isinstance(initialization_seed, int):
            raise TypeError("multi-head seed must be an integer")
        if initialization_seed < 0:
            raise ValueError("multi-head seed must be non-negative")
        output_dimensions = {
            EcologyFamily.TEXT20: 20,
            EcologyFamily.HAR: 6,
            EcologyFamily.K49LT: 49,
            EcologyFamily.CIFAR100: 100,
            EcologyFamily.CARTPOLE: 2,
            EcologyFamily.ACROBOT: 3,
        }
        self.initialization_seed = initialization_seed
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(initialization_seed)
            self.heads = nn.ModuleDict(
                {
                    family.value: FreshTaskHead(output_dimensions[family])
                    for family in EcologyFamily
                }
            )

    def forward(self, family: EcologyFamily, hidden: Tensor, valid: Tensor) -> Tensor:
        if not isinstance(family, EcologyFamily):
            raise TypeError("multi-head readout requires a known ecology family")
        head = cast(FreshTaskHead, self.heads[family.value])
        return cast(Tensor, head(hidden, valid))

    def assert_disjoint_from(self, inherited_parameters: Iterable[nn.Parameter]) -> None:
        inherited_ids = {id(parameter) for parameter in inherited_parameters}
        if inherited_ids & {id(parameter) for parameter in self.parameters()}:
            raise RuntimeError("fresh ecology heads overlap inherited/genome parameters")

    @property
    def state_sha256(self) -> str:
        digest = hashlib.sha256()
        for name, tensor in sorted(self.state_dict().items()):
            value = tensor.detach().cpu().contiguous()
            digest.update(name.encode("utf-8"))
            digest.update(str(value.dtype).encode("ascii"))
            digest.update(str(tuple(value.shape)).encode("ascii"))
            digest.update(value.numpy().tobytes())
        return digest.hexdigest()

    def to_dict(self) -> dict[str, object]:
        return {
            "initialization_seed": self.initialization_seed,
            "heads": {
                family.value: cast(FreshTaskHead, self.heads[family.value]).output_dimension
                for family in EcologyFamily
            },
            "state_sha256": self.state_sha256,
            "head_fresh": True,
            "inside_genome": False,
        }


def make_fresh_interface(family: EcologyFamily, *, seed: int) -> FreshEcologyInterface:
    """Instantiate a paired, reproducible but storage-independent fresh interface."""

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("interface seed must be a non-negative integer")
    output_dimensions = {
        EcologyFamily.TEXT20: 20,
        EcologyFamily.HAR: 6,
        EcologyFamily.K49LT: 49,
        EcologyFamily.CIFAR100: 100,
        EcologyFamily.CARTPOLE: 2,
        EcologyFamily.ACROBOT: 3,
    }
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if family is EcologyFamily.TEXT20:
            adapter: FreshPrimitiveAdapter = TextSetAdapter()
        elif family is EcologyFamily.HAR:
            adapter = HARTemporalAdapter()
        elif family is EcologyFamily.K49LT:
            adapter = K49GridAdapter()
        elif family is EcologyFamily.CIFAR100:
            adapter = CIFAR100GridAdapter()
        elif family is EcologyFamily.CARTPOLE:
            adapter = RLStateSetAdapter(4)
        elif family is EcologyFamily.ACROBOT:
            adapter = RLTransitionSequenceAdapter(6)
        else:  # pragma: no cover - EcologyFamily is closed.
            raise ValueError(f"unsupported ecology family: {family}")
        head = FreshTaskHead(output_dimensions[family])
    return FreshEcologyInterface(
        family=family,
        adapter=adapter,
        head=head,
        initialization_seed=seed,
    )


@dataclass(frozen=True, slots=True)
class RLEnvironmentSpec:
    family: EcologyFamily
    environment_id: str
    observation_dimension: int
    action_count: int
    maximum_episode_steps: int
    adapter_kind: AdapterKind
    layout: PrimitiveLayout
    source_config_file: str
    source_config_sha256: str

    def __post_init__(self) -> None:
        if self.family not in {EcologyFamily.CARTPOLE, EcologyFamily.ACROBOT}:
            raise ValueError("RL environment spec requires an RL family")
        if not self.environment_id or not self.source_config_file:
            raise ValueError("RL environment and source config are required")
        if (
            self.observation_dimension < 1
            or self.action_count < 2
            or self.maximum_episode_steps < 1
        ):
            raise ValueError("RL dimensions and horizon must be positive")
        if not _is_sha256(self.source_config_sha256):
            raise ValueError("RL source config SHA-256 must be lowercase hexadecimal")

    def to_dict(self) -> dict[str, object]:
        return {
            "family": self.family.value,
            "environment_id": self.environment_id,
            "observation_dimension": self.observation_dimension,
            "action_count": self.action_count,
            "maximum_episode_steps": self.maximum_episode_steps,
            "adapter_kind": self.adapter_kind.value,
            "layout": self.layout.name,
            "source_type": PrimitiveSource.CONTROL.name,
            "source_config_file": self.source_config_file,
            "source_config_sha256": self.source_config_sha256,
            "stream_generation": "RUNTIME_ONLY",
            "downloads_permitted": False,
        }

    def sha256(self) -> str:
        return _canonical_sha256(self.to_dict())


def reference_rl_specs() -> tuple[RLEnvironmentSpec, ...]:
    return (
        RLEnvironmentSpec(
            EcologyFamily.CARTPOLE,
            "CartPole-v1",
            4,
            2,
            500,
            AdapterKind.RL_STATE_SET,
            PrimitiveLayout.SET,
            "cartpole.yaml",
            "1e94667bc12dcd05064093dd231972a20a604b25fa5056d0ad58ea2795070d65",
        ),
        RLEnvironmentSpec(
            EcologyFamily.ACROBOT,
            "Acrobot-v1",
            6,
            3,
            500,
            AdapterKind.RL_TRANSITION_SEQUENCE,
            PrimitiveLayout.SEQUENCE,
            "acrobot.yaml",
            "df8947d8c9fe4414ebf31962a01c0889390ce4afe169f3b1036b41715fd7511b",
        ),
    )


@dataclass(frozen=True, slots=True)
class RLSpecAudit:
    spec: RLEnvironmentSpec
    source_path: Path
    source_sha256: str

    def __post_init__(self) -> None:
        if self.source_sha256 != self.spec.source_config_sha256:
            raise ValueError("RL source spec differs from pinned SHA-256")

    def to_dict(self) -> dict[str, object]:
        return {
            "spec": self.spec.to_dict(),
            "source_path": str(self.source_path),
            "source_sha256": self.source_sha256,
            "source_parsed": False,
            "sealed_evaluation_fields_exposed": False,
        }


def audit_rl_spec(config_root: Path, spec: RLEnvironmentSpec) -> RLSpecAudit:
    path = (config_root / spec.source_config_file).resolve()
    if path.parent != config_root.resolve():
        raise ValueError("RL source config escaped its directory")
    actual = sha256_file(path)
    if actual != spec.source_config_sha256:
        raise ValueError(f"{spec.family.value} RL source config SHA-256 mismatch")
    return RLSpecAudit(spec, path, actual)


@runtime_checkable
class RLEnvironmentProtocol(Protocol):
    """Minimal Gym-like interface; environment construction stays with the caller."""

    def reset(self, *, seed: int) -> tuple[object, Mapping[str, object]]: ...

    def step(self, action: int) -> tuple[object, float, bool, bool, Mapping[str, object]]: ...

    def close(self) -> None: ...


class RLPolicyProtocol(Protocol):
    def __call__(self, observation: Tensor, action_count: int, generator: torch.Generator) -> int: ...


@dataclass(frozen=True, slots=True)
class TransitionRecord:
    observation: tuple[float, ...]
    action: int
    reward: float
    next_observation: tuple[float, ...]
    terminated: bool
    truncated: bool
    episode_index: int
    timestep: int

    def __post_init__(self) -> None:
        numeric = (*self.observation, self.reward, *self.next_observation)
        if not self.observation or len(self.observation) != len(self.next_observation):
            raise ValueError("transition observations must have one matching dimension")
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError("transition values must be finite")
        if self.action < 0 or self.episode_index < 0 or self.timestep < 0:
            raise ValueError("transition indices must be non-negative")

    def to_dict(self) -> dict[str, object]:
        return {
            "observation": list(self.observation),
            "action": self.action,
            "reward": self.reward,
            "next_observation": list(self.next_observation),
            "terminated": self.terminated,
            "truncated": self.truncated,
            "episode_index": self.episode_index,
            "timestep": self.timestep,
        }


class RLTransitionDataset(Dataset[dict[str, Tensor]]):
    def __init__(
        self,
        *,
        spec: RLEnvironmentSpec,
        exposure: EcologyExposure,
        base_seed: int,
        generation_seed: int,
        records: tuple[TransitionRecord, ...],
    ) -> None:
        if not isinstance(exposure, EcologyExposure):
            raise ForbiddenExposureError("RL streams allow only TRAIN or INTERNAL_DEVELOPMENT")
        if not records:
            raise ValueError("RL transition stream must be non-empty")
        if any(len(record.observation) != spec.observation_dimension for record in records):
            raise ValueError("RL transition dimension differs from environment spec")
        if any(record.action >= spec.action_count for record in records):
            raise ValueError("RL transition action differs from environment spec")
        self.spec = spec
        self.exposure = exposure
        self.base_seed = base_seed
        self.generation_seed = generation_seed
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        record = self.records[index]
        return {
            "observation": torch.tensor(record.observation, dtype=torch.float32),
            "action": torch.tensor(record.action, dtype=torch.long),
            "reward": torch.tensor(record.reward, dtype=torch.float32),
            "next_observation": torch.tensor(record.next_observation, dtype=torch.float32),
            "terminated": torch.tensor(record.terminated, dtype=torch.bool),
            "truncated": torch.tensor(record.truncated, dtype=torch.bool),
        }

    @property
    def stream_sha256(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.spec.sha256().encode("ascii"))
        digest.update(self.exposure.value.encode("ascii"))
        digest.update(str(self.generation_seed).encode("ascii"))
        for record in self.records:
            digest.update(_canonical_json(record.to_dict()).encode("utf-8"))
        return digest.hexdigest()

    def observations(self) -> Tensor:
        return torch.tensor(
            [record.observation for record in self.records],
            dtype=torch.float32,
        )

    def sequence_windows(self, *, window: int = TOKEN_COUNT) -> tuple[Tensor, Tensor]:
        """Return causal, left-padded windows without crossing episode boundaries."""

        if window != TOKEN_COUNT:
            raise ValueError("SOL.1 RL sequence windows are fixed at eight transitions")
        values = torch.zeros(
            (len(self.records), TOKEN_COUNT, self.spec.observation_dimension),
            dtype=torch.float32,
        )
        valid = torch.zeros((len(self.records), TOKEN_COUNT), dtype=torch.bool)
        episode_history: dict[int, list[tuple[float, ...]]] = {}
        for index, record in enumerate(self.records):
            history = episode_history.setdefault(record.episode_index, [])
            history.append(record.observation)
            selected = history[-TOKEN_COUNT:]
            start = TOKEN_COUNT - len(selected)
            values[index, start:] = torch.tensor(selected, dtype=torch.float32)
            valid[index, start:] = True
        return values, valid

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": TRANSITION_SCHEMA,
            "environment_spec_sha256": self.spec.sha256(),
            "family": self.spec.family.value,
            "exposure": self.exposure.value,
            "base_seed": self.base_seed,
            "generation_seed": self.generation_seed,
            "transitions": len(self),
            "episodes": len({record.episode_index for record in self.records}),
            "stream_sha256": self.stream_sha256,
            "generated_at_runtime": True,
            "downloaded": False,
            "validation_exposed": False,
            "sealed_test_exposed": False,
            "confirmatory": False,
        }


def collect_transition_stream(
    environment_factory: Callable[[], RLEnvironmentProtocol],
    policy: RLPolicyProtocol,
    spec: RLEnvironmentSpec,
    *,
    exposure: EcologyExposure,
    episodes: int,
    seed: int,
) -> RLTransitionDataset:
    """Generate an allowed transition stream only when explicitly executed."""

    if not isinstance(exposure, EcologyExposure):
        raise ForbiddenExposureError("RL streams allow only TRAIN or INTERNAL_DEVELOPMENT")
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError("RL stream episode count must be positive")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("RL stream seed must be a non-negative integer")
    generation_seed = derive_rl_stream_seed(seed, exposure)
    generator = torch.Generator().manual_seed(generation_seed)
    environment = environment_factory()
    if not isinstance(environment, RLEnvironmentProtocol):
        raise TypeError("environment does not implement RLEnvironmentProtocol")
    records: list[TransitionRecord] = []
    try:
        for episode_index in range(episodes):
            raw_observation, _ = environment.reset(seed=generation_seed + episode_index)
            observation = _observation_tuple(raw_observation, spec.observation_dimension)
            ended = False
            for timestep in range(spec.maximum_episode_steps):
                observation_tensor = torch.tensor(observation, dtype=torch.float32)
                action = policy(observation_tensor.clone(), spec.action_count, generator)
                if isinstance(action, bool) or not isinstance(action, int):
                    raise TypeError("RL policy action must be an integer")
                if not 0 <= action < spec.action_count:
                    raise ValueError("RL policy action lies outside the environment action space")
                raw_next, reward, terminated, truncated, _ = environment.step(action)
                next_observation = _observation_tuple(raw_next, spec.observation_dimension)
                record = TransitionRecord(
                    observation=observation,
                    action=action,
                    reward=float(reward),
                    next_observation=next_observation,
                    terminated=bool(terminated),
                    truncated=bool(truncated),
                    episode_index=episode_index,
                    timestep=timestep,
                )
                records.append(record)
                observation = next_observation
                if record.terminated or record.truncated:
                    ended = True
                    break
            if not ended:
                raise RuntimeError("RL environment exceeded its declared episode horizon")
    finally:
        environment.close()
    return RLTransitionDataset(
        spec=spec,
        exposure=exposure,
        base_seed=seed,
        generation_seed=generation_seed,
        records=tuple(records),
    )


def derive_rl_stream_seed(base_seed: int, exposure: EcologyExposure) -> int:
    """Reserve disjoint deterministic namespaces for the two legal RL streams."""

    if not isinstance(exposure, EcologyExposure):
        raise ForbiddenExposureError("RL streams allow only TRAIN or INTERNAL_DEVELOPMENT")
    if isinstance(base_seed, bool) or not isinstance(base_seed, int) or base_seed < 0:
        raise ValueError("RL stream base seed must be a non-negative integer")
    offset = (
        0
        if exposure is EcologyExposure.TRAIN
        else RL_INTERNAL_DEVELOPMENT_SEED_OFFSET
    )
    return base_seed + offset


_CANONICAL_FAMILIES: Final = tuple(EcologyFamily)


@dataclass(frozen=True, slots=True)
class CounterbalancedSchedule:
    row_index: int
    family_order: tuple[EcologyFamily, ...]
    schema: str = SCHEDULE_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != SCHEDULE_SCHEMA:
            raise ValueError(f"unsupported schedule schema: {self.schema}")
        if not 0 <= self.row_index < len(_CANONICAL_FAMILIES):
            raise ValueError("counterbalance row lies outside the preregistered square")
        if len(self.family_order) != len(_CANONICAL_FAMILIES) or set(
            self.family_order
        ) != set(_CANONICAL_FAMILIES):
            raise ValueError("counterbalanced schedule must contain every family exactly once")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "algorithm": "EVEN_WILLIAMS_LATIN_SQUARE",
            "row_index": self.row_index,
            "family_order": [family.value for family in self.family_order],
        }

    def sha256(self) -> str:
        return _canonical_sha256(self.to_dict())


def counterbalanced_schedule(row_index: int) -> CounterbalancedSchedule:
    """One row of an even Williams square (position and carry-over balanced)."""

    size = len(_CANONICAL_FAMILIES)
    if isinstance(row_index, bool) or not isinstance(row_index, int):
        raise TypeError("counterbalance row must be an integer")
    if not 0 <= row_index < size:
        raise ValueError("counterbalance row lies outside the preregistered square")
    base_indices = (0, 1, 5, 2, 4, 3)
    order = tuple(_CANONICAL_FAMILIES[(index + row_index) % size] for index in base_indices)
    return CounterbalancedSchedule(row_index, order)


def counterbalanced_schedules() -> tuple[CounterbalancedSchedule, ...]:
    return tuple(counterbalanced_schedule(index) for index in range(len(_CANONICAL_FAMILIES)))


@dataclass(frozen=True, slots=True)
class RetrospectiveEcologySuite:
    supervised: tuple[SupervisedManifestAudit, ...]
    reinforcement_learning: tuple[RLSpecAudit, ...]
    schema: str = ECOLOGY_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != ECOLOGY_SCHEMA:
            raise ValueError(f"unsupported ecology schema: {self.schema}")
        families = tuple(audit.spec.family for audit in self.supervised) + tuple(
            audit.spec.family for audit in self.reinforcement_learning
        )
        if families != _CANONICAL_FAMILIES:
            raise ValueError("retrospective ecology must contain six families in canonical order")

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": self.schema,
            "status": "RETROSPECTIVE_CONTAMINATED_LOCAL_DISCOVERY",
            "families": [family.value for family in _CANONICAL_FAMILIES],
            "allowed_exposures": [exposure.value for exposure in EcologyExposure],
            "supervised": [audit.to_dict() for audit in self.supervised],
            "reinforcement_learning": [
                audit.to_dict() for audit in self.reinforcement_learning
            ],
            "counterbalanced_schedule_hashes": [
                schedule.sha256() for schedule in counterbalanced_schedules()
            ],
            "legacy_access_status": LEGACY_ACCESS_STATUS,
            "validation_exposed": False,
            "sealed_test_exposed": False,
            "confirmatory": False,
        }
        payload["suite_sha256"] = _canonical_sha256(payload)
        return payload

    def sha256(self) -> str:
        payload = self.to_dict().copy()
        digest = cast(str, payload.pop("suite_sha256"))
        if _canonical_sha256(payload) != digest:
            raise RuntimeError("ecology suite hash construction failed")
        return digest


def build_retrospective_ecology(
    data_root: Path,
    rl_config_root: Path,
    *,
    verify_prepared: bool = True,
) -> RetrospectiveEcologySuite:
    supervised = tuple(
        audit_supervised_manifest(data_root, spec, verify_prepared=verify_prepared)
        for spec in reference_supervised_specs()
    )
    reinforcement_learning = tuple(
        audit_rl_spec(rl_config_root, spec) for spec in reference_rl_specs()
    )
    return RetrospectiveEcologySuite(supervised, reinforcement_learning)


def _validate_flat_observations(observations: Tensor, input_features: int) -> None:
    if observations.ndim != 2 or observations.shape[1] != input_features:
        raise ValueError(f"observations must be [batch, {input_features}]")
    if observations.shape[0] < 1:
        raise ValueError("observation batch must be non-empty")
    if not observations.is_floating_point() or not bool(torch.isfinite(observations).all()):
        raise ValueError("observations must be finite and floating")


def _allowed_indices(
    splits: Mapping[str, object],
    name: str,
    expected_count: int,
    total: int,
) -> Tensor:
    indices = _tensor(splits.get(name), f"splits.{name}")
    if indices.ndim != 1 or indices.dtype is not torch.long:
        raise ValueError(f"splits.{name} must be an int64 vector")
    if len(indices) != expected_count:
        raise ValueError(f"splits.{name} count differs from manifest")
    if len(indices) != len(torch.unique(indices)):
        raise ValueError(f"splits.{name} contains duplicate rows")
    if bool(((indices < 0) | (indices >= total)).any()):
        raise ValueError(f"splits.{name} contains out-of-range rows")
    return indices


def _observation_tuple(value: object, expected_dimension: int) -> tuple[float, ...]:
    tensor = torch.as_tensor(value, dtype=torch.float32).reshape(-1)
    if tensor.shape != (expected_dimension,) or not bool(torch.isfinite(tensor).all()):
        raise ValueError("RL observation differs from the environment spec")
    return tuple(float(item) for item in tensor.tolist())


def _safe_filename(value: object, name: str) -> str:
    filename = _string(value, name)
    if Path(filename).name != filename or filename in {"", ".", ".."}:
        raise ValueError(f"{name} must be a local filename")
    return filename


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(f"{name} must be a non-empty string")
    return value


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    return value


def _object_list(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a list")
    return cast(list[object], value)


def _string_object_mapping(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise TypeError(f"{name} must be an object with string keys")
    return cast(dict[str, object], value)


def _tensor(value: object, name: str) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a tensor")
    return value
