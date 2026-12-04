#!/usr/bin/env python3
"""Strict reproducibility audit for the six canonical V12 SOL_FULL_T2 reruns."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import TypeAlias, cast

JsonValue: TypeAlias = (
    None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]
)

SEEDS = (50_901, 50_902, 50_903, 50_904, 50_905, 50_906)
CONDITION = "SOL_FULL_T2"
EXCLUDED_PAYLOAD_PATHS = ("runtime", "resources.wall_seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_v12_rerun(canonical_root: Path, rerun_root: Path) -> dict[str, JsonValue]:
    """Compare exact checkpoint bytes and a narrowly filtered scientific payload."""

    rows: list[JsonValue] = []
    all_match = True
    expected_stems = {f"{seed}_{CONDITION}" for seed in SEEDS}
    observed_stems = {
        path.stem
        for path in rerun_root.glob(f"*_{CONDITION}.json")
        if not path.name.endswith(".sha256.json")
    }
    unexpected = sorted(observed_stems - expected_stems)
    missing = sorted(expected_stems - observed_stems)
    if unexpected or missing:
        all_match = False

    for seed in SEEDS:
        stem = f"{seed}_{CONDITION}"
        canonical_json = canonical_root / f"{stem}.json"
        rerun_json = rerun_root / f"{stem}.json"
        canonical_checkpoint = canonical_root / f"{stem}.pt"
        rerun_checkpoint = rerun_root / f"{stem}.pt"
        required = (
            canonical_json,
            rerun_json,
            canonical_checkpoint,
            rerun_checkpoint,
        )
        absent = [str(path) for path in required if not path.is_file()]
        if absent:
            rows.append(
                {
                    "seed": seed,
                    "status": "MISSING_REQUIRED_FILE",
                    "missing": [cast(JsonValue, item) for item in absent],
                }
            )
            all_match = False
            continue

        canonical_payload = _load_object(canonical_json)
        rerun_payload = _load_object(rerun_json)
        _validate_identity(canonical_payload, seed, canonical_json)
        _validate_identity(rerun_payload, seed, rerun_json)
        canonical_scientific = _scientific_payload(canonical_payload)
        rerun_scientific = _scientific_payload(rerun_payload)
        payload_differences = _differences(canonical_scientific, rerun_scientific)
        canonical_checkpoint_sha = sha256_file(canonical_checkpoint)
        rerun_checkpoint_sha = sha256_file(rerun_checkpoint)
        canonical_sidecar = _verify_sidecar(canonical_checkpoint)
        rerun_sidecar = _verify_sidecar(rerun_checkpoint)
        checkpoint_match = canonical_checkpoint_sha == rerun_checkpoint_sha
        payload_match = not payload_differences
        row_match = (
            checkpoint_match
            and payload_match
            and bool(canonical_sidecar["valid"])
            and bool(rerun_sidecar["valid"])
        )
        all_match = all_match and row_match
        rows.append(
            {
                "seed": seed,
                "status": "MATCH" if row_match else "MISMATCH",
                "checkpoint_byte_exact": checkpoint_match,
                "canonical_checkpoint_sha256": canonical_checkpoint_sha,
                "rerun_checkpoint_sha256": rerun_checkpoint_sha,
                "canonical_checkpoint_sidecar": canonical_sidecar,
                "rerun_checkpoint_sidecar": rerun_sidecar,
                "scientific_payload_match": payload_match,
                "canonical_scientific_payload_sha256": _json_sha256(
                    canonical_scientific
                ),
                "rerun_scientific_payload_sha256": _json_sha256(rerun_scientific),
                "scientific_difference_count": len(payload_differences),
                "scientific_differences": payload_differences[:100],
                "differences_truncated": len(payload_differences) > 100,
            }
        )

    return {
        "schema": "phase5-sol-v12-rerun-verification-v1",
        "status": "EXACT_MATCH" if all_match else "MISMATCH",
        "retrospective_discovery_only": True,
        "scientific_claims_allowed": False,
        "confirmatory_claims_allowed": False,
        "condition": CONDITION,
        "expected_seeds": [cast(JsonValue, seed) for seed in SEEDS],
        "checkpoint_comparison": "BYTE_EXACT_SHA256",
        "scientific_payload_comparison": "CANONICAL_JSON_DEEP_EQUALITY",
        "excluded_payload_paths": [
            cast(JsonValue, item) for item in EXCLUDED_PAYLOAD_PATHS
        ],
        "no_other_payload_exclusions": True,
        "canonical_root": str(canonical_root.resolve()),
        "rerun_root": str(rerun_root.resolve()),
        "missing_rerun_stems": [cast(JsonValue, item) for item in missing],
        "unexpected_rerun_stems": [cast(JsonValue, item) for item in unexpected],
        "runs": rows,
    }


def _scientific_payload(payload: dict[str, JsonValue]) -> dict[str, JsonValue]:
    selected = {name: value for name, value in payload.items() if name != "runtime"}
    resources = selected.get("resources")
    if not isinstance(resources, dict):
        raise TypeError("pilot payload must contain a resources object")
    selected["resources"] = {
        name: value for name, value in resources.items() if name != "wall_seconds"
    }
    return selected


def _differences(
    expected: JsonValue,
    observed: JsonValue,
    path: str = "$",
) -> list[JsonValue]:
    if type(expected) is not type(observed):
        return [
            {
                "path": path,
                "kind": "TYPE_MISMATCH",
                "expected": expected,
                "observed": observed,
            }
        ]
    if isinstance(expected, dict) and isinstance(observed, dict):
        rows: list[JsonValue] = []
        for key in sorted(set(expected) | set(observed)):
            child_path = f"{path}.{key}"
            if key not in expected:
                rows.append({"path": child_path, "kind": "UNEXPECTED_KEY"})
            elif key not in observed:
                rows.append({"path": child_path, "kind": "MISSING_KEY"})
            else:
                rows.extend(_differences(expected[key], observed[key], child_path))
        return rows
    if isinstance(expected, list) and isinstance(observed, list):
        rows = []
        if len(expected) != len(observed):
            rows.append(
                {
                    "path": path,
                    "kind": "LENGTH_MISMATCH",
                    "expected": len(expected),
                    "observed": len(observed),
                }
            )
        for index, (left, right) in enumerate(zip(expected, observed, strict=False)):
            rows.extend(_differences(left, right, f"{path}[{index}]"))
        return rows
    if expected != observed:
        return [
            {
                "path": path,
                "kind": "VALUE_MISMATCH",
                "expected": expected,
                "observed": observed,
            }
        ]
    return []


def _verify_sidecar(checkpoint: Path) -> dict[str, JsonValue]:
    sidecar = checkpoint.with_suffix(checkpoint.suffix + ".sha256.json")
    if not sidecar.is_file():
        return {"valid": False, "reason": "MISSING", "path": str(sidecar)}
    payload = _load_object(sidecar)
    expected_sha = payload.get("sha256")
    expected_bytes = payload.get("bytes")
    actual_sha = sha256_file(checkpoint)
    valid = (
        payload.get("schema") == "phase5-sol-checkpoint-hash-v1"
        and payload.get("checkpoint") == checkpoint.name
        and expected_sha == actual_sha
        and expected_bytes == checkpoint.stat().st_size
    )
    return {
        "valid": valid,
        "path": str(sidecar),
        "expected_sha256": expected_sha,
        "actual_sha256": actual_sha,
        "expected_bytes": expected_bytes,
        "actual_bytes": checkpoint.stat().st_size,
    }


def _validate_identity(payload: dict[str, JsonValue], seed: int, source: Path) -> None:
    if payload.get("schema") != "phase5-sol-arena-pilot-v1":
        raise ValueError(f"unexpected pilot schema in {source}")
    if payload.get("seed") != seed or payload.get("condition") != CONDITION:
        raise ValueError(f"pilot identity mismatch in {source}")


def _load_object(path: Path) -> dict[str, JsonValue]:
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not all(isinstance(key, str) for key in raw):
        raise ValueError(f"JSON root must be an object: {path}")
    return cast(dict[str, JsonValue], raw)


def _json_sha256(payload: JsonValue) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_json_atomic(path: Path, payload: JsonValue) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(
        payload,
        sort_keys=True,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8") + b"\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def main() -> int:
    phase_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--canonical-root",
        type=Path,
        default=phase_root / "artifacts" / "canonical_v12" / "algebra" / "runs",
    )
    parser.add_argument("--rerun-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = verify_v12_rerun(args.canonical_root, args.rerun_root)
    _write_json_atomic(args.output, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "output": str(args.output.resolve()),
            },
            sort_keys=True,
        )
    )
    return 0 if report["status"] == "EXACT_MATCH" else 1


if __name__ == "__main__":
    raise SystemExit(main())
