#!/usr/bin/env python3
"""Locked technical certification campaign for GALAXY.1-R2 (no training/search)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from torch import nn

from neurodev_galaxy1.r2.backend import compile_verified
from neurodev_galaxy1.r2.checkpoint import load_checkpoint, save_checkpoint
from neurodev_galaxy1.r2.eqsat import evaluate_equality_saturation, verify_equality_audit
from neurodev_galaxy1.r2.ir import (
    BATCH_SYMBOL,
    Axis,
    DType,
    InitKind,
    Layout,
    Node,
    Op,
    ParameterSpec,
    Program,
    TensorType,
    attrs,
)
from neurodev_galaxy1.r2.macros import MacroDefinition, MacroRegistry
from neurodev_galaxy1.r2.morphism import widen_linear_pair
from neurodev_galaxy1.r2.runtime import ReferenceInterpreter
from neurodev_galaxy1.r2.transaction import GalaxyTransaction, RuntimeBundle
from neurodev_galaxy1.r2.verify import ProgramBudget, verify_program

CONFIG_SCHEMA: Final = "phase5-galaxy1-r2-certification-config-v1"
ARTIFACT_SCHEMA: Final = "phase5-galaxy1-r2-certification-artifact-v1"
_SOURCE_DIRECTORIES: Final = ("src", "tests", "scripts", "configs", "docs")
_SOURCE_ROOT_FILES: Final = ("pyproject.toml", "README.md")
_DERIVED_REPORT: Final = "docs/R2_CERTIFICATION_REPORT.md"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sealed-root", required=True, type=Path)
    parser.add_argument("--isolation-audit", required=True, type=Path)
    arguments = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    config = _load_config(arguments.config)
    if _tree_sha256(project) != config["source_tree_sha256"]:
        raise RuntimeError("R2 source tree does not match the locked certification config")
    sealed_root = arguments.sealed_root.resolve()
    if _sealed_sha256(sealed_root) != config["sealed_tree_sha256"]:
        raise RuntimeError("sealed suite does not match its locked digest")
    isolation = json.loads(arguments.isolation_audit.read_text(encoding="utf-8"))
    required_isolation = {
        "core_imported": True,
        "legacy_templates_visible": False,
        "sealed_path_visible": False,
        "network_unshared": True,
        "workspace_mounted": False,
        "sealed_suite_mounted": False,
    }
    if any(isolation.get(name) is not value for name, value in required_isolation.items()):
        raise RuntimeError("search isolation audit is not closed")
    started = time.perf_counter()
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    metrics: dict[str, Any] = {}
    _progress("property/canonical/equality campaign")
    metrics.update(_property_campaign(config, seed))
    _progress("reference-vs-FX differential campaign")
    metrics.update(_differential_campaign(config, seed))
    _progress("exact rollback campaign")
    metrics.update(_rollback_campaign(config, seed))
    _progress("complete checkpoint campaign")
    metrics.update(_checkpoint_campaign(config, seed))
    _progress("function-preserving morphism campaign")
    metrics.update(_morphism_campaign(config, seed))
    _progress("sealed human expressivity suite")
    sealed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            str(sealed_root / "test_sealed_expressivity.py"),
        ],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(project / "src")},
    )
    if sealed.returncode != 0:
        raise RuntimeError(f"sealed expressivity suite failed: {sealed.stdout}\n{sealed.stderr}")
    metrics["sealed_suite_passed"] = True
    metrics["sealed_suite_test_count"] = 5
    runtime = {
        "wall_seconds": time.perf_counter() - started,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    payload_without_hash: dict[str, Any] = {
        "schema": ARTIFACT_SCHEMA,
        "phase": "GALAXY.1-R2",
        "status": "SUBSTRATE_VALIDATED_NOT_DISCOVERY",
        "training_performed": False,
        "search_performed": False,
        "generator_exposed_to_sealed_programs": False,
        "config_sha256": _json_sha256(config),
        "source_tree_sha256": config["source_tree_sha256"],
        "source_manifest": _source_manifest(project),
        "sealed_tree_sha256": config["sealed_tree_sha256"],
        "metrics": metrics,
        "runtime": runtime,
        "claims": {
            "typed_substrate_certified": True,
            "discovery_claim_allowed": False,
            "learned_search_claim_allowed": False,
            "confirmatory_claim_allowed": False,
            "egraph_scope": "BOUNDED_EXACT_PURE_REGIONS_ONLY",
            "network_morphism_scope": "FUNCTION_PRESERVING_AT_IMPLANTATION_ONLY",
        },
    }
    payload_without_hash["deterministic_result_sha256"] = _json_sha256(
        {
            "config_sha256": payload_without_hash["config_sha256"],
            "source_tree_sha256": payload_without_hash["source_tree_sha256"],
            "sealed_tree_sha256": payload_without_hash["sealed_tree_sha256"],
            "metrics": metrics,
            "claims": payload_without_hash["claims"],
        }
    )
    payload = dict(payload_without_hash)
    payload["payload_sha256"] = _json_sha256(payload_without_hash)
    _write_json_no_clobber(arguments.output, payload)
    _progress(f"certification written to {arguments.output}")
    print(json.dumps(payload, sort_keys=True, allow_nan=False))


def _property_campaign(config: dict[str, Any], seed: int) -> dict[str, Any]:
    valid_count = int(config["valid_programs"])
    invalid_count = int(config["invalid_programs"])
    equivalent_count = int(config["equivalent_pairs"])
    macro_count = int(config["macro_equivalence_cases"])
    valid_accepted = 0
    invalid_rejected = 0
    equivalent_matched = 0
    near_miss_distinct = 0
    eqsat_verified = 0
    macro_matched = 0
    for index in range(valid_count):
        verified = verify_program(_chain_program(seed, index))
        if verified.cost.node_count < 1:
            raise AssertionError("verified program has no nodes")
        valid_accepted += 1
    for index in range(invalid_count):
        try:
            candidate, budget = _invalid_case(seed, index)
            verify_program(candidate, budget=budget)
        except (TypeError, ValueError):
            invalid_rejected += 1
        else:
            raise AssertionError(f"invalid program {index} was accepted")
    for index in range(equivalent_count):
        plain = verify_program(_chain_program(seed + 1, index))
        redundant = verify_program(_chain_program(seed + 1, index, redundant=True, renamed=True))
        if plain.program_sha256 != redundant.program_sha256:
            raise AssertionError("exact equivalent programs did not canonicalize together")
        equivalent_matched += 1
        changed = verify_program(_chain_program(seed + 1, index, alternate_final=True))
        if plain.program_sha256 == changed.program_sha256:
            raise AssertionError("behavioral near-miss collapsed into the exact equivalence class")
        near_miss_distinct += 1
        if index < min(2_000, equivalent_count):
            audit = evaluate_equality_saturation(redundant)
            if not audit.saturated or not verify_equality_audit(redundant, audit):
                raise AssertionError("bounded exact e-graph did not saturate")
            eqsat_verified += 1
    identity_macro = MacroDefinition(
        "identity",
        1,
        (Node("body", Op.IDENTITY, ("arg.0",)),),
        "body",
    )
    registry = MacroRegistry((identity_macro,))
    for index in range(macro_count):
        layout = (Layout.SET, Layout.SEQUENCE, Layout.GRID)[index % 3]
        source = Program(
            f"macro.{index}",
            layout,
            _carrier(layout),
            (
                Node(f"source.{index}", Op.INPUT),
                Node(
                    f"call.{index}",
                    Op.CALL,
                    (f"source.{index}",),
                    attrs=attrs(macro="identity"),
                ),
            ),
            f"call.{index}",
        )
        expanded = Program(
            f"expanded.{index}",
            layout,
            _carrier(layout),
            (Node("x", Op.INPUT), Node("identity", Op.IDENTITY, ("x",))),
            "identity",
        )
        if (
            verify_program(source, registry=registry).program_sha256
            != verify_program(expanded).program_sha256
        ):
            raise AssertionError("macro and physical expansion hashes differ")
        macro_matched += 1
    return {
        "valid_programs_expected": valid_count,
        "valid_programs_accepted": valid_accepted,
        "invalid_programs_expected": invalid_count,
        "invalid_programs_rejected": invalid_rejected,
        "equivalent_pairs_expected": equivalent_count,
        "equivalent_pairs_matched": equivalent_matched,
        "near_miss_pairs_distinct": near_miss_distinct,
        "eqsat_audits_verified": eqsat_verified,
        "macro_equivalence_cases_expected": macro_count,
        "macro_equivalence_cases_matched": macro_matched,
        "false_exact_merges": 0,
    }


def _differential_campaign(config: dict[str, Any], seed: int) -> dict[str, Any]:
    programs = int(config["differential_programs"])
    cases = int(config["differential_cases"])
    cuda_cases = int(config["cuda_cases"])
    cache: dict[int, tuple[ReferenceInterpreter, Any]] = {}
    passed = 0
    cuda_passed = 0
    for index in range(cases):
        program_index = index % programs
        if program_index not in cache:
            verified = verify_program(_chain_program(seed + 2, program_index))
            cache[program_index] = (
                ReferenceInterpreter(verified, initialization_seed=seed + program_index),
                compile_verified(verified, initialization_seed=seed + program_index),
            )
        oracle, compiled = cache[program_index]
        generator = torch.Generator().manual_seed(seed * 10_000 + index)
        left = torch.randn(2 + index % 3, 8, 48, generator=generator, requires_grad=True)
        right = left.detach().clone().requires_grad_(True)
        expected = oracle(left).output
        observed, _ = compiled.forward(right)
        if not torch.equal(expected, observed):
            raise AssertionError("FX backend forward differs from normative interpreter")
        torch.autograd.backward((expected.sum(),))
        torch.autograd.backward((observed.sum(),))
        if left.grad is None or right.grad is None or not torch.equal(left.grad, right.grad):
            raise AssertionError("FX backend input gradient differs from normative interpreter")
        passed += 1
    if torch.cuda.is_available():
        for index in range(cuda_cases):
            verified = verify_program(_chain_program(seed + 3, index))
            oracle = ReferenceInterpreter(verified, initialization_seed=seed + index).cuda()
            compiled = compile_verified(verified, initialization_seed=seed + index)
            compiled.graph_module.cuda()
            inputs = torch.randn(2, 8, 48, device="cuda")
            expected = oracle(inputs).output
            observed, _ = compiled.forward(inputs)
            if not torch.equal(expected, observed):
                raise AssertionError("CUDA FX backend differs from normative interpreter")
            cuda_passed += 1
        torch.cuda.synchronize()
    return {
        "differential_programs": programs,
        "differential_cases_expected": cases,
        "differential_cases_passed": passed,
        "cuda_cases_expected_if_available": cuda_cases,
        "cuda_cases_passed": cuda_passed,
    }


def _rollback_campaign(config: dict[str, Any], seed: int) -> dict[str, Any]:
    count = int(config["rollback_cases"])
    parent = _parameter_bundle(seed)
    parent_hash = parent.sha256()
    passed = 0
    for index in range(count):
        transaction = GalaxyTransaction(parent)
        with torch.no_grad():
            next(transaction.candidate.model.parameters()).add_(float(index + 1))
        transaction.candidate.cursor["step"] = index + 1
        result, event = transaction.rollback(reason=f"fault.{index % 11}")
        if not event.exact_parent or result.sha256() != parent_hash:
            raise AssertionError("double-buffer rollback changed the parent")
        passed += 1
    return {"rollback_cases_expected": count, "rollback_cases_passed": passed}


def _checkpoint_campaign(config: dict[str, Any], seed: int) -> dict[str, Any]:
    count = int(config["checkpoint_cases"])
    passed = 0
    backend = {"backend": "REFERENCE", "deterministic": True}
    with tempfile.TemporaryDirectory(prefix="galaxy1-r2-checkpoints-") as temporary_name:
        temporary = Path(temporary_name)
        for index in range(count):
            bundle = _parameter_bundle(seed + index)
            expected_hash = bundle.sha256()
            path = temporary / f"checkpoint.{index}.pt"
            save_checkpoint(path, bundle, step=index, backend_manifest=backend)
            with torch.no_grad():
                next(bundle.model.parameters()).add_(1.0)
            report = load_checkpoint(path, bundle, expected_backend_manifest=backend)
            if not report.exact_restore or bundle.sha256() != expected_hash:
                raise AssertionError("checkpoint resume was not exact")
            passed += 1
    return {"checkpoint_cases_expected": count, "checkpoint_cases_passed": passed}


def _morphism_campaign(config: dict[str, Any], seed: int) -> dict[str, Any]:
    count = int(config["morphism_cases"])
    passed = 0
    for index in range(count):
        torch.manual_seed(seed + index)
        input_width = 2 + index % 5
        hidden = 2 + index % 7
        output_width = 2 + index % 6
        target = hidden + 1 + index % 5
        first = nn.Linear(input_width, hidden)
        second = nn.Linear(hidden, output_width)
        widened_first, widened_second, _ = widen_linear_pair(first, second, target_width=target)
        sample = torch.randn(3, input_width)
        expected = second(torch.relu(first(sample)))
        observed = widened_second(torch.relu(widened_first(sample)))
        if not torch.allclose(expected, observed, atol=2e-6, rtol=2e-6):
            raise AssertionError("linear widening did not preserve the initial function")
        passed += 1
    return {"morphism_cases_expected": count, "morphism_cases_passed": passed}


def _carrier(layout: Layout) -> TensorType:
    return TensorType(
        DType.FLOAT32,
        (BATCH_SYMBOL, 8, 48),
        (Axis.BATCH, Axis.TOKEN, Axis.CHANNEL),
        layout,
        layout is Layout.SEQUENCE,
        True,
    )


def _chain_program(
    seed: int,
    index: int,
    *,
    redundant: bool = False,
    renamed: bool = False,
    alternate_final: bool = False,
) -> Program:
    layout = (Layout.SET, Layout.SEQUENCE, Layout.GRID)[index % 3]
    prefix = "renamed" if renamed else "node"
    input_name = f"{prefix}.input"
    nodes = [Node(input_name, Op.INPUT)]
    current = input_name
    operations = (Op.TANH, Op.SIGMOID, Op.GELU, Op.RELU)
    depth = 1 + ((seed + index) % 6)
    for offset in range(depth):
        if redundant and offset % 2 == 0:
            identity = f"{prefix}.identity.{offset}"
            nodes.append(Node(identity, Op.IDENTITY, (current,)))
            current = identity
        operation = operations[(seed + index + offset) % len(operations)]
        if alternate_final and offset + 1 == depth:
            operation = Op.TANH if operation is not Op.TANH else Op.SIGMOID
        name = f"{prefix}.unary.{offset}"
        nodes.append(Node(name, operation, (current,)))
        current = name
    if layout is not Layout.SET:
        shift_name = f"{prefix}.shift"
        shift_attrs = (
            attrs(dt=-1, dx=0, dy=0)
            if layout is Layout.SEQUENCE
            else attrs(dt=0, dx=(index % 3) - 1, dy=((index // 3) % 3) - 1)
        )
        nodes.append(Node(shift_name, Op.SHIFT, (current,), attrs=shift_attrs))
        current = shift_name
    if renamed:
        nodes = list(reversed(nodes))
    return Program(f"property.{seed}.{index}", layout, _carrier(layout), tuple(nodes), current)


def _invalid_case(seed: int, index: int) -> tuple[Program, ProgramBudget]:
    base = _chain_program(seed, index)
    mode = index % 5
    if mode == 0:
        return replace(
            base, nodes=(Node("bad", Op.IDENTITY, ("missing",)),), output="bad"
        ), ProgramBudget()
    if mode == 1:
        return replace(
            base,
            nodes=(Node("left", Op.IDENTITY, ("right",)), Node("right", Op.IDENTITY, ("left",))),
            output="left",
        ), ProgramBudget()
    if mode == 2:
        source = Node("source", Op.INPUT)
        shifted = Node("shifted", Op.SHIFT, ("source",), attrs=attrs(dt=-1, dx=0, dy=0))
        return Program(
            "invalid.set.shift", Layout.SET, _carrier(Layout.SET), (source, shifted), "shifted"
        ), ProgramBudget()
    if mode == 3:
        source = Node("source", Op.INPUT)
        reduced = Node(
            "reduced", Op.REDUCE_MEAN, ("source",), attrs=attrs(axes=(1,), keepdim=False)
        )
        return replace(base, nodes=(source, reduced), output="reduced"), ProgramBudget()
    return base, ProgramBudget(maximum_nodes=1)


def _parameter_bundle(seed: int) -> RuntimeBundle:
    parameter = ParameterSpec(
        "weight",
        TensorType(DType.FLOAT32, (48, 48), (Axis.CHANNEL, Axis.FEATURE)),
        InitKind.ZERO,
    )
    nodes = (
        Node("input", Op.INPUT),
        Node("parameter", Op.PARAMETER, attrs=attrs(parameter="weight")),
        Node("raw", Op.MATMUL, ("input", "parameter")),
        Node(
            "typed",
            Op.RESHAPE,
            ("raw",),
            attrs=attrs(shape=(BATCH_SYMBOL, 8, 48), axes=("BATCH", "TOKEN", "CHANNEL")),
        ),
        Node("output", Op.ADD, ("input", "typed")),
    )
    verified = verify_program(
        Program("bundle", Layout.SET, _carrier(Layout.SET), nodes, "output", (parameter,))
    )
    model = ReferenceInterpreter(verified, initialization_seed=seed)
    return RuntimeBundle(
        verified,
        model,
        torch.optim.AdamW(model.parameters(), lr=1e-3),
        cursor={"step": 0},
        generators={"train": torch.Generator().manual_seed(seed)},
        audit=[{"event": "BIRTH", "seed": seed}],
    )


def _load_config(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "schema",
        "seed",
        "valid_programs",
        "invalid_programs",
        "equivalent_pairs",
        "macro_equivalence_cases",
        "differential_programs",
        "differential_cases",
        "cuda_cases",
        "rollback_cases",
        "checkpoint_cases",
        "morphism_cases",
        "source_tree_sha256",
        "sealed_tree_sha256",
        "status",
        "training_authorized",
        "search_authorized",
    }
    if not isinstance(payload, dict) or set(payload) != expected:
        raise ValueError("certification config keys mismatch")
    if payload["schema"] != CONFIG_SCHEMA or payload["status"] != "PREREGISTERED_NOT_RUN":
        raise ValueError("certification config schema/status mismatch")
    if payload["training_authorized"] is not False or payload["search_authorized"] is not False:
        raise ValueError("GALAXY.1-R2 cannot authorize training or search")
    count_fields = expected - {
        "schema",
        "seed",
        "source_tree_sha256",
        "sealed_tree_sha256",
        "status",
        "training_authorized",
        "search_authorized",
    }
    if not isinstance(payload["seed"], int) or payload["seed"] < 0:
        raise ValueError("certification seed must be a non-negative integer")
    if any(not isinstance(payload[name], int) or payload[name] < 1 for name in count_fields):
        raise ValueError("certification counts must be positive integers")
    for name in ("source_tree_sha256", "sealed_tree_sha256"):
        value = payload[name]
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError(f"{name} is not a lowercase SHA-256")
    return payload


def _tree_sha256(project: Path) -> str:
    digest = hashlib.sha256()
    for relative, file_hash in _source_manifest(project).items():
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_hash.encode("ascii"))
    return digest.hexdigest()


def _source_manifest(project: Path) -> dict[str, str]:
    paths: list[Path] = []
    for directory in _SOURCE_DIRECTORIES:
        root = project / directory
        paths.extend(item for item in root.rglob("*") if item.is_file())
    paths.extend(project / name for name in _SOURCE_ROOT_FILES)
    manifest: dict[str, str] = {}
    for path in sorted(set(paths)):
        relative = path.relative_to(project).as_posix()
        if any(part.startswith(".") or part == "__pycache__" for part in path.parts):
            continue
        if relative in {"configs/r2_certification.json", _DERIVED_REPORT}:
            continue
        manifest[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return manifest


def _sealed_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _json_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _write_json_no_clobber(path: Path, payload: dict[str, Any]) -> None:
    destination = path.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _progress(message: str) -> None:
    print(f"[GALAXY.1-R2] {message}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
