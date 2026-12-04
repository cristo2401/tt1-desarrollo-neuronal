"""All-or-nothing technical certification for OptimizerUpdateIR."""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from pathlib import Path

import torch

from .contracts import JsonValue, canonical_json, canonical_sha256
from .provenance import package_source_sha256
from .update_ir import (
    OptimizerUpdateProgram,
    UpdateBackend,
    UpdateBudget,
    UpdateInputs,
    UpdateInterpreter,
    UpdateNode,
    UpdateOp,
    UpdateTransaction,
    random_update_program,
    sgd_reference_program,
    update_state_sha256,
    verify_update_program,
)


@dataclass(frozen=True, slots=True)
class UpdateCertificationConfig:
    valid_programs: int = 100_000
    invalid_programs: int = 100_000
    equivalent_pairs: int = 25_000
    near_miss_pairs: int = 25_000
    cpu_differentials: int = 10_000
    cuda_differentials: int = 512
    rollbacks: int = 10_000
    checkpoint_roundtrips: int = 1_000
    seed: int = 62_021_001

    def __post_init__(self) -> None:
        if min(self.to_dict().values()) < 0:
            raise ValueError("certification counts and seed cannot be negative")
        if self.valid_programs < 1 or self.invalid_programs < 1:
            raise ValueError("certification requires valid and invalid programs")

    def to_dict(self) -> dict[str, int]:
        return {
            "valid_programs": self.valid_programs,
            "invalid_programs": self.invalid_programs,
            "equivalent_pairs": self.equivalent_pairs,
            "near_miss_pairs": self.near_miss_pairs,
            "cpu_differentials": self.cpu_differentials,
            "cuda_differentials": self.cuda_differentials,
            "rollbacks": self.rollbacks,
            "checkpoint_roundtrips": self.checkpoint_roundtrips,
            "seed": self.seed,
        }

    @classmethod
    def smoke(cls) -> UpdateCertificationConfig:
        return cls(32, 32, 16, 16, 16, 2 if torch.cuda.is_available() else 0, 16, 8, 62021001)

    @property
    def canonical_scale(self) -> bool:
        reference = UpdateCertificationConfig()
        return self == reference


def certify_optimizer_update_ir(
    config: UpdateCertificationConfig,
    *,
    run_cuda: bool,
) -> dict[str, JsonValue]:
    if run_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA certification requested but CUDA is unavailable")
    generator = torch.Generator().manual_seed(config.seed)
    failures: list[JsonValue] = []
    valid_hashes: set[str] = set()
    valid_attempts = 0
    while len(valid_hashes) < config.valid_programs and valid_attempts < config.valid_programs * 10:
        index = valid_attempts
        valid_attempts += 1
        try:
            verified = verify_update_program(random_update_program(generator))
            valid_hashes.add(verified.program_sha256)
        except (TypeError, ValueError):
            # The raw grammar intentionally has support outside the admissible
            # compute budget.  Those are proposal rejections, not verifier
            # failures.  Certification requires the requested number of
            # distinct accepted programs.
            continue
    if len(valid_hashes) < config.valid_programs:
        failures.append(
            {
                "stage": "VALID",
                "index": valid_attempts,
                "error": "INSUFFICIENT_UNIQUE_VALID_PROGRAMS",
            }
        )
    rejected = 0
    for index in range(config.invalid_programs):
        try:
            verify_update_program(_invalid_program(index))
        except (TypeError, ValueError):
            rejected += 1
        else:
            failures.append({"stage": "INVALID", "index": index, "error": "FALSE_ACCEPT"})
    equivalent = 0
    reference = sgd_reference_program()
    reference_hash = verify_update_program(reference).program_sha256
    for index in range(config.equivalent_pairs):
        renamed = _rename_program(reference, prefix=f"r{index}_")
        if verify_update_program(renamed).program_sha256 == reference_hash:
            equivalent += 1
        else:
            failures.append({"stage": "EQUIVALENCE", "index": index, "error": "HASH_MISMATCH"})
    near_miss = 0
    for index in range(config.near_miss_pairs):
        changed = _near_miss_program(reference, index)
        if verify_update_program(changed).program_sha256 != reference_hash:
            near_miss += 1
        else:
            failures.append({"stage": "NEAR_MISS", "index": index, "error": "FALSE_MERGE"})
    cpu_passed = _differentials(config.cpu_differentials, config.seed + 1, torch.device("cpu"), failures)
    cuda_target = config.cuda_differentials if run_cuda else 0
    cuda_passed = _differentials(cuda_target, config.seed + 2, torch.device("cuda"), failures)
    cpu_opcode_passed = _opcode_differentials(torch.device("cpu"), failures)
    cuda_opcode_passed = (
        _opcode_differentials(torch.device("cuda"), failures) if run_cuda else 0
    )
    budget_contracts_passed = _budget_contracts(failures)
    rollback_passed = _rollbacks(config.rollbacks, config.seed + 3, failures)
    checkpoint_passed = _checkpoint_roundtrips(
        config.checkpoint_roundtrips,
        config.seed + 4,
        failures,
    )
    counts: dict[str, JsonValue] = {
        "valid_requested": config.valid_programs,
        "valid_attempts": valid_attempts,
        "valid_accepted": len(valid_hashes),
        "unique_valid_hashes": len(valid_hashes),
        "invalid_requested": config.invalid_programs,
        "invalid_rejected": rejected,
        "equivalent_requested": config.equivalent_pairs,
        "equivalent_passed": equivalent,
        "near_miss_requested": config.near_miss_pairs,
        "near_miss_passed": near_miss,
        "cpu_differentials_requested": config.cpu_differentials,
        "cpu_differentials_passed": cpu_passed,
        "cuda_differentials_requested": cuda_target,
        "cuda_differentials_passed": cuda_passed,
        "opcode_differentials_requested_per_device": len(tuple(UpdateOp)),
        "cpu_opcode_differentials_passed": cpu_opcode_passed,
        "cuda_opcode_differentials_passed": cuda_opcode_passed,
        "budget_contracts_requested": 3,
        "budget_contracts_passed": budget_contracts_passed,
        "rollbacks_requested": config.rollbacks,
        "rollbacks_passed": rollback_passed,
        "checkpoint_roundtrips_requested": config.checkpoint_roundtrips,
        "checkpoint_roundtrips_passed": checkpoint_passed,
    }
    status = (
        "OPTIMIZER_UPDATE_IR_VALIDATED_NOT_DISCOVERY"
        if not failures and config.canonical_scale and run_cuda
        else "TECHNICAL_SMOKE_ONLY"
        if not failures
        else "CERTIFICATION_FAILED"
    )
    payload: dict[str, JsonValue] = {
        "schema": "phase5-galaxy2-optimizer-update-certification-v1",
        "physics_id": "optimizer-update-ir-v1",
        "status": status,
        "galaxy2_source_tree_sha256": package_source_sha256(),
        "config": {key: value for key, value in config.to_dict().items()},
        "counts": counts,
        "failures": failures,
        "results_observed": True,
        "scientific_discovery_claims_allowed": False,
    }
    payload["certification_sha256"] = canonical_sha256(payload)
    return payload


def write_certification(path: Path, payload: dict[str, JsonValue]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(canonical_json(payload) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _invalid_program(index: int) -> OptimizerUpdateProgram:
    reference = sgd_reference_program()
    family = index % 10
    if family == 0:
        return OptimizerUpdateProgram(
            "invalid_missing_gradient",
            tuple(node for node in reference.nodes if node.op is not UpdateOp.GRADIENT),
            reference.delta_output,
            reference.slot1_output,
            reference.slot2_output,
        )
    if family == 1:
        return OptimizerUpdateProgram(
            "invalid_scalar_output",
            reference.nodes,
            "lr",
            reference.slot1_output,
            reference.slot2_output,
        )
    if family == 2:
        duplicate = reference.nodes + (UpdateNode("w", UpdateOp.PARAMETER),)
        return OptimizerUpdateProgram(
            "invalid_duplicate",
            duplicate,
            reference.delta_output,
            reference.slot1_output,
            reference.slot2_output,
        )
    if family == 3:
        nodes = reference.nodes + (UpdateNode("bad_clip", UpdateOp.CLIP, ("g",)),)
    elif family == 4:
        nodes = reference.nodes + (UpdateNode("bad_attr", UpdateOp.ADD, ("g", "w"), 1.0),)
    elif family == 5:
        nodes = reference.nodes + (UpdateNode("future", UpdateOp.ADD, ("later", "g")),)
    elif family == 6:
        nodes = reference.nodes + (UpdateNode("bad_arity", UpdateOp.NEGATE, ("g", "w")),)
    elif family == 7:
        nodes = reference.nodes + (UpdateNode("bad_constant", UpdateOp.CONSTANT),)
    elif family == 8:
        nodes = reference.nodes + (UpdateNode("m1_again", UpdateOp.SLOT1),)
    else:
        nodes = reference.nodes
        return OptimizerUpdateProgram(
            "invalid_missing_output",
            nodes,
            "does_not_exist",
            reference.slot1_output,
            reference.slot2_output,
        )
    return OptimizerUpdateProgram(
        f"invalid_family_{family}",
        nodes,
        reference.delta_output,
        reference.slot1_output,
        reference.slot2_output,
    )


def _rename_program(program: OptimizerUpdateProgram, *, prefix: str) -> OptimizerUpdateProgram:
    rename = {node.name: prefix + node.name for node in program.nodes}
    return OptimizerUpdateProgram(
        prefix + "program",
        tuple(
            UpdateNode(rename[node.name], node.op, tuple(rename[item] for item in node.inputs), node.value)
            for node in program.nodes
        ),
        rename[program.delta_output],
        rename[program.slot1_output],
        rename[program.slot2_output],
    )


def _near_miss_program(program: OptimizerUpdateProgram, index: int) -> OptimizerUpdateProgram:
    nodes = list(program.nodes)
    delta_index = next(i for i, node in enumerate(nodes) if node.name == "delta")
    replacement = UpdateOp.ADD if index % 2 else UpdateOp.SUBTRACT
    nodes[delta_index] = UpdateNode("delta", replacement, nodes[delta_index].inputs)
    return OptimizerUpdateProgram(
        f"near_miss_{index}",
        tuple(nodes),
        program.delta_output,
        program.slot1_output,
        program.slot2_output,
    )


def _differentials(
    count: int,
    seed: int,
    device: torch.device,
    failures: list[JsonValue],
) -> int:
    generator = torch.Generator().manual_seed(seed)
    passed = 0
    for index in range(count):
        try:
            program = verify_update_program(random_update_program(generator))
            shape = (17,)
            parameter = (torch.randn(shape, generator=generator) + 2.0).to(device)
            gradient = torch.randn(shape, generator=generator).to(device)
            slot1 = torch.randn(shape, generator=generator).to(device)
            slot2 = torch.randn(shape, generator=generator).to(device)
            inputs = UpdateInputs(parameter, gradient, slot1, slot2, float(index % 100) / 100, 1e-3)
            eager = UpdateInterpreter(program)(inputs)
            backend = UpdateBackend(program).step(inputs)
            tensors_equal = all(
                torch.equal(left, right)
                for left, right in (
                    (eager.delta, backend.delta),
                    (eager.slot1, backend.slot1),
                    (eager.slot2, backend.slot2),
                )
            )
            if not tensors_equal or eager.shielded != backend.shielded:
                raise AssertionError("interpreter/backend mismatch")
            passed += 1
        except (AssertionError, FloatingPointError, RuntimeError, TypeError, ValueError) as error:  # pragma: no cover
            failures.append({"stage": f"DIFFERENTIAL_{device.type.upper()}", "index": index, "error": type(error).__name__})
    return passed


def _opcode_differentials(device: torch.device, failures: list[JsonValue]) -> int:
    """Exercise every declared opcode through both independent executors."""

    passed = 0
    for index, opcode in enumerate(UpdateOp):
        try:
            verified = verify_update_program(_opcode_probe_program(opcode))
            parameter = torch.linspace(0.5, 2.0, 17, device=device)
            gradient = torch.linspace(-1.0, 1.0, 17, device=device)
            slot1 = torch.linspace(0.0, 0.5, 17, device=device)
            slot2 = torch.linspace(0.5, 0.0, 17, device=device)
            inputs = UpdateInputs(parameter, gradient, slot1, slot2, 0.25, 1e-3)
            eager = UpdateInterpreter(verified)(inputs)
            backend = UpdateBackend(verified).step(inputs)
            if not all(
                torch.equal(left, right)
                for left, right in (
                    (eager.delta, backend.delta),
                    (eager.slot1, backend.slot1),
                    (eager.slot2, backend.slot2),
                )
            ):
                raise AssertionError("opcode differential mismatch")
            passed += 1
        except (AssertionError, FloatingPointError, RuntimeError, TypeError, ValueError) as error:
            failures.append(
                {
                    "stage": f"OPCODE_{device.type.upper()}",
                    "index": index,
                    "opcode": opcode.value,
                    "error": type(error).__name__,
                }
            )
    return passed


def _opcode_probe_program(opcode: UpdateOp) -> OptimizerUpdateProgram:
    nodes: list[UpdateNode] = [
        UpdateNode("w", UpdateOp.PARAMETER),
        UpdateNode("g", UpdateOp.GRADIENT),
        UpdateNode("m1", UpdateOp.SLOT1),
        UpdateNode("m2", UpdateOp.SLOT2),
        UpdateNode("step", UpdateOp.STEP),
        UpdateNode("h", UpdateOp.HYPERGENE),
    ]
    output_by_leaf = {
        UpdateOp.PARAMETER: "w",
        UpdateOp.GRADIENT: "g",
        UpdateOp.SLOT1: "m1",
        UpdateOp.SLOT2: "m2",
    }
    if opcode in output_by_leaf:
        delta = output_by_leaf[opcode]
    elif opcode in {UpdateOp.STEP, UpdateOp.HYPERGENE}:
        source = "step" if opcode is UpdateOp.STEP else "h"
        nodes.append(UpdateNode("out", UpdateOp.BROADCAST, (source,)))
        delta = "out"
    elif opcode is UpdateOp.CONSTANT:
        nodes.extend(
            (
                UpdateNode("constant", UpdateOp.CONSTANT, value=0.125),
                UpdateNode("out", UpdateOp.BROADCAST, ("constant",)),
            )
        )
        delta = "out"
    elif opcode in {
        UpdateOp.ADD,
        UpdateOp.SUBTRACT,
        UpdateOp.MULTIPLY,
        UpdateOp.DIVIDE_SAFE,
    }:
        nodes.append(UpdateNode("out", opcode, ("g", "w")))
        delta = "out"
    elif opcode in {UpdateOp.RMS, UpdateOp.MEAN}:
        nodes.extend(
            (
                UpdateNode("reduced", opcode, ("g",)),
                UpdateNode("out", UpdateOp.BROADCAST, ("reduced",)),
            )
        )
        delta = "out"
    elif opcode is UpdateOp.BROADCAST:
        nodes.append(UpdateNode("out", opcode, ("step",)))
        delta = "out"
    else:
        value = 1.5 if opcode is UpdateOp.CLIP else None
        nodes.append(UpdateNode("out", opcode, ("g",), value))
        delta = "out"
    return OptimizerUpdateProgram(
        f"opcode_probe_{opcode.value.lower()}",
        tuple(nodes),
        delta,
        "m1",
        "m2",
    )


def _budget_contracts(failures: list[JsonValue]) -> int:
    probes = (
        (
            "CLIP_WITHOUT_BOUND",
            OptimizerUpdateProgram(
                "bad_clip",
                sgd_reference_program().nodes
                + (UpdateNode("bad", UpdateOp.CLIP, ("g",)),),
                "bad",
                "m1",
                "m2",
            ),
            UpdateBudget(),
        ),
        ("SLOT_BUDGET", sgd_reference_program(), UpdateBudget(maximum_slots=1)),
        (
            "IRRELEVANT_ATTRIBUTE",
            OptimizerUpdateProgram(
                "bad_attribute",
                sgd_reference_program().nodes
                + (UpdateNode("bad", UpdateOp.ADD, ("g", "w"), 1.0),),
                "bad",
                "m1",
                "m2",
            ),
            UpdateBudget(),
        ),
    )
    passed = 0
    for index, (name, program, budget) in enumerate(probes):
        try:
            verify_update_program(program, budget=budget)
        except (TypeError, ValueError):
            passed += 1
        else:
            failures.append(
                {"stage": "BUDGET_CONTRACT", "index": index, "probe": name, "error": "FALSE_ACCEPT"}
            )
    return passed


def _rollbacks(count: int, seed: int, failures: list[JsonValue]) -> int:
    generator = torch.Generator().manual_seed(seed)
    verified = verify_update_program(sgd_reference_program())
    interpreter = UpdateInterpreter(verified)
    passed = 0
    for index in range(count):
        parameter = torch.randn((23,), generator=generator) + 2.0
        slot1 = torch.randn((23,), generator=generator)
        slot2 = torch.randn((23,), generator=generator)
        before = update_state_sha256(parameter, slot1, slot2)
        result = interpreter(UpdateInputs(parameter, torch.ones_like(parameter), slot1, slot2, 0.0, 1e-3))
        transaction = UpdateTransaction(parameter, slot1, slot2)
        transaction.begin()
        transaction.apply(result)
        observed = transaction.rollback()
        if observed == before:
            passed += 1
        else:
            failures.append({"stage": "ROLLBACK", "index": index, "error": "HASH_MISMATCH"})
    return passed


def _checkpoint_roundtrips(count: int, seed: int, failures: list[JsonValue]) -> int:
    generator = torch.Generator().manual_seed(seed)
    passed = 0
    for index in range(count):
        tensors = {
            "parameter": torch.randn((11,), generator=generator),
            "slot1": torch.randn((11,), generator=generator),
            "slot2": torch.randn((11,), generator=generator),
        }
        before = update_state_sha256(tensors["parameter"], tensors["slot1"], tensors["slot2"])
        buffer = io.BytesIO()
        torch.save(tensors, buffer)
        buffer.seek(0)
        restored = torch.load(buffer, weights_only=True)
        if not isinstance(restored, dict):
            raise TypeError("checkpoint roundtrip did not restore a tensor dictionary")
        after = update_state_sha256(restored["parameter"], restored["slot1"], restored["slot2"])
        if before == after:
            passed += 1
        else:
            failures.append({"stage": "CHECKPOINT", "index": index, "error": "HASH_MISMATCH"})
    return passed
