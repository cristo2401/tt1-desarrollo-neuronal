from pathlib import Path

import pytest
import torch

from neurodev_galaxy2.atlas import AtlasStore
from neurodev_galaxy2.update_analysis import analyze_update_search_root
from neurodev_galaxy2.update_certification import (
    UpdateCertificationConfig,
    certify_optimizer_update_ir,
)
from neurodev_galaxy2.update_ir import (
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
from neurodev_galaxy2.update_search import UpdateLineageConfig, run_update_search_lineage


def test_sgd_reference_and_backend_are_exact() -> None:
    verified = verify_update_program(sgd_reference_program())
    parameter = torch.ones(16)
    inputs = UpdateInputs(
        parameter,
        torch.full_like(parameter, 2.0),
        torch.zeros_like(parameter),
        torch.zeros_like(parameter),
        0.0,
        1e-3,
    )
    eager = UpdateInterpreter(verified)(inputs)
    backend = UpdateBackend(verified).step(inputs)
    assert torch.equal(eager.delta, backend.delta)
    assert torch.allclose(eager.delta, torch.full_like(parameter, -2e-3))


def test_random_update_programs_verify_and_remain_bounded() -> None:
    generator = torch.Generator().manual_seed(72)
    for _ in range(50):
        verified = verify_update_program(random_update_program(generator))
        assert len(verified.canonical.nodes) <= 32


def test_clip_requires_a_nonzero_bound_and_irrelevant_attributes_are_rejected() -> None:
    leaves = (
        UpdateNode("w", UpdateOp.PARAMETER),
        UpdateNode("g", UpdateOp.GRADIENT),
        UpdateNode("m1", UpdateOp.SLOT1),
        UpdateNode("m2", UpdateOp.SLOT2),
    )
    missing = OptimizerUpdateProgram(
        "missing_clip_bound",
        leaves + (UpdateNode("delta", UpdateOp.CLIP, ("g",)),),
        "delta",
        "m1",
        "m2",
    )
    with pytest.raises(ValueError, match="CLIP"):
        verify_update_program(missing)
    irrelevant = OptimizerUpdateProgram(
        "irrelevant_value",
        leaves + (UpdateNode("delta", UpdateOp.NEGATE, ("g",), 1.0),),
        "delta",
        "m1",
        "m2",
    )
    with pytest.raises(ValueError, match="value"):
        verify_update_program(irrelevant)


def test_optimizer_slot_budget_is_enforced() -> None:
    with pytest.raises(ValueError, match="slot budget"):
        verify_update_program(sgd_reference_program(), budget=UpdateBudget(maximum_slots=1))


def test_update_transaction_rolls_back_exactly() -> None:
    parameter = torch.ones(8)
    slot1 = torch.zeros(8)
    slot2 = torch.zeros(8)
    before = update_state_sha256(parameter, slot1, slot2)
    result = UpdateInterpreter(verify_update_program(sgd_reference_program()))(
        UpdateInputs(parameter, torch.ones(8), slot1, slot2, 0.0, 1e-3)
    )
    transaction = UpdateTransaction(parameter, slot1, slot2)
    transaction.begin()
    transaction.apply(result)
    assert transaction.rollback() == before


def test_optimizer_update_ir_smoke_certification_has_no_failures() -> None:
    report = certify_optimizer_update_ir(UpdateCertificationConfig.smoke(), run_cuda=False)
    assert report["status"] == "TECHNICAL_SMOKE_ONLY"
    assert report["failures"] == []
    assert report["scientific_discovery_claims_allowed"] is False


def test_update_search_smoke_and_analysis_are_nonconfirmatory(tmp_path: Path) -> None:
    run = run_update_search_lineage(
        UpdateLineageConfig.smoke(),
        tmp_path / "run",
        update_certification_sha256="c" * 64,
        device=torch.device("cpu"),
    )
    assert run["status"] == "TECHNICAL_SMOKE_ONLY"
    assert run["architecture_cosearched"] is False
    assert all(candidate["short"]["recovery_auc_delta"] is None for candidate in run["candidates"])
    assert all(candidate["short"]["locked_observed"] is False for candidate in run["candidates"])
    proposals = [
        event.payload
        for event in AtlasStore(tmp_path / "run/atlas").read_events()
        if event.kind == "UPDATE_PROPOSAL"
    ]
    assert proposals
    assert all(
        isinstance(item["policy_probability"], float)
        and 0.0 < item["policy_probability"] <= 1.0
        and item["policy_probability_is_exact_for_serialized_program"] is True
        for item in proposals
    )
    analysis = analyze_update_search_root(tmp_path, bootstrap_replicates=100)
    assert analysis["status"] == "PILOT_UNDERPOWERED"
    assert analysis["galaxy2_advance_allowed"] is False
