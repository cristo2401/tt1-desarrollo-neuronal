import pytest

from neurodev.core.budget import BudgetSpec, BudgetViolation, ResourceUsage
from neurodev.core.safety import SafetyKernel
from neurodev.models.mlp import build_mlp_architecture


def _kernel(max_parameters: int = 600_000) -> SafetyKernel:
    return SafetyKernel(
        budget=BudgetSpec(
            max_parameters=max_parameters,
            max_vram_bytes=1000,
            max_gpu_seconds=10.0,
            max_wall_seconds=20.0,
            max_steps=100,
        )
    )


def test_safety_rejects_large_architecture() -> None:
    with pytest.raises(BudgetViolation, match="parameters"):
        _kernel(100).validate_architecture(build_mlp_architecture("small"), 109_386)


def test_safety_seals_test_split() -> None:
    with pytest.raises(BudgetViolation, match="sealed"):
        _kernel().authorize_training_split("sealed_test")


def test_safety_rejects_resource_overrun() -> None:
    usage = ResourceUsage(params_total=10, params_active=10, global_step=101)
    with pytest.raises(BudgetViolation, match="steps"):
        _kernel().validate_usage(usage)


def test_resource_usage_enforces_active_subset() -> None:
    with pytest.raises(ValueError, match="active"):
        ResourceUsage(params_total=5, params_active=6)

