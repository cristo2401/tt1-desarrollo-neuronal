from __future__ import annotations

import copy

import pytest
import torch
from torch.utils.data import DataLoader

from neurodev_phase5sol.arena import ArenaSplit, PrimitiveArena
from neurodev_phase5sol.baselines import (
    ArenaInputSpec,
    StaticArenaBaseline,
    T1ShamRecycler,
)
from neurodev_phase5sol.model import CompatibilityRecycler
from neurodev_phase5sol.primitives import (
    PrimitiveLayout,
    PrimitiveRole,
    PrimitiveSource,
    primitive_batch,
)


def _arena_batch(batch_size: int = 4) -> tuple[ArenaInputSpec, dict[str, torch.Tensor]]:
    dataset = PrimitiveArena(samples_per_program=4).dataset(ArenaSplit.TRAIN_DISCOVERY)
    spec = ArenaInputSpec.from_sample(dataset[0])
    batch = next(iter(DataLoader(dataset, batch_size=batch_size, shuffle=False)))
    return spec, batch


def test_static_baseline_uses_complete_public_arena_interface_without_target() -> None:
    spec, batch = _arena_batch()
    model = StaticArenaBaseline(spec, width=128, depth=2)
    logits = model(batch)
    assert logits.shape == (4, 2)
    assert model.architecture()["selection_uses_performance"] is False
    assert model.architecture()["input"] == spec.to_dict()
    assert spec.to_dict()["contains_program_id"] is False
    assert spec.to_dict()["contains_target"] is False

    changed_target = dict(batch)
    changed_target["target"] = 1 - batch["target"]
    assert torch.equal(model(batch), model(changed_target))


def test_static_baseline_analytic_counts_are_exact_and_deterministic() -> None:
    spec, batch = _arena_batch(batch_size=3)
    torch.manual_seed(591)
    first = StaticArenaBaseline(spec, width=192, depth=3)
    torch.manual_seed(591)
    second = StaticArenaBaseline(spec, width=192, depth=3)
    assert first.analytic_parameter_count == sum(
        parameter.numel() for parameter in first.parameters()
    )
    assert first.analytic_parameter_count == second.analytic_parameter_count
    assert first.analytic_forward_macs(3) == second.analytic_forward_macs(3)
    assert torch.equal(first(batch), second(batch))


def test_static_baseline_rejects_shape_and_kind_contract_violations() -> None:
    spec, batch = _arena_batch()
    model = StaticArenaBaseline(spec, width=128, depth=2)
    wrong_shape = dict(batch)
    wrong_shape["instructions"] = batch["instructions"][:, :-1]
    with pytest.raises(ValueError, match="instructions"):
        model(wrong_shape)
    wrong_kind = dict(batch)
    wrong_kind["data_kind"] = batch["data_kind"].clone()
    wrong_kind["data_kind"][0, 0] = spec.kind_cardinality
    with pytest.raises(ValueError, match="type code"):
        model(wrong_kind)


def test_t1_sham_executes_replay_without_changing_output_or_gradients() -> None:
    torch.manual_seed(592)
    primitives = primitive_batch(
        torch.randn(2, 8, 48),
        role=PrimitiveRole.PHENOTYPE,
        layout=PrimitiveLayout.SET,
        source_type=PrimitiveSource.LANGUAGE,
    )
    bare = CompatibilityRecycler(dimension=48, heads=4, iterations=1)
    sham_base = copy.deepcopy(bare)
    wrapper = T1ShamRecycler(sham_base)

    expected = bare(primitives)
    observed = wrapper(primitives)
    assert torch.equal(observed.values, expected.values)
    assert wrapper.last_audit is not None
    assert wrapper.last_audit.sham_forward_executed
    assert not wrapper.last_audit.sham_has_gradient_path
    assert wrapper.last_audit.maximum_replay_delta == 0.0

    expected.values.square().sum().backward()
    observed.values.square().sum().backward()
    for expected_parameter, observed_parameter in zip(
        bare.parameters(), sham_base.parameters(), strict=True
    ):
        if expected_parameter.grad is None:
            assert observed_parameter.grad is None
        else:
            assert observed_parameter.grad is not None
            assert torch.equal(expected_parameter.grad, observed_parameter.grad)


def test_t1_sham_rejects_non_t1_recycler() -> None:
    with pytest.raises(ValueError, match="T=1"):
        T1ShamRecycler(CompatibilityRecycler(iterations=2))
