from __future__ import annotations

import torch

from neurodev_phase5.experiments.learned_suite import (
    LearnedStructuralNeedSuite,
    NeedVariant,
    SuitePartition,
)
from neurodev_phase5.experiments.modular_model import HeterogeneousSequenceOrganism
from neurodev_phase5.modules.primitives import ModuleKind
from neurodev_phase5.tasks.structural_need_suite import StructuralNeed


def test_learned_suite_is_reproducible_and_partitions_are_disjoint() -> None:
    suite = LearnedStructuralNeedSuite(51)
    variant = NeedVariant(StructuralNeed.LOCAL_MOTIF, 2)
    first = suite.sample(variant, 8, partition=SuitePartition.EVO, step=3)
    repeated = suite.sample(variant, 8, partition=SuitePartition.EVO, step=3)
    held = suite.sample(variant, 8, partition=SuitePartition.TEST, step=3)
    assert torch.equal(first.observations, repeated.observations)
    assert not torch.equal(first.observations, held.observations)
    assert first.task_id_given_to_model is False


def test_experimental_hard_route_skips_inactive_expert() -> None:
    torch.manual_seed(7)
    model = HeterogeneousSequenceOrganism(
        16, 16, 2, (ModuleKind.MLP, ModuleKind.CONV1D)
    )
    calls = [0, 0]
    hooks = [
        module.register_forward_hook(
            lambda _module, _inputs, _output, index=index: calls.__setitem__(
                index, calls[index] + 1
            )
        )
        for index, module in enumerate(model.experts)
    ]
    _, decision = model(torch.randn(4, 24, 16), mode="hard")
    for hook in hooks:
        hook.remove()
    assert sum(calls) == 1
    assert calls[decision.selected_indices[0]] == 1
    assert decision.active_flops < decision.all_flops


def test_new_expert_is_hidden_from_preserved_route_until_exposure() -> None:
    torch.manual_seed(9)
    model = HeterogeneousSequenceOrganism(16, 16, 2)
    inputs = torch.randn(5, 24, 16)
    before, _ = model(inputs, mode="hard")
    index = model.add_expert(ModuleKind.ATTENTION_LITE)
    after, decision = model(inputs, mode="hard")
    assert index not in decision.selected_indices
    assert torch.equal(before, after)
