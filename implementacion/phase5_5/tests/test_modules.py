from __future__ import annotations

import torch

from neurodev_phase55.modules import EXPERT_KINDS, ExpertKind, JointModularOrganism, build_expert


def test_every_prefabricated_expert_preserves_btd_shape() -> None:
    inputs = torch.randn(3, 24, 32)
    for kind in EXPERT_KINDS:
        assert build_expert(kind, 32)(inputs).shape == inputs.shape


def test_new_expert_is_function_preserving_under_hard_route() -> None:
    torch.manual_seed(8)
    model = JointModularOrganism(model_dimension=32)
    inputs = torch.randn(4, 24, 16)
    before, _ = model(inputs, mode="hard")
    new_index = model.add_expert(ExpertKind.GATED_RESIDUAL)
    after, decision = model(inputs, mode="hard")
    assert torch.equal(before, after)
    assert new_index not in decision.selected


def test_hard_route_executes_one_expert() -> None:
    model = JointModularOrganism(
        model_dimension=32,
        kinds=(ExpertKind.MLP, ExpertKind.CONV1D, ExpertKind.ATTENTION),
    )
    calls = [0, 0, 0]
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
    assert calls[decision.selected[0]] == 1
