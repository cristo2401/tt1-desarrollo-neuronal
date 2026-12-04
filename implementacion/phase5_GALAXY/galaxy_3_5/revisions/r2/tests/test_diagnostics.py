from types import SimpleNamespace

import torch

from galaxy35r2.diagnostics import episode_measure, intervene


class SealedMemory(torch.nn.Module):
    def forward(self, tokens, state):
        incoming = state.get("public", {})
        cue = tokens[:, 0, 0]
        stored = incoming.get("P/m", torch.zeros_like(cue))
        value = torch.where(cue != 0, cue, stored)
        return (
            torch.stack((-value, value), -1),
            {"public": {"P/m": value}, "private": {}},
            len(value),
        )


def test_state_instrument_positive_and_absent_negative():
    x = torch.zeros(4, 2, 8, 48)
    x[:, 0, 0, 0] = torch.tensor([-1.0, -1.0, 1.0, 1.0])
    y = torch.tensor([[0, 0], [0, 0], [1, 1], [1, 1]])
    panel = SimpleNamespace(
        device_tensors=lambda _: (
            x.flatten(0, 1),
            y.flatten(),
            torch.zeros(8, dtype=torch.bool),
        )
    )
    model = SealedMemory()
    assert episode_measure(model, panel)["accuracy_target_call"] == 1
    assert episode_measure(model, panel, "P")["accuracy_target_call"] == 0.5
    assert (
        episode_measure(model, panel, "P", torch.tensor([2, 3, 0, 1]))[
            "accuracy_target_call"
        ]
        == 0
    )
    assert not episode_measure(model, panel, "Q")["available"]


def test_state_intervention_does_not_mutate_other_branch_or_input():
    state = {
        "public": {"P/s": torch.arange(3), "Q/s": torch.ones(3)},
        "private": {"P/t": torch.arange(3), "Q/t": torch.ones(3)},
    }
    changed = intervene(state, "P")
    assert all(
        set(v) == {"Q/" + ("s" if k == "public" else "t")} for k, v in changed.items()
    )
    assert len(state["public"]) == 2 and len(state["private"]) == 2
