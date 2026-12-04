import pytest
import torch
from galaxy35r1.attribution import intervene


def test_only_target_namespace_changes():
    x = torch.arange(6).reshape(3, 2)
    state = {"public": {"P/state": x}, "private": {"Q/state": x + 1}}
    order = torch.tensor([2, 0, 1])
    reset = intervene(state, "Q")
    assert reset["private"] == {} and reset["public"]["P/state"] is x
    permuted = intervene(state, "Q", order)
    assert torch.equal(permuted["private"]["Q/state"], (x + 1)[order])
    assert permuted["public"]["P/state"] is x
    assert torch.equal(state["private"]["Q/state"], x + 1)
    with pytest.raises(ValueError):
        intervene(state, "foreign")
