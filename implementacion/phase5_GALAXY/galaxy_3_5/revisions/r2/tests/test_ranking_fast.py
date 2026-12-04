import copy

import pytest
import torch
from galaxy35.common import initialize

from galaxy35r2.models import objective as original
from galaxy35r2.ranking_fast import objective as optimized


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("seed", range(10))
def test_exact_ranking_value_and_gradient(device, seed):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    initialize()
    generator = torch.Generator().manual_seed(seed)
    target = torch.randint(-1000, 1000, (256, 2), generator=generator).float() * (
        100 / 1024
    )
    target[::7, 0] = float("nan")
    target[::11, 1] = float("nan")
    groups = torch.randperm(64, generator=generator).repeat_interleave(4).to(device)
    target = target.to(device)
    a = torch.randn(256, 2, generator=generator).to(device).requires_grad_()
    b = a.detach().clone().requires_grad_()
    x, y = original(a, target, groups), optimized(b, target, groups)
    x.backward()
    y.backward()
    assert torch.equal(x, y) and torch.equal(a.grad, b.grad)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_exact_eight_optimizer_updates(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    initialize()
    torch.manual_seed(352016)
    a = torch.nn.Sequential(
        torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 2)
    ).to(device)
    b = copy.deepcopy(a)
    optimizers = [
        torch.optim.AdamW(m.parameters(), lr=0.001, foreach=False) for m in (a, b)
    ]
    x = torch.randn(256, 8).to(device)
    y = (torch.randint(-500, 500, (256, 2)).float() * (100 / 1024)).to(device)
    ids = torch.randperm(64).repeat_interleave(4).to(device)
    for _ in range(8):
        for model, optimizer, loss in zip(
            (a, b), optimizers, (original, optimized), strict=True
        ):
            optimizer.zero_grad(set_to_none=True)
            loss(model(x), y, ids).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3, foreach=False)
            optimizer.step()
        assert all(
            torch.equal(p, q)
            for p, q in zip(a.parameters(), b.parameters(), strict=True)
        )
