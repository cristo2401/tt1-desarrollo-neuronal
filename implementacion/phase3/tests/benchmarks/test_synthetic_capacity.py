import torch

from neurodev_phase3.benchmarks.synthetic_capacity import SyntheticTask, synthetic_lifetime


def test_synthetic_capacity_suite_is_complete_and_reproducible() -> None:
    first = synthetic_lifetime(40, 12)
    second = synthetic_lifetime(40, 12)
    assert tuple(batch.task for batch in first) == tuple(SyntheticTask)
    assert all(batch.observations.shape == (40, 2) for batch in first)
    assert all(
        torch.equal(a.observations, b.observations) for a, b in zip(first, second, strict=True)
    )
    assert all(torch.isfinite(batch.observations).all() for batch in first)
