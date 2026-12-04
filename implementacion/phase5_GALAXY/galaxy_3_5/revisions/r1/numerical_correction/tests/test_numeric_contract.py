import inspect

import numpy as np
import pytest
import torch
from galaxy35.common import initialize
from galaxy35.models import normalizer as legacy_normalizer
from galaxy35r1n.learning import CONFIGS, fit_member
from galaxy35r1n.numerics import normalizer, validate_effects


def test_corrective_fit_has_no_training_or_split_changes():
    from galaxy35r1 import learning as original
    from galaxy35r1n import learning as corrected

    for name in ("fit_member", "fold_indices", "expanded_table", "ranking_loss"):
        assert inspect.getsource(getattr(original, name)) == inspect.getsource(
            getattr(corrected, name)
        )
    assert corrected.SEEDS == original.SEEDS
    assert (
        tuple(
            {k: v for k, v in row.items() if k != "normalization_revision"}
            for row in corrected.CONFIGS
        )
        == original.CONFIGS
    )


def test_exact_constant_cannot_receive_spurious_scale():
    values = np.full((1536, 151), np.float32(5.26269006729126), dtype=np.float32)
    _, old_scale = legacy_normalizer(values)
    assert (old_scale != 1).any()  # Reproduce the original float32 reduction bug.
    center, scale = normalizer(values)
    assert np.all(scale == 1) and np.array_equal(center, values[0])
    assert np.all((values - center) / scale == 0)
    assert np.max(abs((np.zeros_like(values) - center) / scale)) < 6


def test_float64_reference_and_row_invariance():
    rng = np.random.default_rng(351)
    values = rng.normal(size=(1536, 10)).astype(np.float32)
    values[:, 0] = 5.26269006729126
    center, scale = normalizer(values)
    expected = values.astype(np.float64)
    assert np.allclose(center, expected.mean(0), atol=1e-7)
    assert np.allclose(scale[1:], expected.std(0)[1:], atol=1e-7)
    for changed in (values[::-1], np.concatenate([values, values])):
        c, s = normalizer(changed)
        assert np.array_equal(c, center) and np.array_equal(s, scale)
    with pytest.raises(ValueError):
        normalizer(np.full((3, 2), np.nan))


def test_physical_effect_guard_never_clips():
    good = np.array([[1.0, 2.0, -3.0], [100.0, -200.0, 100.0]])
    assert np.array_equal(validate_effects(good), good)
    for bad in (
        np.array([[9790.0, 0.0, 0.0]]),
        np.array([[99.0, 99.0, 0.0]]),
        np.array([[0.0, 0.0, np.nan]]),
    ):
        with pytest.raises(ValueError):
            validate_effects(bad)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_corrective_fit_resume(tmp_path, device):
    initialize()
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    rng = np.random.default_rng(351)
    x, y = (
        rng.normal(size=(16, 151)).astype(np.float32),
        rng.normal(size=(16, 3)).astype(np.float32),
    )
    x[:, 6] = 5.26269006729126
    graph = {"nodes": [[1.0, 0.0], [0.0, 1.0]], "edges": [[0, 1, 0]]}
    graphs = [(graph, graph)] * 16
    args = (CONFIGS[-1], x, y, graphs, x, graphs)
    kwargs = {"seed": 3511, "device": device, "epochs": 3}
    full = fit_member(*args, directory=tmp_path / "full", **kwargs)
    fit_member(*args, directory=tmp_path / "resume", pause_after=1, **kwargs)
    resumed = fit_member(*args, directory=tmp_path / "resume", **kwargs)
    assert full["prediction_pp"] == resumed["prediction_pp"]
