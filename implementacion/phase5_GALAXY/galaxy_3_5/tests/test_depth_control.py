import numpy as np
import torch
from galaxy35.common import initialize
from galaxy35.depth_control import UnsharedDepth, member
from test_models import small_graph


def test_depth_control_has_independent_live_parameters():
    initialize()
    torch.manual_seed(35)
    model = UnsharedDepth(8, 3)
    pointers = [{p.data_ptr() for p in layer.parameters()} for layer in model.layers]
    assert all(not pointers[i] & pointers[j] for i in range(3) for j in range(i))
    assert not hasattr(model, "refine")
    assert sum(p.numel() for p in model.parameters()) < 100_000


def test_depth_control_checkpoint_resume(tmp_path):
    initialize()
    rng = np.random.default_rng(35)
    x, y = (
        rng.normal(size=(8, 8)).astype(np.float32),
        rng.normal(size=(8, 3)).astype(np.float32),
    )
    graphs = [(small_graph(), small_graph())] * 8
    kwargs = {
        "x": x,
        "y": y,
        "g": graphs,
        "vx": x,
        "vg": graphs,
        "seed": 35,
        "device": "cpu",
        "epochs": 3,
    }
    direct = member(**kwargs, directory=tmp_path / "direct")
    partial = member(**kwargs, directory=tmp_path / "resume", pause_after=1)
    assert partial["status"] == "PAUSED"
    resumed = member(**kwargs, directory=tmp_path / "resume")
    np.testing.assert_array_equal(direct["prediction_pp"], resumed["prediction_pp"])
