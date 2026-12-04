import copy

import numpy as np
import pytest
import torch
from galaxy35.common import initialize
from galaxy35r1.learning import (
    CONFIGS,
    expanded_table,
    fit_member,
    fold_indices,
    ranking_loss,
)
from neurodev_galaxy2.durability import load_checkpoint


def test_ranking_direction_and_deadzone():
    target = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]
    )
    assert ranking_loss(target, target) < ranking_loss(-target, target)
    assert ranking_loss(target, target * 0) == 0
    assert ranking_loss(target, target * 0.1) == 0
    assert torch.isfinite(ranking_loss(target, target * float("nan")))
    with pytest.raises(ValueError):
        ranking_loss(target[:3], target[:3])


def synthetic_pools():
    graph = {
        "summary": [1.0, 2.0],
        "nodes": [[1.0, 0.0], [0.0, 1.0]],
        "edges": [[0, 1, 0]],
    }
    pools = []
    for block in range(6):
        for replica in range(4):
            for policy in ("strict", "private"):
                pools.append(
                    {
                        "query": {
                            "block": f"b_{block}",
                            "data_replica": replica,
                            "policy": policy,
                        },
                        "features": {"P": [0.0], "context": [1.0]},
                        "p_program": {"graph": graph},
                        "candidates": [
                            {
                                "program": {
                                    "program_sha256": f"root_{block}_{j}",
                                    "graph": graph,
                                },
                                "index": j,
                                "features": {
                                    "Q": [1.0],
                                    "relation": [0.0],
                                    "gradient_probe": [float(j)] * 22,
                                },
                                "solo_B": 0.01 * j,
                                "interaction_B": 0.001,
                                "marginal_A": -0.01,
                            }
                            for j in range(4)
                        ],
                    }
                )
    return pools


def test_folds_hold_out_roots_and_streams():
    pools = synthetic_pools()
    seen = []
    for fold in range(3):
        train, test = fold_indices(pools, fold)
        assert {pools[i]["query"]["block"] for i in train}.isdisjoint(
            {pools[i]["query"]["block"] for i in test}
        )
        assert {pools[i]["query"]["data_replica"] for i in train} == {0, 1}
        assert {pools[i]["query"]["data_replica"] for i in test} == {2, 3}
        seen += test
    assert len(seen) == len(set(seen)) == len(pools) // 2


def test_feature_whitelist_excludes_results_and_ids():
    original = synthetic_pools()[:2]
    changed = copy.deepcopy(original)
    for p in changed:
        p["query"] = {k: "irrelevant" for k in p["query"]}
        for c in p["candidates"]:
            c["solo_B"], c["marginal_A"], c["interaction_B"] = 999.0, 888.0, 777.0
            c["program"]["program_sha256"] = "future_label_leak"
    for enhanced in (False, True):
        assert np.array_equal(
            expanded_table(original, enhanced)[0], expanded_table(changed, enhanced)[0]
        )


@pytest.mark.parametrize("config_index,device", [(4, "cpu"), (3, "cpu"), (3, "cuda")])
def test_ranked_predictor_exact_resume(tmp_path, config_index, device):
    initialize()
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available for technical replay")
    pools = synthetic_pools()[:4]
    x, y, graphs, _, _ = expanded_table(pools, True)
    config = CONFIGS[config_index]
    args = (config, x, y, graphs, x, graphs)
    kwargs = {"seed": 3511, "device": device, "epochs": 3}
    full = fit_member(*args, directory=tmp_path / "full", **kwargs)
    partial = fit_member(*args, directory=tmp_path / "resume", pause_after=1, **kwargs)
    assert partial["status"] == "PAUSED"
    resumed = fit_member(*args, directory=tmp_path / "resume", **kwargs)
    assert full["prediction_pp"] == resumed["prediction_pp"]
    a = load_checkpoint(tmp_path / "full/checkpoint.json", device=torch.device("cpu"))
    b = load_checkpoint(tmp_path / "resume/checkpoint.json", device=torch.device("cpu"))
    for k, v in a["model"].items():
        assert torch.equal(v, b["model"][k])
    for k, row in a["optimizer"]["state"].items():
        for name, value in row.items():
            assert torch.equal(value, b["optimizer"]["state"][k][name])
    again = fit_member(*args, directory=tmp_path / "resume", **kwargs)
    assert again == resumed
