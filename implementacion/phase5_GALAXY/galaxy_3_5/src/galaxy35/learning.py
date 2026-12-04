"""Bounded, grouped development experiment; never consumes a reserved cohort."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_galaxy2.durability import (
    derived_seed,
    load_checkpoint,
    load_json,
    save_checkpoint,
    save_json,
)
from neurodev_galaxy2.provenance import file_sha256
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

from .analysis import choose, collect, grouped_ci, uniform
from .common import ROOT, capture_rng, put, resource_guard, restore_rng
from .models import (
    CONFIGS,
    PairPredictor,
    ablate,
    graph_batch,
    normalizer,
    objective,
    table,
)


def fold_indices(pools, fold):
    train, test = [], []
    for i, pool in enumerate(pools):
        q = pool["query"]
        held = int(q["block"].rsplit("_", 1)[1]) % 3 == fold
        if held and q["data_replica"] == 1:
            test.append(i)
        elif not held and q["data_replica"] == 0:
            train.append(i)
    train_blocks = {pools[i]["query"]["block"] for i in train}
    test_blocks = {pools[i]["query"]["block"] for i in test}
    if not train or not test or train_blocks & test_blocks:
        raise ValueError("invalid grouped fold")
    return train, test


def export_estimator(estimator, kind):
    if kind in ("ridge", "additive"):
        return {
            "kind": "ridge",
            "coef": estimator.coef_.tolist(),
            "intercept": estimator.intercept_.tolist(),
        }
    return {
        "kind": "tree",
        "trees": [
            {
                "left": e.tree_.children_left.tolist(),
                "right": e.tree_.children_right.tolist(),
                "feature": e.tree_.feature.tolist(),
                "threshold": e.tree_.threshold.tolist(),
                "value": e.tree_.value[:, :, 0].tolist(),
            }
            for e in estimator.estimators_
        ],
    }


def predict_exported(record, x):
    if record["kind"] == "ridge":
        return x @ np.asarray(record["coef"]).T + np.asarray(record["intercept"])
    predictions = []
    for tree in record["trees"]:
        values = []
        for row in x:
            node = 0
            while tree["left"][node] != -1:
                node = (
                    tree["left"][node]
                    if row[tree["feature"][node]] <= tree["threshold"][node]
                    else tree["right"][node]
                )
            values.append(tree["value"][node])
        predictions.append(values)
    return np.mean(predictions, 0)


def fit_member(
    config,
    x_train,
    y_train,
    g_train,
    x_test,
    g_test,
    *,
    seed,
    directory,
    device="cpu",
    epochs=120,
    pause_after=None,
):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    identity = {
        "config": config,
        "seed": seed,
        "epochs": epochs,
        "device": device,
        "train": canonical_sha256(
            {"x": x_train.tolist(), "y": y_train.tolist(), "g": g_train}
        ),
        "test_features": canonical_sha256({"x": x_test.tolist(), "g": g_test}),
    }
    center, scale = normalizer(x_train)
    tx, vx = (x_train - center) / scale, (x_test - center) / scale
    result_path = directory / "predictions.json"
    if result_path.exists():
        result = load_json(result_path)
        if result["identity"] != identity:
            raise ValueError("fitted member identity changed")
        return result
    started = time.perf_counter()
    if config["kind"] in ("ridge", "tree", "additive"):
        if not np.isfinite(y_train).all():
            raise ValueError("tabular head requires complete labels; no imputation")
        target = y_train.copy()
        if config["kind"] == "additive":
            target[:, 1] = 0  # Structural zero, not an imputed missing target.
        estimator = (
            ExtraTreesRegressor(
                n_estimators=64,
                max_depth=5,
                min_samples_leaf=8,
                random_state=seed % (2**32 - 1),
                n_jobs=1,
            )
            if config["kind"] == "tree"
            else Ridge(alpha=10)
        )
        estimator.fit(tx, target)
        exported = export_estimator(estimator, config["kind"])
        put(
            directory / "model.json",
            {
                "identity": identity,
                "normalizer": {"center": center.tolist(), "scale": scale.tolist()},
                "estimator": exported,
            },
        )
        prediction = estimator.predict(vx)
        if not np.allclose(
            predict_exported(exported, vx), prediction, atol=1e-5, rtol=1e-5
        ):
            raise AssertionError("portable tree/ridge export differs")
        parameters, completed_epochs, elapsed = None, 0, 0
    else:
        torch.manual_seed(seed)
        model = PairPredictor(config, tx.shape[1], len(g_train[0][0]["nodes"][0])).to(
            device
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.002, weight_decay=0.01, foreach=False
        )
        train_x, target = (
            torch.tensor(tx, device=device),
            torch.tensor(y_train, device=device),
        )
        test_x = torch.tensor(vx, device=device)
        train_g, test_g = graph_batch(g_train, device), graph_batch(g_test, device)
        start, elapsed = 0, 0
        checkpoint = directory / "checkpoint.json"
        if checkpoint.exists():
            saved = load_checkpoint(checkpoint, device=torch.device(device))
            if saved["identity"] != identity:
                raise ValueError("predictor checkpoint identity changed")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            restore_rng(saved["rng"])
            start, elapsed = saved["epoch"], saved["seconds"]
        for epoch in range(start + 1, epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            prediction = model(train_x, train_g)
            loss = objective(prediction, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite predictor loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 3, error_if_nonfinite=True, foreach=False
            )
            optimizer.step()
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise FloatingPointError("nonfinite predictor weights")
            save_checkpoint(
                checkpoint,
                {
                    "identity": identity,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "rng": capture_rng(),
                    "epoch": epoch,
                    "seconds": elapsed + time.perf_counter() - started,
                    "center": torch.tensor(center),
                    "scale": torch.tensor(scale),
                    "dimensions": {
                        "tab_width": tx.shape[1],
                        "node_width": len(g_train[0][0]["nodes"][0]),
                    },
                },
            )
            if pause_after is not None and epoch >= pause_after:
                return {"status": "PAUSED", "epoch": epoch}
        model.eval()
        with torch.inference_mode():
            prediction = model(test_x, test_g).cpu().numpy()
        parameters = sum(p.numel() for p in model.parameters())
        completed_epochs = epochs
    return put(
        result_path,
        {
            "identity": identity,
            "prediction_pp": np.asarray(prediction).tolist(),
            "parameters": parameters,
            "epochs": completed_epochs,
            "seconds": elapsed + time.perf_counter() - started,
            "calibrated_intervals_available": False,
        },
    )


def evaluate(pools, prediction):
    prediction = np.asarray(prediction).reshape(len(pools), 4, 3) / 100
    marginal = prediction[:, :, 0] + prediction[:, :, 1]
    orders = [
        sorted(range(4), key=lambda j: (-marginal[i, j], j)) for i in range(len(pools))
    ]
    selected = [choose(p, order) for p, order in zip(pools, orders, strict=True)]
    random = [uniform(p) for p in pools]
    largest = [
        choose(
            p,
            sorted(
                range(4),
                key=lambda j: (
                    -p["candidates"][j]["program"]["graph"]["costs"][
                        "resident_parameters"
                    ],
                    j,
                ),
            ),
        )
        for p in pools
    ]
    baseline = [p["P"]["outer"]["B"]["accuracy"] for p in pools]
    actual = np.asarray([[c["marginal_B"] for c in p["candidates"]] for p in pools])
    interaction = np.asarray(
        [[c["interaction_B"] for c in p["candidates"]] for p in pools]
    )
    first = [
        p["candidates"][order[0]]["marginal_B"]
        for p, order in zip(pools, orders, strict=True)
    ]
    results = {
        "vs_P": grouped_ci(
            [r["B"] - b for r, b in zip(selected, baseline)], pools, repeats=1000
        ),
        "vs_uniform": grouped_ci(
            [r["B"] - b["B"] for r, b in zip(selected, random)], pools, repeats=1000
        ),
        "vs_size": grouped_ci(
            [r["B"] - b["B"] for r, b in zip(selected, largest)], pools, repeats=1000
        ),
        "mean_delta_A_vs_P": float(
            np.mean(
                [
                    r["A"] - p["P"]["outer"]["A"]["accuracy"]
                    for r, p in zip(selected, pools)
                ]
            )
        ),
        "mean_vs_NOOP": float(
            np.mean(
                [
                    r["B"] - p["NOOP"]["outer"]["B"]["accuracy"]
                    for r, p in zip(selected, pools)
                ]
            )
        ),
        "marginal_MAE": float(np.nanmean(abs(marginal - actual))),
        "interaction_MAE": float(np.nanmean(abs(prediction[:, :, 1] - interaction))),
        "first_recommendation_marginal_B": float(np.mean(first)),
        "chosen_no_addition": sum(r["choice"] is None for r in selected),
        "by_layout": {},
        "leave_one_block_out_vs_size": {},
    }
    diffs = np.asarray([r["B"] - b["B"] for r, b in zip(selected, largest)])
    for layout in ("SET", "SEQUENCE", "GRID"):
        ix = [i for i, p in enumerate(pools) if p["query"]["layout"] == layout]
        results["by_layout"][layout] = {
            "vs_size": float(diffs[ix].mean()),
            "vs_uniform": float(
                np.mean([selected[i]["B"] - random[i]["B"] for i in ix])
            ),
        }
    # Preserve equal layout weights when removing one block.
    for block in sorted({p["query"]["block"] for p in pools}):
        means = [
            np.mean(
                [
                    diffs[i]
                    for i, p in enumerate(pools)
                    if p["query"]["layout"] == layout and p["query"]["block"] != block
                ]
            )
            for layout in ("SET", "SEQUENCE", "GRID")
        ]
        results["leave_one_block_out_vs_size"][block] = float(np.mean(means))
    return results


def run(output, catalog, *, device="cuda"):
    if catalog["cohort"] != "pilot":
        raise ValueError("pilot learner cannot touch calibration or reserved cohorts")
    load_json(output / "completed.json")
    directory = output / "learning"
    directory.mkdir(exist_ok=True)
    paths = [
        ROOT / "src/galaxy35" / name
        for name in ("analysis.py", "models.py", "learning.py")
    ]
    paths += [ROOT / "LEARNING_PILOT_PROTOCOL.md"]
    put(
        directory / "freeze.json",
        {
            "files": {str(p): file_sha256(p) for p in paths},
            "catalog": file_sha256(output / "catalog.json"),
            "data_freeze": file_sha256(output / "freeze.json"),
            "configs": list(CONFIGS),
            "device": device,
            "epochs": 120,
            "seeds": 3,
            "folds": 3,
            "outer_test_is_development_only": True,
        },
    )
    pools = collect(output, catalog, 256)
    x, y, graphs, _, spans = table(pools)
    if not np.isfinite(y).all():
        raise ValueError(
            "pilot has missing labels: register head-specific support before fitting"
        )
    folds = [fold_indices(pools, fold) for fold in range(3)]
    put(
        directory / "splits.json",
        {
            "folds": [
                {
                    "train_queries": [pools[i]["query"] for i in train],
                    "test_queries": [pools[i]["query"] for i in test],
                }
                for train, test in folds
            ]
        },
    )
    selected_indices = sorted(i for _, test in folds for i in test)
    if len(set(selected_indices)) != len(selected_indices):
        raise ValueError("overlapping out-of-fold queries")
    result = {
        "stage": "PILOT_SUPERVISED_DIAGNOSTIC",
        "configs": {},
        "evaluated_pools": len(selected_indices),
        "ensembles": "three members per configuration; no free ensemble",
        "confirmatory": False,
        "automatic_deployment_allowed": False,
        "memory_head": None,
        "repair_head": None,
        "calibration": None,
    }
    for config in CONFIGS:
        prepared = ablate(x, spans, config)
        targets = y.copy()
        if config["kind"] == "additive":
            targets[:, 2] = [100 * c["solo_A"] for p in pools for c in p["candidates"]]
        forecasts = np.full((len(pools), 4, 3), np.nan)
        costs = []
        for fold, (train, test) in enumerate(folds):
            train_rows = [4 * i + j for i in train for j in range(4)]
            test_rows = [4 * i + j for i in test for j in range(4)]
            members = []
            for member in range(3):
                resource_guard(directory, device=device)
                seed = derived_seed("GALAXY35_PILOT_LEARNING", fold, member)
                save_json(
                    directory / "live_status.json",
                    {
                        "status": "RUNNING",
                        "config": config["name"],
                        "fold": fold,
                        "member": member,
                    },
                )
                record = fit_member(
                    config,
                    prepared[train_rows],
                    targets[train_rows],
                    [graphs[i] for i in train_rows],
                    prepared[test_rows],
                    [graphs[i] for i in test_rows],
                    seed=seed,
                    directory=directory
                    / config["name"]
                    / f"fold_{fold}_member_{member}",
                    device=device,
                )
                members.append(record["prediction_pp"])
                costs.append(
                    {k: record[k] for k in ("parameters", "epochs", "seconds")}
                )
            forecasts[test] = np.mean(members, axis=0).reshape(len(test), 4, 3)
        # Predictions become immutable before selection/evaluation uses B-internal labels.
        put(
            directory / config["name"] / "oof_predictions.json",
            {
                "queries": [pools[i]["query"] for i in selected_indices],
                "prediction_pp": forecasts[selected_indices].tolist(),
                "costs": costs,
            },
        )
        result["configs"][config["name"]] = {
            "metrics": evaluate(
                [pools[i] for i in selected_indices], forecasts[selected_indices]
            ),
            "fits": costs,
        }
        print(f"completed predictor diagnostic: {config['name']}", flush=True)
    save_json(directory / "live_status.json", {"status": "COMPLETE", "fits": 108})
    return put(directory / "results.json", result)
