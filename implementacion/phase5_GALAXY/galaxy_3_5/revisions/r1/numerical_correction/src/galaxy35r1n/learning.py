"""Five fixed configurations, grouped ranking and disjoint roots/streams, 45 fits."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from galaxy35.analysis import choose, grouped_ci
from galaxy35.common import capture_rng, resource_guard, restore_rng
from galaxy35.learning import evaluate, export_estimator, predict_exported
from galaxy35.models import PairPredictor, graph_batch, objective, table
from galaxy35r1.analysis import collect
from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_galaxy2.durability import (
    load_checkpoint,
    load_json,
    save_checkpoint,
    save_json,
)
from neurodev_galaxy2.provenance import file_sha256
from sklearn.linear_model import Ridge
from torch.nn import functional as F

from .common import ART, ORIGINAL_ART, R1ROOT, ROOT, put, verify_freeze
from .numerics import normalizer

CONFIGS = (
    {"name": "ridge_base", "kind": "ridge", "gradient": False},
    {"name": "ridge_gradient", "kind": "ridge", "gradient": True},
    {
        "name": "attention_gradient_regression",
        "kind": "attention",
        "recycles": 3,
        "gradient": True,
    },
    {
        "name": "attention_gradient_ranking",
        "kind": "attention",
        "recycles": 3,
        "gradient": True,
        "ranking": True,
    },
    {"name": "mlp_gradient_ranking", "kind": "mlp", "gradient": True, "ranking": True},
)
CONFIGS = tuple(
    {**c, "normalization_revision": "N1_float64_constant_detection"} for c in CONFIGS
)
SEEDS = (3511, 3512, 3513)


def fold_indices(pools, fold):
    train, test = [], []
    for i, p in enumerate(pools):
        q = p["query"]
        held = int(q["block"].rsplit("_", 1)[1]) % 3 == fold
        if held and q["data_replica"] in (2, 3):
            test.append(i)
        elif not held and q["data_replica"] in (0, 1):
            train.append(i)
    train_roots = {
        c["program"]["program_sha256"] for i in train for c in pools[i]["candidates"]
    }
    test_roots = {
        c["program"]["program_sha256"] for i in test for c in pools[i]["candidates"]
    }
    if not train or not test or train_roots & test_roots:
        raise ValueError("invalid grouped split")
    return train, test


def ranking_loss(prediction, target):
    if len(prediction) % 4:
        raise ValueError("ranking requires whole four-candidate pools")
    score = (prediction[:, 0] + prediction[:, 1]).reshape(-1, 4)
    truth = (target[:, 0] + target[:, 1]).reshape(-1, 4)
    delta = truth[:, :, None] - truth[:, None, :]
    mask = torch.isfinite(delta) & (delta.abs() > 0.5)
    mask &= torch.triu(
        torch.ones(4, 4, device=prediction.device, dtype=torch.bool), diagonal=1
    )
    difference = score[:, :, None] - score[:, None, :]
    losses = F.softplus(-torch.nan_to_num(delta).sign() * difference)
    return (losses * mask).sum() / mask.sum().clamp_min(1)


def expanded_table(pools, enhanced):
    x, y, graphs, keys, spans = table(pools)
    if enhanced:
        extra = np.asarray(
            [c["features"]["gradient_probe"] for p in pools for c in p["candidates"]],
            np.float32,
        )
        x = np.concatenate((x, extra), axis=1)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite predecision features")
    return x, y, graphs, keys, spans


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
    device="cuda",
    epochs=120,
    pause_after=None,
):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if len(x_train) % 4 or len(x_test) % 4:
        raise ValueError("partial candidate pools")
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
    path = directory / "predictions.json"
    if path.exists():
        record = load_json(path)
        if record["identity"] != identity:
            raise ValueError("predictor identity changed")
        return record
    center, scale = normalizer(x_train)
    tx, vx = (x_train - center) / scale, (x_test - center) / scale
    start_time, elapsed = time.perf_counter(), 0.0
    if config["kind"] == "ridge":
        if not np.isfinite(y_train).all():
            raise ValueError("missing target: no outcome-dependent imputation")
        model = Ridge(alpha=10).fit(tx, y_train)
        exported = export_estimator(model, "ridge")
        prediction = model.predict(vx)
        if not np.allclose(
            prediction, predict_exported(exported, vx), rtol=1e-5, atol=1e-5
        ):
            raise AssertionError("portable ridge differs")
        put(
            directory / "model.json",
            {
                "identity": identity,
                "normalizer": {"center": center.tolist(), "scale": scale.tolist()},
                "estimator": exported,
            },
        )
        parameters, complete_epochs = int(model.coef_.size + model.intercept_.size), 0
    else:
        resource_guard(directory, device=device)
        torch.manual_seed(seed)
        model = PairPredictor(config, tx.shape[1], len(g_train[0][0]["nodes"][0])).to(
            device
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.001, weight_decay=0.0001, foreach=False
        )
        train_x, target, test_x = (
            torch.tensor(tx, device=device),
            torch.tensor(y_train, device=device),
            torch.tensor(vx, device=device),
        )
        train_g, test_g = graph_batch(g_train, device), graph_batch(g_test, device)
        checkpoint = directory / "checkpoint.json"
        start = 0
        if checkpoint.exists():
            saved = load_checkpoint(checkpoint, device=torch.device(device))
            if saved["identity"] != identity:
                raise ValueError("checkpoint identity changed")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            restore_rng(saved["rng"])
            start, elapsed = saved["epoch"], saved["seconds"]
        for epoch in range(start + 1, epochs + 1):
            model.train()
            generator = torch.Generator().manual_seed(seed * 1000 + epoch)
            order = torch.randperm(len(tx) // 4, generator=generator)
            losses = []
            for batch in order.split(32):
                rows = (
                    (batch[:, None] * 4 + torch.arange(4)[None, :]).flatten().to(device)
                )
                graph = {k: v[rows] for k, v in train_g.items()}
                optimizer.zero_grad(set_to_none=True)
                forecast = model(train_x[rows], graph)
                loss = objective(forecast, target[rows])
                if config.get("ranking"):
                    loss = loss + 0.25 * ranking_loss(forecast, target[rows])
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite ranking objective")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 3, error_if_nonfinite=True, foreach=False
                )
                optimizer.step()
                packed = torch.cat([p.detach().flatten() for p in model.parameters()])
                if not torch.isfinite(packed).all():
                    raise FloatingPointError("nonfinite predictor weights")
                losses.append(float(loss.detach()))
            save_checkpoint(
                checkpoint,
                {
                    "identity": identity,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "rng": capture_rng(),
                    "epoch": epoch,
                    "seconds": elapsed + time.perf_counter() - start_time,
                    "center": torch.tensor(center),
                    "scale": torch.tensor(scale),
                    "loss": float(np.mean(losses)),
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
            prediction = np.concatenate(
                [
                    model(
                        test_x[a : a + 128],
                        {k: v[a : a + 128] for k, v in test_g.items()},
                    )
                    .cpu()
                    .numpy()
                    for a in range(0, len(vx), 128)
                ]
            )
        parameters, complete_epochs = sum(p.numel() for p in model.parameters()), epochs
    return put(
        path,
        {
            "identity": identity,
            "prediction_pp": prediction.tolist(),
            "parameters": parameters,
            "epochs": complete_epochs,
            "seconds": elapsed + time.perf_counter() - start_time,
            "calibrated": False,
        },
    )


def run(catalog):
    load_json(ART / "completed.json")
    directory = ART / "learning"
    directory.mkdir(exist_ok=True)
    files = [
        Path(__file__),
        ROOT / "src/galaxy35r1n/numerics.py",
        ROOT / "src/galaxy35r1n/common.py",
        ROOT / "PROTOCOL.md",
        ROOT / "run.sh",
        R1ROOT / "src/galaxy35r1/learning.py",
        R1ROOT / "src/galaxy35r1/analysis.py",
    ]
    put(
        directory / "freeze.json",
        {
            "files": {str(p): file_sha256(p) for p in files},
            "configs": list(CONFIGS),
            "seeds": list(SEEDS),
            "epochs": 120,
            "device": "cuda",
            "data_freeze": file_sha256(ART / "data_freeze.json"),
        },
    )
    verify_freeze(directory / "freeze.json")
    pools = collect(catalog)
    folds = [fold_indices(pools, fold) for fold in range(3)]
    put(
        directory / "splits.json",
        {
            "folds": [
                {
                    "train": [pools[i]["query"] for i in train],
                    "test": [pools[i]["query"] for i in test],
                }
                for train, test in folds
            ]
        },
    )
    selected = sorted(i for _, test in folds for i in test)
    if len(selected) != len(set(selected)):
        raise ValueError("overlapping OOF queries")
    outcome = {
        "stage": "R1_N1_CORRECTIVE_DEVELOPMENT_OOF",
        "configs": {},
        "evaluated_pools": len(selected),
        "independent_blocks": 18,
        "development_fits_this_revision": 45,
        "development_fits_total": 207,
        "reserved_cohort_opened": False,
        "calibrated": False,
        "automatic_deployment_allowed": False,
    }
    predictions_by_config = {}
    for config in CONFIGS:
        x, y, graphs, _, _ = expanded_table(pools, config["gradient"])
        if not np.isfinite(y).all():
            raise ValueError(
                "missing targets; register head-specific failure treatment before further fitting"
            )
        prediction = np.full((len(pools), 4, 3), np.nan)
        costs = []
        for fold, (train, test) in enumerate(folds):
            ti = np.asarray([i * 4 + j for i in train for j in range(4)])
            vi = np.asarray([i * 4 + j for i in test for j in range(4)])
            members = []
            for seed in SEEDS:
                fitted = fit_member(
                    config,
                    x[ti],
                    y[ti],
                    [graphs[i] for i in ti],
                    x[vi],
                    [graphs[i] for i in vi],
                    seed=seed,
                    directory=directory / config["name"] / f"fold{fold}_seed{seed}",
                )
                members.append(np.asarray(fitted["prediction_pp"]))
                costs.append(
                    {k: fitted[k] for k in ("parameters", "seconds", "epochs")}
                )
                status = {
                    "stage": "learning",
                    "config": config["name"],
                    "fold": fold,
                    "seed": seed,
                    "completed": True,
                }
                save_json(ART / "learning_status.json", status)
                print(json.dumps(status), flush=True)
            prediction[test] = np.mean(members, axis=0).reshape(-1, 4, 3)
        held_pools, held_prediction = [pools[i] for i in selected], prediction[selected]
        predictions_by_config[config["name"]] = held_prediction
        result = {
            "all": evaluate(held_pools, held_prediction),
            "by_policy_and_capacity": {},
            "by_capacity": {},
            "by_episodic": {},
            "costs": costs,
        }
        for field, values in (
            ("capacity", ("mixed", "matched")),
            ("episodic", (False, True)),
        ):
            for value in values:
                ix = [
                    i
                    for i, p in enumerate(held_pools)
                    if (
                        p["query"]["pool_type"]
                        if field == "capacity"
                        else "EPISODIC" in p["query"]["mechanism"]
                    )
                    == value
                ]
                result["by_" + field][str(value)] = evaluate(
                    [held_pools[i] for i in ix], held_prediction[ix]
                )
        for policy in ("strict", "private"):
            for capacity in ("mixed", "matched"):
                ix = [
                    i
                    for i, p in enumerate(held_pools)
                    if p["query"]["policy"] == policy
                    and p["query"]["pool_type"] == capacity
                ]
                result["by_policy_and_capacity"][policy + "__" + capacity] = evaluate(
                    [held_pools[i] for i in ix], held_prediction[ix]
                )
        outcome["configs"][config["name"]] = result
        put(
            directory / (config["name"] + "_oof.json"),
            {
                "queries": [p["query"] for p in held_pools],
                "prediction_pp": held_prediction.tolist(),
                "evaluation": result,
            },
        )
    selections = {}
    for name, prediction in predictions_by_config.items():
        scores = prediction[:, :, 0] + prediction[:, :, 1]
        selections[name] = [
            choose(p, sorted(range(4), key=lambda j: (-scores[i, j], j)))["B"]
            for i, p in enumerate(held_pools)
        ]
    outcome["paired_model_contrasts"] = {}
    for a, b in (
        ("ridge_gradient", "ridge_base"),
        ("attention_gradient_ranking", "attention_gradient_regression"),
        ("attention_gradient_ranking", "mlp_gradient_ranking"),
    ):
        delta = np.asarray(selections[a]) - np.asarray(selections[b])
        matched = [
            i for i, p in enumerate(held_pools) if p["query"]["pool_type"] == "matched"
        ]
        outcome["paired_model_contrasts"][a + "__minus__" + b] = {
            "all": grouped_ci(delta, held_pools, repeats=1000),
            "matched": grouped_ci(
                delta[matched], [held_pools[i] for i in matched], repeats=1000
            ),
        }
    save_json(ART / "learning_status.json", {"status": "COMPLETE", "fits": 45})
    return put(directory / "results.json", outcome)


if __name__ == "__main__":
    import signal

    from galaxy35.common import initialize
    from neurodev_galaxy2.durability import worker_lock

    initialize()
    verify_freeze()
    verify_freeze(ORIGINAL_ART / "learning/freeze.json")
    ART.mkdir(parents=True, exist_ok=True)
    put(ART / "completed.json", load_json(ORIGINAL_ART / "completed.json"))
    put(ART / "data_freeze.json", load_json(ORIGINAL_ART / "data_freeze.json"))

    def pause(_signal, _frame):
        raise KeyboardInterrupt("corrective fit paused; resume same command")

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGALRM):
        signal.signal(sig, pause)
    signal.setitimer(signal.ITIMER_REAL, 900)
    try:
        with worker_lock(ART / ".pipeline.lock"):
            print(json.dumps(run(load_json(ORIGINAL_ART / "catalog.json"))))
    except KeyboardInterrupt:
        print(json.dumps({"status": "PAUSED_RESUMABLE", "stage": "N1"}))
        raise SystemExit(2)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
