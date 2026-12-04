"""Bounded grouped OOF fitting. Gates precede every expansion, never test-set search."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from galaxy2_r14.cli import run_pool
from galaxy35.analysis import choose
from galaxy35.common import capture_rng, resource_guard, restore_rng
from galaxy35.models import graph_batch
from galaxy35r1.analysis import size_order
from galaxy35r1n.numerics import normalizer
from neurodev_galaxy2.durability import (
    load_checkpoint,
    load_json,
    save_checkpoint,
    save_json,
    worker_lock,
)
from neurodev_galaxy2.provenance import file_sha256
from sklearn.linear_model import Ridge

from .analysis import collect, interval, weighted_mean
from .common import ART, ROOT, initialize_worker, put, verify_freeze
from .contracts import validate_effects, validate_features
from .models import CONFIGS, INITIAL, DualPredictor, objective, row_features

SEEDS = (3511, 3512, 3513)
FIELDS = ("resources", "tabular", "functional", "receiver", "gradients")
HYPER = {
    "epochs": 120,
    "batch_pools": 64,
    "lr": 0.001,
    "weight_decay": 0.0001,
    "gradient_clip": 3.0,
    "ridge_alpha": 1.0,
    "ranking_weight": 0.25,
    "ranking_minimum_pp": 0.5,
    "seeds": list(SEEDS),
    "pretrain_epochs": 30,
}


def evaluator_benchmark():
    """Synthetic targets, fixed graph shapes; never choose hardware using utility."""
    path = ART / "learning/hardware_benchmark.json"
    if path.exists():
        return load_json(path)
    dataset = load_checkpoint(ART / "learning/dataset.json", device=torch.device("cpu"))
    raw = subset(dataset["inputs"], torch.arange(min(256, dataset["rows"])))
    dims = {k: raw[k].shape[-1] for k in FIELDS}
    dims["nodes"] = raw["graph"]["nodes"].shape[-1]
    records = []
    for device in ("cpu", "cuda"):
        try:
            resource_guard(ART, device=device)
        except (RuntimeError, AssertionError) as error:
            records.append({"device": device, "unavailable": str(error)})
            continue
        data = {
            k: {kk: vv.to(device) for kk, vv in v.items()}
            if isinstance(v, dict)
            else v.to(device)
            for k, v in raw.items()
        }
        for name in ("functional_mask", "receiver_mask"):
            data[name] = data[name].bool()
        # Bounded deterministic fake numerical observations; graph topology stays typed.
        for name in FIELDS:
            data[name] = torch.sin(
                torch.arange(data[name].numel(), device=device).float()
            ).reshape_as(data[name])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(352016)
            model = DualPredictor(CONFIGS[4], dims).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        times = []
        for iteration in range(22):
            if device == "cuda":
                torch.cuda.synchronize()
            begin = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            model(data).square().mean().backward()
            optimizer.step()
            if device == "cuda":
                torch.cuda.synchronize()
            if iteration >= 2:
                times.append(time.perf_counter() - begin)
        records.append(
            {"device": device, "mean_step_seconds": float(np.mean(times)), "steps": 20}
        )
        del model, optimizer, data
        if device == "cuda":
            torch.cuda.empty_cache()
    winner = min(
        [r for r in records if "mean_step_seconds" in r],
        key=lambda r: r["mean_step_seconds"],
    )
    return put(
        path,
        {
            "records": records,
            "selected_device": winner["device"],
            "quality_used": False,
            "synthetic_targets": True,
            "scientific_fits": 0,
        },
    )


def stage_gate():
    verify_freeze()
    if not load_json(ART / "pilot_analysis.json")["opportunity"]["passed"]:
        raise RuntimeError("closed pilot gate")
    for name in ("development_completed", "features_completed"):
        if not (ART / (name + ".json")).exists():
            raise RuntimeError("complete development and features before OOF")
    f = load_json(ART / "feature_freeze.json")
    for path, digest in f["files"].items():
        if file_sha256(Path(path)) != digest:
            raise ValueError("feature source changed after extraction")


def build_dataset(catalog):
    path = ART / "learning/dataset.json"
    if path.exists():
        saved = load_checkpoint(path, device=torch.device("cpu"))
        for source, digest in saved["source_hashes"].items():
            if file_sha256(Path(source)) != digest:
                raise ValueError("extracted feature cache changed")
        return path
    from .catalog import key

    pools, missing, failures = collect(catalog, pilot=False)
    rows, graphs, targets, folds, source_hashes = [], [], [], [], {}
    for pool in pools:
        source = ART / "features" / (key(pool["query"]) + ".json")
        f = load_json(source)["features"]
        validate_features(f)
        source_hashes[str(source)] = file_sha256(source)
        for i, candidate in enumerate(pool["candidates"]):
            pair = (pool["p_program"]["graph"], candidate["program"]["graph"])
            row = row_features(pair, f["candidates"][i])
            row["auxiliary_train"] = f["candidates"][i]["auxiliary_train"]
            row["auxiliary_check"] = f["candidates"][i]["auxiliary_check"]
            rows.append(row)
            graphs.append(pair)
            targets.append(
                [
                    100
                    * (
                        candidate["outer_" + role]
                        - pool["P"]["outer"][role]["accuracy"]
                    )
                    if candidate["valid"]
                    else float("nan")
                    for role in ("B", "A")
                ]
            )
            folds.append(pool["query"]["fold"])
    inputs = {
        name: torch.tensor(np.asarray([r[name] for r in rows]), dtype=torch.float32)
        for name in (
            *FIELDS,
            "functional_mask",
            "receiver_mask",
            "auxiliary_train",
            "auxiliary_check",
        )
    }
    inputs["graph"] = graph_batch(graphs)
    payload = {
        "inputs": inputs,
        "targets": torch.tensor(targets),
        "folds": torch.tensor(folds),
        "pool_ids": torch.arange(len(rows)) // 4,
        "source_hashes": source_hashes,
        "pools": len(pools),
        "rows": len(rows),
        "queries": [p["query"] for p in pools],
    }
    save_checkpoint(path, payload)
    put(
        ART / "learning/pools.json",
        {"pools": pools, "missing": missing, "failures": failures},
    )
    put(
        ART / "learning/partitions.json",
        {
            "folds": {
                str(f): [b["id"] for b in catalog["blocks"] if b["fold"] == f]
                for f in range(3)
            },
            "blocks": 54,
            "folds_by_independent_lineage": True,
            "outer_labels_used_as_development_targets": True,
            "historical_reserved_opened": False,
        },
    )
    return path


def normalized_inputs(raw, train, device):
    result, scales = {}, {}
    for name in FIELDS:
        values = raw[name].numpy()
        fit = values[train]
        if name in ("functional", "receiver"):
            fit = fit[raw[name + "_mask"][train].bool().numpy()]
        center, scale = normalizer(fit)
        scales[name] = {"center": center.tolist(), "scale": scale.tolist()}
        normalized = (values.astype(np.float64) - center) / scale
        if not np.isfinite(normalized).all():
            raise FloatingPointError("nonfinite normalized input")
        result[name] = torch.tensor(normalized, dtype=torch.float32, device=device)
    for name in ("functional_mask", "receiver_mask"):
        result[name] = raw[name].to(device).bool()
        result[name.removesuffix("_mask")] *= result[name].unsqueeze(-1)
    result["graph"] = {k: v.to(device) for k, v in raw["graph"].items()}
    for name in ("auxiliary_train", "auxiliary_check"):
        result[name] = raw[name].to(device)
    return result, scales


def subset(data, ix):
    return {
        k: {kk: vv[ix] for kk, vv in value.items()}
        if isinstance(value, dict)
        else value[ix]
        for k, value in data.items()
    }


def context_permutation(dataset, held_indices):
    """Swap PRE/POST coherently within program, stream and initialization; no labels."""
    queries = dataset.get("queries")
    if queries is None:  # Tiny technical fixtures need no intervention.
        return [int(i) for i in held_indices]
    lookup = {
        tuple((k, v) for k, v in sorted(q.items()) if k != "insertion"): {}
        for q in queries
    }
    for i, q in enumerate(queries):
        lookup[tuple((k, v) for k, v in sorted(q.items()) if k != "insertion")][
            q["insertion"]
        ] = i
    result = []
    for row in held_indices:
        pool, candidate = divmod(int(row), 4)
        q = queries[pool]
        sibling = lookup[
            tuple((k, v) for k, v in sorted(q.items()) if k != "insertion")
        ]
        other = sibling.get(
            "POST_BODY" if q["insertion"] == "PRE_BODY" else "PRE_BODY", pool
        )
        result.append(4 * other + candidate)
    return result


def reserve_fit(name, stage, *, limit=126):
    directory = ART / "learning"
    with worker_lock(directory / ".ledger.lock"):
        path = directory / "fit_ledger.json"
        ledger = load_json(path) if path.exists() else {"prior_fits": 207, "fits": {}}
        if name not in ledger["fits"]:
            if len(ledger["fits"]) >= limit:
                raise RuntimeError("fit budget exhausted")
            ledger["fits"][name] = {"stage": stage, "status": "STARTED"}
            save_json(path, ledger)


def finish_fit(name, status):
    with worker_lock(ART / "learning/.ledger.lock"):
        path = ART / "learning/fit_ledger.json"
        ledger = load_json(path)
        ledger["fits"][name]["status"] = status
        save_json(path, ledger)


def fit_member(payload):
    config, fold, seed, device, deadline = payload
    initialize_worker(device)
    name = f"{config['name']}_fold{fold}_seed{seed}"
    directory = ART / "learning" / name
    with worker_lock(directory / ".lock"):
        if (directory / "result.json").exists():
            return load_json(directory / "result.json")
        reserve_fit(name, "supervised")
        started = time.perf_counter()
        dataset = load_checkpoint(
            ART / "learning/dataset.json", device=torch.device("cpu")
        )
        train = (dataset["folds"] != fold).numpy()
        valid = (dataset["folds"] == fold).numpy()
        y = dataset["targets"].numpy()
        identity = {
            "freeze": file_sha256(ART / "learning/freeze.json"),
            "name": name,
            "backend": device,
            "fold": fold,
            "seed": seed,
            "dataset": file_sha256(ART / "learning/dataset.json"),
        }
        try:
            data, scales = normalized_inputs(dataset["inputs"], train, device)
            if device == "cuda":
                resource_guard(ART, device="cuda")
            held = torch.tensor(np.flatnonzero(valid), device=device)
            permuted = context_permutation(dataset, np.flatnonzero(valid))
            if config["kind"] == "ridge":
                x = (
                    data["resources" if config.get("resources_only") else "tabular"]
                    .cpu()
                    .numpy()
                )
                models, predictions, shuffled = [], [], []
                for head in range(2):
                    good = train & np.isfinite(y[:, head])
                    model = Ridge(alpha=HYPER["ridge_alpha"]).fit(
                        x[good].astype(np.float64), y[good, head]
                    )
                    predictions.append(model.predict(x[valid].astype(np.float64)))
                    shuffled.append(model.predict(x[permuted].astype(np.float64)))
                    models.append(
                        {
                            "coef": model.coef_.tolist(),
                            "intercept": float(model.intercept_),
                        }
                    )
                pred = np.column_stack(predictions)
                shuffled_pred = np.column_stack(shuffled)
                put(
                    directory / "ridge.json",
                    {"models": models, "normalizers": scales, "identity": identity},
                )
                count = sum(len(m["coef"]) + 1 for m in models)
            else:
                dims = {k: data[k].shape[-1] for k in FIELDS}
                dims["nodes"] = data["graph"]["nodes"].shape[-1]
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed)
                    model = DualPredictor(config, dims).to(device)
                count = model.parameter_count
                optimizer = torch.optim.AdamW(
                    model.parameters(),
                    lr=HYPER["lr"],
                    weight_decay=HYPER["weight_decay"],
                    foreach=False,
                )
                checkpoint = directory / "checkpoint.json"
                epoch_start, phase, curve = (
                    0,
                    "pretrain" if config.get("pretrain_epochs") else "supervised",
                    [],
                )
                if checkpoint.exists():
                    saved = load_checkpoint(checkpoint, device=torch.device(device))
                    if saved["identity"] != identity:
                        raise ValueError("fit identity changed")
                    model.load_state_dict(saved["model"])
                    optimizer.load_state_dict(saved["optimizer"])
                    restore_rng(saved["rng"])
                    epoch_start, phase, curve = (
                        saved["epoch"],
                        saved["phase"],
                        saved["curve"],
                    )
                target = dataset["targets"].to(device)
                pool_ids = dataset["pool_ids"].to(device)
                train_pools = torch.unique(dataset["pool_ids"][torch.tensor(train)])
                phases = (
                    ["pretrain", "supervised"]
                    if config.get("pretrain_epochs") and phase == "pretrain"
                    else ["supervised"]
                )
                for current_phase in phases:
                    if current_phase == "pretrain":
                        reserve_fit(name + "_pretrain", "pretrain")
                    elif phase == "pretrain":
                        optimizer = torch.optim.AdamW(
                            model.parameters(),
                            lr=HYPER["lr"],
                            weight_decay=HYPER["weight_decay"],
                            foreach=False,
                        )
                    epochs = (
                        HYPER["pretrain_epochs"]
                        if current_phase == "pretrain"
                        else HYPER["epochs"]
                    )
                    for epoch in range(epoch_start, epochs):
                        if time.perf_counter() >= deadline:
                            return {"status": "PAUSED_RESUMABLE", "name": name}
                        order = torch.randperm(
                            len(train_pools),
                            generator=torch.Generator().manual_seed(
                                seed
                                + epoch
                                + (10000 if current_phase == "pretrain" else 0)
                            ),
                        )
                        losses = []
                        model.train()
                        for begin in range(0, len(order), HYPER["batch_pools"]):
                            ids = train_pools[
                                order[begin : begin + HYPER["batch_pools"]]
                            ].to(device)
                            ix = (
                                ids[:, None] * 4 + torch.arange(4, device=device)
                            ).flatten()
                            b = subset(data, ix)
                            optimizer.zero_grad(set_to_none=True)
                            loss = (
                                torch.nn.functional.smooth_l1_loss(
                                    model.pretrain_prediction(b), b["auxiliary_train"]
                                )
                                if current_phase == "pretrain"
                                else objective(model(b), target[ix], pool_ids[ix])
                            )
                            if not torch.isfinite(loss):
                                raise FloatingPointError("nonfinite objective")
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(
                                model.parameters(),
                                HYPER["gradient_clip"],
                                error_if_nonfinite=True,
                                foreach=False,
                            )
                            optimizer.step()
                            losses.append(float(loss.detach()))
                        curve.append(
                            {
                                "phase": current_phase,
                                "epoch": epoch + 1,
                                "training_loss": float(np.mean(losses)),
                            }
                        )
                        save_checkpoint(
                            checkpoint,
                            {
                                "identity": identity,
                                "model": model.state_dict(),
                                "optimizer": optimizer.state_dict(),
                                "normalizers": scales,
                                "rng": capture_rng(),
                                "epoch": epoch + 1,
                                "phase": current_phase,
                                "curve": curve,
                            },
                        )
                    if current_phase == "pretrain":
                        finish_fit(name + "_pretrain", "COMPLETE")
                    epoch_start = 0
                model.eval()
                with torch.no_grad():
                    pred = (
                        torch.cat(
                            [
                                model(subset(data, held[i : i + 256]))
                                for i in range(0, len(held), 256)
                            ]
                        )
                        .cpu()
                        .numpy()
                    )
                    swapped = torch.tensor(permuted, device=device)
                    shuffled_pred = (
                        torch.cat(
                            [
                                model(subset(data, swapped[i : i + 256]))
                                for i in range(0, len(swapped), 256)
                            ]
                        )
                        .cpu()
                        .numpy()
                    )
                    auxiliary_check = None
                    if config.get("pretrain_epochs"):
                        # Independent support half; not used for tuning, stopping, or OOF utility.
                        ix = torch.tensor(np.flatnonzero(train)[:256], device=device)
                        auxiliary_check = float(
                            torch.nn.functional.smooth_l1_loss(
                                model.pretrain_prediction(subset(data, ix)),
                                data["auxiliary_check"][ix],
                            )
                        )
                put(
                    directory / "training_curve.json",
                    {"curve": curve, "auxiliary_check": auxiliary_check},
                )
            validate_effects(pred)
            validate_effects(shuffled_pred)
            result = {
                "status": "COMPLETE",
                "name": name,
                "config": config["name"],
                "fold": fold,
                "seed": seed,
                "indices": np.flatnonzero(valid).tolist(),
                "predictions_pp": pred.tolist(),
                "context_permuted_predictions_pp": shuffled_pred.tolist(),
                "context_permutation_sources": permuted,
                "parameters": count,
                "seconds": time.perf_counter() - started,
                "backend": device,
            }
        except (FloatingPointError, ValueError) as error:
            result = {
                "status": "FAILED_NUMERICAL_OR_CONTRACT",
                "name": name,
                "failure": repr(error),
                "config": config["name"],
                "fold": fold,
                "seed": seed,
                "seconds": time.perf_counter() - started,
            }
        finish_fit(name, result["status"])
        return put(directory / "result.json", result)


def evaluate(configs):
    pools = load_json(ART / "learning/pools.json")["pools"]
    size = [choose(p, size_order(p)) for p in pools]
    results, selections = {}, {"SIZE": size}
    for config in configs:
        predictions = np.full((3, 4 * len(pools), 2), np.nan)
        shuffled = np.full_like(predictions, np.nan)
        failures = []
        for fold in range(3):
            for si, seed in enumerate(SEEDS):
                source = (
                    ART
                    / "learning"
                    / f"{config['name']}_fold{fold}_seed{seed}"
                    / "result.json"
                )
                if not source.exists():
                    failures.append(str(source))
                    continue
                row = load_json(source)
                if row["status"] != "COMPLETE":
                    failures.append(row["name"])
                else:
                    predictions[si, row["indices"]] = row["predictions_pp"]
                    shuffled[si, row["indices"]] = row[
                        "context_permuted_predictions_pp"
                    ]
        if failures:
            results[config["name"]] = {"eligible": False, "failures": failures}
            continue
        averaged = validate_effects(predictions.mean(0)).reshape(len(pools), 4, 2)
        altered = validate_effects(shuffled.mean(0)).reshape(len(pools), 4, 2)
        ranking_records = [
            {
                "query": p["query"],
                "predictions_pp": scores.tolist(),
                "order": sorted(range(4), key=lambda i: (-scores[i, 0], i)),
                "inner_or_outer_used_for_ranking": False,
            }
            for p, scores in zip(pools, averaged, strict=True)
        ]
        put(
            ART / "learning" / (config["name"] + "_OOF_rankings.json"),
            {
                "records": ranking_records,
                "evaluation": "offline replay on exhaustive audit",
                "heldout_fold_labels_used_for_fitting": False,
            },
        )
        choices, direct = [], []
        for p, scores, ranking in zip(pools, averaged, ranking_records, strict=True):
            order = ranking["order"]
            choices.append(choose(p, order))
            i = order[0]
            direct.append(
                (
                    p["candidates"][i]["outer_B"]
                    if p["candidates"][i]["valid"]
                    else p["P"]["outer"]["B"]["accuracy"]
                )
                if scores[i, 0] > 0
                else p["P"]["outer"]["B"]["accuracy"]
            )
        differences = [c["B"] - s["B"] for c, s in zip(choices, size, strict=True)]
        selections[config["name"]] = choices
        results[config["name"]] = {
            "eligible": True,
            "vs_size": interval(differences, pools),
            "first_recommendation_B": weighted_mean(direct, pools),
            "fold_vs_size": {
                str(f): weighted_mean(
                    [v for v, p in zip(differences, pools) if p["query"]["fold"] == f],
                    [p for p in pools if p["query"]["fold"] == f],
                )
                for f in range(3)
            },
        }
        swapped_choices = [
            choose(p, sorted(range(4), key=lambda i: (-scores[i, 0], i)))
            for p, scores in zip(pools, altered, strict=True)
        ]
        first_size = [
            p["candidates"][size_order(p)[0]]["outer_B"]
            if p["candidates"][size_order(p)[0]]["valid"]
            else p["P"]["outer"]["B"]["accuracy"]
            for p in pools
        ]
        actual = np.asarray(
            [
                [
                    [
                        100 * (c["outer_" + role] - p["P"]["outer"][role]["accuracy"])
                        if c["valid"]
                        else np.nan
                        for role in ("B", "A")
                    ]
                    for c in p["candidates"]
                ]
                for p in pools
            ]
        )
        results[config["name"]].update(
            prediction_mae_pp=np.nanmean(abs(averaged - actual), axis=(0, 1)).tolist(),
            first_recommendation_vs_first_size=interval(
                [a - b for a, b in zip(direct, first_size)], pools
            ),
            contextual_permutation_diagnostic=interval(
                [a["B"] - b["B"] for a, b in zip(choices, swapped_choices)], pools
            ),
            permutation_can_change_distribution=True,
        )
    simple = [n for n in ("SIZE", "C0", "C1", "C10") if n in selections]
    best_simple = max(
        simple, key=lambda n: weighted_mean([v["B"] for v in selections[n]], pools)
    )
    promotions = []
    controls_complete = all(n in selections for n in ("SIZE", "C0", "C1", "C10"))
    for name, rows in selections.items():
        if name == "SIZE":
            continue
        candidates = [n for n in simple if n != name]
        comparator = max(
            candidates,
            key=lambda n: weighted_mean([v["B"] for v in selections[n]], pools),
        )
        delta = [
            a["B"] - b["B"] for a, b in zip(rows, selections[comparator], strict=True)
        ]
        means = [
            weighted_mean(
                [v for v, p in zip(delta, pools) if p["query"]["fold"] == f],
                [p for p in pools if p["query"]["fold"] == f],
            )
            for f in range(3)
        ]
        passed = (
            controls_complete
            and weighted_mean(delta, pools) >= 0.005
            and sum(v > 0 for v in means) >= 2
        )
        results[name].update(
            comparator=comparator,
            vs_best_other_simple=interval(delta, pools),
            development_gate=bool(passed),
        )
        if passed:
            promotions.append(name)
    return {
        "results": results,
        "best_simple": best_simple,
        "simple_controls_complete": controls_complete,
        "promotable": promotions,
        "complex_stage_allowed": any(n in promotions for n in ("C2", "C3", "C4")),
        "reserved_cohort_opened": False,
        "confirmatory": False,
    }


def run(catalog, *, args, deadline, stopped):
    stage_gate()
    root = ART / "learning"
    root.mkdir(exist_ok=True)
    paths = [
        ROOT / "src/galaxy35r2" / (n + ".py")
        for n in ("features", "contracts", "models", "learning")
    ]
    paths += [ROOT / "LEARNING_PROTOCOL.md"]
    paths += [
        ROOT.parents[1] / "src/galaxy35/models.py",
        ROOT.parent / "r1/numerical_correction/src/galaxy35r1n/numerics.py",
    ]
    put(
        root / "freeze.json",
        {
            "files": {str(p): file_sha256(p) for p in paths},
            "hyperparameters": HYPER,
            "configs": list(CONFIGS),
            "seeds": list(SEEDS),
            "prior_fits": 207,
            "new_fit_limit": 126,
            "environment": sys.prefix,
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
        },
    )
    build_dataset(catalog)
    put(
        root / "dataset_freeze.json",
        {
            n: file_sha256(root / n)
            for n in ("dataset.json", "pools.json", "partitions.json")
        },
    )
    hardware = evaluator_benchmark()
    device, workers = hardware["selected_device"], min(args.workers, 2)
    backend = put(
        root / "backend.json",
        {
            "device": device,
            "workers": workers,
            "batch_pools": HYPER["batch_pools"],
            "quality_used": False,
        },
    )
    for expanded in (False, True):
        if expanded:
            initial = load_json(root / "initial_analysis.json")
            if not initial["complex_stage_allowed"]:
                return put(
                    root / "status.json",
                    {
                        "status": "STOPPED_DEVELOPMENT_GATE"
                        if not initial["promotable"]
                        else "SIMPLE_CANDIDATE_REQUIRES_CONFIRMATORY_PROTOCOL",
                        "promotable": initial["promotable"],
                        "reserved_cohort_opened": False,
                    },
                )
        configs = [c for c in CONFIGS if (c["name"] not in INITIAL) == expanded]
        queue = [
            (c, f, s, "cpu" if c["kind"] == "ridge" else backend["device"], deadline)
            for c in configs
            for f in range(3)
            for s in SEEDS
        ]
        # Use separate CPU/GPU pools: a CPU worker must never later acquire CUDA.
        for group in ("cpu", "cuda"):
            jobs = [job for job in queue if job[3] == group]
            if not jobs:
                continue
            completed = run_pool(
                fit_member,
                jobs,
                workers=workers,
                output=root,
                stage="expanded_OOF" if expanded else "initial_OOF",
                config={"minimum_available_ram_gib": 12, "minimum_free_disk_gib": 30},
                deadline=deadline,
                stopped=stopped,
            )
            if completed is None or any(
                r["status"] == "PAUSED_RESUMABLE" for r in completed
            ):
                return {"status": "PAUSED_RESUMABLE"}
        report = evaluate(
            CONFIGS if expanded else [c for c in CONFIGS if c["name"] in INITIAL]
        )
        put(
            root / ("expanded_analysis.json" if expanded else "initial_analysis.json"),
            report,
        )
    return put(
        root / "status.json",
        {
            "status": "DEVELOPMENT_COMPLETE_CONFIRMATION_NOT_OPENED",
            "promotable": report["promotable"],
            "reserved_cohort_opened": False,
        },
    )
