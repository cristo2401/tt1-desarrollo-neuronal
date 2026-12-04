"""Residual counterfactual prediction; train and calibration contexts stay separate."""

import time
import numpy as np
import torch
from torch import nn
from neurodev_galaxy2.durability import load_json, load_checkpoint, save_checkpoint
from .common import ART, seed, design, put, digest, file_sha256
from .control import utility, choose
from .training import session_guard


def rows_for(split):
    if split not in ("TRAIN", "CAL"):
        raise ValueError("evaluation labels forbidden")
    rows = []
    for q in design(split):
        p = ART / "collection" / q["id"] / "result.json"
        if p.exists():
            rows.extend(r for s in load_json(p)["stages"] for r in s["rows"])
    if not rows or any(r["query"]["split"] != split for r in rows):
        raise ValueError("missing or contaminated rows")
    return rows


def network(dim, replica):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed("meta_network", replica))
        return nn.Sequential(
            nn.Linear(dim, 128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 3),
        )


def fit_models():
    path = ART / "models" / "complete.json"
    if path.exists():
        return verify_models()
    began = time.perf_counter()
    rows = rows_for("TRAIN")
    # Only public features/targets enter the model checksum, not fit timing metadata.
    data = [
        dict(
            x=r["x"],
            y=(np.array(r["long"]) - r["short"]).tolist(),
            context=r["query"]["id"],
        )
        for r in rows
    ]
    x = torch.tensor([r["x"] for r in data], dtype=torch.float64)
    y = torch.tensor([r["y"] for r in data], dtype=torch.float64)
    mean, std = x.mean(0), x.std(0).clamp_min(0.001)
    x = (x - mean) / std
    z = torch.cat([torch.ones(len(x), 1, dtype=x.dtype), x], 1)
    files = []
    for penalty in (1, 10, 100):
        p = ART / "models" / f"ridge_{penalty}.json"
        if not p.exists():
            reg = torch.eye(z.shape[1], dtype=z.dtype) * penalty
            reg[0, 0] = 0
            weights = torch.linalg.solve(z.T @ z + reg, z.T @ y)
            save_checkpoint(
                p,
                dict(
                    weights=weights,
                    mean=mean,
                    std=std,
                    data_sha=digest(data),
                    parameters=weights.numel(),
                ),
            )
        files.append(p)
    x, y = x.float(), y.float()
    for replica in range(3):
        p = ART / "models" / f"neural_{replica}.json"
        m = network(x.shape[1], replica)
        opt = torch.optim.AdamW(
            m.parameters(), lr=0.002, weight_decay=0.001, foreach=False
        )
        start = 0
        if p.exists():
            ck = load_checkpoint(p, device=torch.device("cpu"))
            if ck["data_sha"] != digest(data):
                raise ValueError("meta training rows changed")
            m.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            start = ck["step"]
        for step in range(start + 1, 601):
            opt.zero_grad(set_to_none=True)
            loss = (m(x) - y).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("meta loss")
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
            if step % 25 == 0:
                save_checkpoint(
                    p,
                    dict(
                        model=m.state_dict(),
                        optimizer=opt.state_dict(),
                        step=step,
                        data_sha=digest(data),
                        mean=mean,
                        std=std,
                        loss=float(loss.detach()),
                        parameters=sum(v.numel() for v in m.parameters()),
                    ),
                )
                session_guard()
        files.append(p)
    sealed = {}
    for p in files:
        for f in (p, p.parent / load_json(p)["blob"]):
            sealed[str(f)] = file_sha256(f)
    return put(
        path,
        dict(
            files=sealed,
            train_rows=len(rows),
            train_contexts=len({r["query"]["id"] for r in rows}),
            data_sha=digest(data),
            seconds=time.perf_counter() - began,
            outer_used=False,
            cal_used=False,
        ),
    )


def prediction(rows, kind):
    x = torch.tensor([r["x"] for r in rows], dtype=torch.float64)
    short = np.asarray([r["short"] for r in rows])
    if kind.startswith("RIDGE"):
        ck = load_checkpoint(
            ART / "models" / f"ridge_{kind.split('_')[1]}.json",
            device=torch.device("cpu"),
        )
        z = (x - ck["mean"]) / ck["std"]
        z = torch.cat([torch.ones(len(z), 1, dtype=z.dtype), z], 1)
        return (short + (z @ ck["weights"]).numpy())[None, :, :]
    if kind != "MLP":
        raise ValueError("predictor kind")
    values = []
    for i in range(3):
        ck = load_checkpoint(
            ART / "models" / f"neural_{i}.json", device=torch.device("cpu")
        )
        m = network(x.shape[1], i)
        m.load_state_dict(ck["model"])
        m.eval()
        with torch.no_grad():
            values.append(short + m(((x - ck["mean"]) / ck["std"]).float()).numpy())
    return np.asarray(values)


def verify_models():
    from pathlib import Path

    seal = load_json(ART / "models" / "complete.json")
    for p, h in seal["files"].items():
        if file_sha256(Path(p)) != h:
            raise ValueError("model seal changed")
    return seal


def scores_for(rows, pred, config):
    short = np.asarray([r["short"] for r in rows])
    blended = np.clip(short[None] + config["alpha"] * (pred - short[None]), 0, 1)
    count = np.asarray([r["count"] for r in rows])
    added = np.asarray([r["added_parameters"] for r in rows])
    vals = utility(blended, count, added)
    return vals.mean(0) - config["uncertainty"] * vals.std(0)


def calibrate():
    path = ART / "models" / "calibration.json"
    if path.exists():
        return load_json(path)
    rows = rows_for("CAL")
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault((r["query"]["id"], r["task"]), []).append(i)
    configs = []
    for kind in ("RIDGE_100", "RIDGE_10", "RIDGE_1", "MLP"):
        pred = prediction(rows, kind)
        for alpha in (0, 0.5, 1):
            for u in (0, 0.5, 1) if kind == "MLP" else (0,):
                config = dict(kind=kind, alpha=alpha, uncertainty=u)
                scores = scores_for(rows, pred, config)
                regrets = []
                for ids in groups.values():
                    rr = [rows[i] for i in ids]
                    chosen = choose(rr, scores[ids])
                    actual = [
                        float(utility(r["long"], r["count"], r["added_parameters"]))
                        for r in rr
                    ]
                    regrets.append(max(actual) - actual[chosen])
                configs.append(dict(**config, mean_regret=float(np.mean(regrets))))
    winner = min(configs, key=lambda c: c["mean_regret"])
    ridge = min(
        [c for c in configs if c["kind"].startswith("RIDGE")],
        key=lambda c: c["mean_regret"],
    )
    return put(
        path,
        dict(
            LEARNED=winner,
            RIDGE=ridge,
            configs=configs,
            cal_rows=len(rows),
            cal_contexts=len({r["query"]["id"] for r in rows}),
            outer_used=False,
        ),
    )


def predict_selection(rows, policy):
    config = load_json(ART / "models" / "calibration.json")[policy]
    pred = prediction(rows, config["kind"])
    scores = scores_for(rows, pred, config)
    return scores, dict(
        config=config,
        scores=scores.tolist(),
        predicted_mean=pred.mean(0).tolist(),
        predicted_sd=pred.std(0).tolist(),
        outer_used=False,
    )
