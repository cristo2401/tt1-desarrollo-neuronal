"""Versioned implementation-compliance addendum; frozen pilot models stay intact."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_galaxy2.durability import (
    derived_seed,
    load_checkpoint,
    load_json,
    save_checkpoint,
)
from neurodev_galaxy2.provenance import file_sha256

from .analysis import collect
from .common import ROOT, capture_rng, put, restore_rng, verify_freeze
from .learning import evaluate, fold_indices
from .models import PairPredictor, graph_batch, normalizer, objective, table
from .reporting import verify_manifest


class UnsharedDepth(PairPredictor):
    def __init__(self, tab_width, node_width):
        super().__init__({"kind": "depth", "recycles": 3}, tab_width, node_width)
        # Equal initial values, independently trainable weights; not aliases or shared modules.
        self.layers = torch.nn.ModuleList(copy.deepcopy(self.refine) for _ in range(3))
        del self.refine
        if sum(p.numel() for p in self.parameters()) > 100_000:
            raise ValueError("parameter ceiling exceeded")

    def forward(self, x, graph=None):
        pair, context = self.graph(graph), self.tabular(x)
        tokens = torch.cat((pair, context.unsqueeze(1)), 1) + self.roles
        for layer in self.layers:
            tokens = layer(tokens)
        return self.head(tokens.flatten(1))


def member(x, y, g, vx, vg, *, seed, directory, device, epochs=120, pause_after=None):
    directory.mkdir(parents=True, exist_ok=True)
    identity = {
        "seed": seed,
        "device": device,
        "epochs": epochs,
        "kind": "unshared_depth",
        "train": canonical_sha256({"x": x.tolist(), "y": y.tolist(), "g": g}),
        "validation_features": canonical_sha256({"x": vx.tolist(), "g": vg}),
    }
    result_path, checkpoint = (
        directory / "prediction.json",
        directory / "checkpoint.json",
    )
    if result_path.exists():
        result = load_json(result_path)
        if result["identity"] != identity:
            raise ValueError("depth fit identity changed")
        return result
    center, scale = normalizer(x)
    tx, target = (
        torch.tensor((x - center) / scale, device=device),
        torch.tensor(y, device=device),
    )
    validation = torch.tensor((vx - center) / scale, device=device)
    graph, validation_graph = graph_batch(g, device), graph_batch(vg, device)
    torch.manual_seed(seed)
    model = UnsharedDepth(x.shape[1], len(g[0][0]["nodes"][0])).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.002, weight_decay=0.01, foreach=False
    )
    start, elapsed = 0, 0
    if checkpoint.exists():
        saved = load_checkpoint(checkpoint, device=torch.device(device))
        if saved["identity"] != identity:
            raise ValueError("depth checkpoint changed")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng"])
        start, elapsed = saved["epoch"], saved["seconds"]
    began = time.perf_counter()
    for epoch in range(start + 1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model(tx, graph), target)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite depth loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 3, error_if_nonfinite=True, foreach=False
        )
        optimizer.step()
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError("nonfinite depth weights")
        save_checkpoint(
            checkpoint,
            {
                "identity": identity,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rng": capture_rng(),
                "epoch": epoch,
                "seconds": elapsed + time.perf_counter() - began,
                "center": torch.tensor(center),
                "scale": torch.tensor(scale),
                "dimensions": {
                    "tab_width": x.shape[1],
                    "node_width": len(g[0][0]["nodes"][0]),
                },
            },
        )
        if pause_after is not None and epoch >= pause_after:
            return {"status": "PAUSED"}
    model.eval()
    with torch.inference_mode():
        prediction = model(validation, validation_graph).cpu().numpy()
    return put(
        result_path,
        {
            "identity": identity,
            "prediction_pp": prediction.tolist(),
            "parameters": sum(p.numel() for p in model.parameters()),
            "seconds": elapsed + time.perf_counter() - began,
        },
    )


def run(output, catalog, *, device="cuda"):
    if catalog["cohort"] != "pilot":
        raise ValueError("pilot addendum only")
    verify_freeze(output)
    verify_manifest(output / "learning/freeze.json")
    files = [ROOT / "src/galaxy35/depth_control.py", ROOT / "DEPTH_CONTROL_ADDENDUM.md"]
    directory = output / "depth_addendum"
    put(
        directory / "freeze.json",
        {
            "files": {str(p): file_sha256(p) for p in files},
            "original_learning_freeze": file_sha256(output / "learning/freeze.json"),
            "epochs": 120,
            "fits": 9,
            "device": device,
            "post_diagnostic_development": True,
        },
    )
    pools = collect(output, catalog, 256)
    x, y, graphs, _, _ = table(pools)
    forecasts, costs, evaluated = np.full((len(pools), 4, 3), np.nan), [], []
    for fold in range(3):
        train, test = fold_indices(pools, fold)
        train_rows, test_rows = (
            [4 * i + j for i in train for j in range(4)],
            [4 * i + j for i in test for j in range(4)],
        )
        predictions = []
        for m in range(3):
            record = member(
                x[train_rows],
                y[train_rows],
                [graphs[i] for i in train_rows],
                x[test_rows],
                [graphs[i] for i in test_rows],
                seed=derived_seed("GALAXY35_PILOT_LEARNING", fold, m),
                directory=directory / f"fold_{fold}_member_{m}",
                device=device,
            )
            predictions.append(record["prediction_pp"])
            costs.append({k: record[k] for k in ("parameters", "seconds")})
        forecasts[test] = np.mean(predictions, axis=0).reshape(len(test), 4, 3)
        evaluated += test
    evaluated = sorted(evaluated)
    put(
        directory / "oof_predictions.json",
        {
            "queries": [pools[i]["query"] for i in evaluated],
            "prediction_pp": forecasts[evaluated].tolist(),
        },
    )
    return put(
        directory / "results.json",
        {
            "metrics": evaluate([pools[i] for i in evaluated], forecasts[evaluated]),
            "fits": costs,
            "confirmatory": False,
            "configuration_count_including_initial": 13,
            "fit_count_including_initial": 117,
            "automatic_deployment_allowed": False,
        },
    )
