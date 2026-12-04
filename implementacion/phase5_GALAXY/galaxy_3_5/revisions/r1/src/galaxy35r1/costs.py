"""Inference-only artifact roundtrip and measured three-member ensemble cost."""

from __future__ import annotations

import time

import numpy as np
import torch
from galaxy35.common import capture_rng, initialize, resource_guard, restore_rng
from galaxy35.learning import predict_exported
from galaxy35.models import PairPredictor, graph_batch
from neurodev_galaxy2.durability import load_checkpoint, load_json
from neurodev_galaxy2.provenance import file_sha256

from .analysis import collect
from .common import ART, ROOT, put, verify_freeze
from .learning import CONFIGS, SEEDS, expanded_table, fold_indices


@torch.inference_mode()
def run(catalog):
    initialize()
    load_json(ART / "learning/results.json")
    verify_freeze(ART / "learning/freeze.json")
    output = ART / "predictor_costs.json"
    if output.exists():
        return load_json(output)
    rng = capture_rng()
    try:
        pools = collect(catalog)
        measurements = []
        for config in CONFIGS:
            x, _, graphs, _, _ = expanded_table(pools, config["gradient"])
            for fold in range(3):
                _, test = fold_indices(pools, fold)
                ix = np.asarray([4 * test[0] + j for j in range(4)])
                calls, expected = [], []
                for seed in SEEDS:
                    directory = (
                        ART / "learning" / config["name"] / f"fold{fold}_seed{seed}"
                    )
                    forecast = load_json(directory / "predictions.json")
                    expected.append(np.asarray(forecast["prediction_pp"])[:4])
                    if config["kind"] == "ridge":
                        saved = load_json(directory / "model.json")
                        center = np.asarray(saved["normalizer"]["center"], np.float32)
                        scale = np.asarray(saved["normalizer"]["scale"], np.float32)
                        values = (x[ix] - center) / scale
                        calls.append(
                            lambda s=saved, v=values: predict_exported(
                                s["estimator"], v
                            )
                        )
                    else:
                        resource_guard(ART, device="cuda")
                        saved = load_checkpoint(
                            directory / "checkpoint.json", device=torch.device("cuda")
                        )
                        model = (
                            PairPredictor(config, **saved["dimensions"]).cuda().eval()
                        )
                        model.load_state_dict(saved["model"])
                        center, scale = (
                            saved["center"].cpu().numpy(),
                            saved["scale"].cpu().numpy(),
                        )
                        values = torch.tensor((x[ix] - center) / scale, device="cuda")
                        graph = graph_batch([graphs[i] for i in ix], "cuda")
                        calls.append(
                            lambda m=model, v=values, g=graph: m(v, g).cpu().numpy()
                        )
                reconstructed = np.mean([fn() for fn in calls], axis=0)
                target = np.mean(expected, axis=0)
                if not np.allclose(reconstructed, target, rtol=1e-4, atol=1e-4):
                    raise AssertionError("OOF artifact replay differs")
                for _ in range(5):
                    [fn() for fn in calls]
                timings = []
                for _ in range(20):
                    start = time.perf_counter()
                    np.mean([fn() for fn in calls], axis=0)
                    timings.append(time.perf_counter() - start)
                measurements.append(
                    {
                        "config": config["name"],
                        "fold": fold,
                        "pool": pools[test[0]]["query"],
                        "candidate_count": 4,
                        "ensemble_members": 3,
                        "device": "cpu" if config["kind"] == "ridge" else "cuda",
                        "median_seconds": float(np.median(timings)),
                        "p95_seconds": float(np.quantile(timings, 0.95)),
                        "replay_max_error_pp": float(
                            np.max(abs(reconstructed - target))
                        ),
                    }
                )
                del calls
        old = [p["features"]["seconds"] for p in pools]
        enhanced = [p["features"]["seconds_including_gradient_probes"] for p in pools]
        return put(
            output,
            {
                "artifact_roundtrip_passed": True,
                "new_training_fits": 0,
                "feature_seconds_mean_concurrent_CPU": {
                    "base": float(np.mean(old)),
                    "enhanced": float(np.mean(enhanced)),
                },
                "feature_seconds_p95_concurrent_CPU": {
                    "base": float(np.quantile(old, 0.95)),
                    "enhanced": float(np.quantile(enhanced, 0.95)),
                },
                "cached_input_features_and_graphs": True,
                "includes_output_transfer_and_ensemble": True,
                "does_not_include_graph_build_or_support_probes_in_inference_timing": True,
                "timing_panel_not_full_deployment_benchmark": True,
                "measurements": measurements,
                "source_sha256": file_sha256(ROOT / "src/galaxy35r1/costs.py"),
            },
        )
    finally:
        restore_rng(rng)
