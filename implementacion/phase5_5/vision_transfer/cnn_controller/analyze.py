"""Check paired runs, reload the saved models and summarize effects on held-out images."""

import json
from collections import Counter

import numpy as np
import torch
from scipy.stats import t

from experiment import ARMS, DATASETS, HERE, TARGET_SEEDS, partition, read_images, write_json
from predict import Predictor


def paired(x, y):
    delta = np.array(x) - np.array(y)
    width = t.ppf(0.975, len(delta) - 1) * delta.std(ddof=1) / len(delta) ** 0.5
    return dict(
        mean=float(delta.mean()),
        low=float(delta.mean() - width),
        high=float(delta.mean() + width),
        wins=int((delta > 0).sum()),
    )


def collect_scores():
    dirs = {
        "original_design": (HERE / "results", ARMS),
        "inherited": (HERE / "inherited", ("visual", "original", "cnn")),
        "residual": (
            HERE / "residual",
            ("visual", "original", "constant", "warm_visual", "warm_original"),
        ),
        "mixed": (HERE / "mixed", ("visual", "constant", "cnn", "original")),
    }
    stats, contrasts = {}, {}
    for name in DATASETS:
        stats[name], contrasts[name] = {}, {}
        hashes = {}
        mixed_donors = {}
        for design, (folder, arms) in dirs.items():
            stats[name][design] = {}
            for arm in arms:
                accuracy, growth, choices = [], [], Counter()
                for seed in TARGET_SEEDS:
                    row = json.loads((folder / f"{name}_{seed}_{arm}.json").read_text())
                    assert row["seed"] == seed and row["dataset"] == name and row["arm"] == arm
                    identity = row["stream_hash"], row["exam_hash"]
                    workflow = ("mixed" if design == "mixed" else "incremental", seed)
                    assert row["n"] == 5000 and hashes.setdefault(workflow, identity) == identity
                    assert row["exam_hash"] == hashes["incremental", seed][1]
                    if design == "mixed" and arm != "cnn":
                        assert mixed_donors.setdefault(seed, row["donor_sha256"]) == row["donor_sha256"]
                    assert len(row["events"]) == 5
                    accuracy.append(100 * row["correct"] / row["n"])
                    growth.append(row["additions"])
                    choices.update(e["choice"] for e in row["events"])
                stats[name][design][arm] = dict(
                    mean=float(np.mean(accuracy)),
                    seeds=accuracy,
                    additions=growth,
                    choices=dict(choices),
                )

        def scores(design, arm):
            return stats[name][design][arm]["seeds"]

        for design, arm, refdesign, refarm in (
            ("original_design", "visual", "original_design", "original"),
            ("inherited", "visual", "inherited", "original"),
            ("residual", "visual", "residual", "original"),
            ("residual", "visual", "residual", "constant"),
            ("residual", "visual", "original_design", "cnn"),
            ("residual", "warm_visual", "inherited", "cnn"),
            ("residual", "warm_visual", "residual", "warm_original"),
            ("residual", "warm_visual", "residual", "visual"),
            ("mixed", "visual", "mixed", "cnn"),
            ("mixed", "visual", "mixed", "original"),
            ("mixed", "visual", "mixed", "constant"),
        ):
            label = f"{design}.{arm} minus {refdesign}.{refarm}"
            contrasts[name][label] = paired(scores(design, arm), scores(refdesign, refarm))
    return stats, contrasts


def verify_checkpoints(stats):
    rows = []
    for name in DATASETS:
        images, labels = read_images(name)
        exam = partition(labels, int(labels.max()) + 1)[2]
        for design, arm, path in (
            ("original_design", "visual", HERE / f"{name}_organism.pt"),
            ("inherited", "visual", HERE / "inherited" / f"{name}_organism.pt"),
            ("residual", "visual", HERE / "residual" / f"{name}_visual.pt"),
            ("residual", "warm_visual", HERE / "residual" / f"{name}_warm_visual.pt"),
            ("mixed", "visual", HERE / "mixed" / f"{name}_visual.pt"),
        ):
            model = Predictor(path)
            predictions = np.asarray(model.predict(images[exam]))
            accuracy = float(100 * np.mean(predictions == labels[exam]))
            expected = stats[name][design][arm]["seeds"][0]
            assert abs(accuracy - expected) < 1e-7, (path, accuracy, expected)
            single = model.predict(images[exam[:1]])
            assert len(single) == 1 and 0 <= single[0] < model.saved["classes"]
            result = dict(
                dataset=name, design=design, arm=arm, seed=model.saved["seed"], accuracy=accuracy
            )
            if model.residual:
                with torch.no_grad():
                    for expert in model.model.experts:
                        expert.gate.zero_()
                off = np.asarray(model.predict(images[exam]))
                result.update(
                    gates_off=float(100 * np.mean(off == labels[exam])),
                    changed_labels=int(np.count_nonzero(predictions != off)),
                )
            rows.append(result)
    return rows


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    stats, contrasts = collect_scores()
    checks = verify_checkpoints(stats)
    write_json(HERE / "summary.json", dict(results=stats, contrasts=contrasts, reloads=checks))
    for name in DATASETS:
        print(name)
        for d, group in stats[name].items():
            print(d, {arm: round(r["mean"], 2) for arm, r in group.items()})
        for key, c in contrasts[name].items():
            print(key, f"{c['mean']:+.2f} [{c['low']:+.2f}, {c['high']:+.2f}]")
