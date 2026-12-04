"""Same-case retrospective audit, no fitting or changes to historical results."""

import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np
from galaxy3r2.catalog import queries
from galaxy3r2.common import ART as R2
from galaxy3r2.common import query_key, verify
from galaxy3r2.learning import choose, dataset, groups
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256

from galaxy3.common import put

from .audit import verify as verify_review
from .service import FrozenPredictor

ART = Path(__file__).resolve().parents[2] / "artifacts"


def expected_uniform(rows):
    """Exact expectation for uniform ordered top-2, chosen only using inner B."""
    result = {}
    for group, indices in groups(rows).items():
        noop = next(i for i in indices if rows[i]["noop"])
        candidates = [i for i in indices if not rows[i]["noop"] and rows[i]["failure"] is None]
        outcomes = []
        for pair in itertools.permutations(candidates, min(2, len(candidates))):
            selected, best = noop, 0.0
            for i in pair:
                value = rows[i]["innerB"]
                if value is not None and value > best:
                    selected, best = i, value
            outcomes.append(rows[selected]["labels"][0])
        result[group] = float(np.mean(outcomes)) if outcomes else 0.0
    return result


def cluster_contrast(rows, values, reference):
    grouped = defaultdict(list)
    for r in rows:
        if r["noop"]:
            q, group = r["query"], r["group"]
            grouped[q["genome"]["layout"], q["fold"]].append(values[group] - reference[group])
    x = np.asarray(
        [
            [np.mean(grouped[layout, fold]) for fold in range(4)]
            for layout in ("SET", "SEQUENCE", "GRID")
        ]
    )
    if not np.isfinite(x).all():
        raise ValueError("incomplete lineage comparison")
    rng = np.random.default_rng(310191026)
    ids = rng.integers(4, size=(20000, 3, 4))
    boot = x[np.arange(3)[None, :, None], ids].mean((1, 2))
    return {
        "mean": float(x.mean()),
        "interval95_descriptive": np.quantile(boot, [0.025, 0.975]).tolist(),
        "lineages": 12,
        "confirmatory": False,
    }


def main():
    verify_review()
    verify()
    catalog = load_json(R2 / "catalog.json")
    all_rows = dataset(catalog)
    indices = [i for i, r in enumerate(all_rows) if r["query"]["regime"] == "transfer"]
    rows = [all_rows[i] for i in indices]
    assert len(rows) == 1920 and sum(not r["noop"] for r in rows) == 1536
    input_files = [R2 / "delivery_manifest.json"]
    input_files += [
        R2 / "features" / (query_key(q) + ".json")
        for q in queries(catalog)
        if q["regime"] == "transfer"
    ]
    rankings, versions = {}, {}
    for version in ("v1", "r1"):
        model = FrozenPredictor(version)
        scores = [0.0 if r["noop"] else model.predict(r["features"])[0] for r in rows]
        rankings[version + "_frozen"] = scores
        statuses = [model.geometry.status(r["features"]) for r in rows if not r["noop"]]
        versions[version] = {
            "model_sha256": model.sha256,
            "refit": False,
            "legacy_support_threshold": model.legacy_limit,
            "reviewed_continuous_threshold": model.limit,
            "calibration_rows": len(model.calibration_feature_files),
            "calibration_novel_rows": model.geometry.calibration_novel_rows,
            "new_support_alarm_contexts": sum(s["ood"] for s in statuses),
            "novel_constant_contexts": sum(bool(s["novel_constant_features"]) for s in statuses),
            "support_alarm_is_not_validation_of_unknown_detection": True,
        }
    r2_summary = load_json(R2 / "learning/summary.json")
    for name in r2_summary["models"]:
        path = R2 / "learning" / name / "result.json"
        record = load_json(path)
        input_files.append(path)
        if "OOF_scores" in record:
            rankings["r2_" + name] = [record["OOF_scores"][i] for i in indices]
    for name in ("small", "large"):
        rankings[name] = [
            0.0
            if r["noop"]
            else (-1 if name == "small" else 1) * r["features"]["p_resident_parameters"]
            for r in rows
        ]
    # Commit all scores before computing any paired comparisons in this audit.
    put(
        ART / "predictions.json",
        {
            "row_keys": [r["key"] for r in rows],
            "scores": rankings,
            "versions": versions,
            "posthoc_previously_observed_outcomes": True,
        },
    )
    choices = {name: choose(rows, score) for name, score in rankings.items()}
    put(
        ART / "choices.json",
        {
            "policies": choices,
            "selection_uses_inner_B_only": True,
            "uniform_reference": "EXACT_EXPECTATION_OVER_ORDERED_PAIRS",
        },
    )
    reference = expected_uniform(rows)
    results = {}
    for name, decisions in choices.items():
        chosen = [rows[d["chosen"]] for d in decisions]
        values = {d["group"]: rows[d["chosen"]]["labels"][0] for d in decisions}
        results[name] = {
            "B_delta": float(np.mean(list(values.values()))),
            "A_delta": float(np.mean([r["labels"][1] for r in chosen])),
            "accepted": sum(not r["noop"] for r in chosen),
            "direct_B_delta": float(
                np.mean([rows[d["direct"]]["labels"][0] or 0 for d in decisions])
            ),
            "vs_exact_uniform": cluster_contrast(rows, values, reference),
        }
    put(ART / "input_manifest.json", {"files": {str(p): file_sha256(p) for p in input_files}})
    result = {
        "status": "POSTHOC_COMMON_CASE_AUDIT_NOT_NEW_VALIDATION",
        "contexts": 1536,
        "decisions": 384,
        "candidate_options": 4,
        "adaptations_per_policy": 2,
        "regime": "transfer",
        "exact_uniform_B_delta": float(np.mean(list(reference.values()))),
        "original_uniform_single_draw_B_delta": r2_summary["models"]["uniform"]["transfer"]["B"],
        "policies": results,
        "reviewed_support": versions,
        "new_training_performed": False,
        "model_promoted": False,
        "galaxy4_advance_allowed": False,
        "limitations": [
            "All R2 outcomes were already inspected before this audit.",
            "V1/R1 frozen and R2 OOF have different training histories.",
            "The historical ranking policy does not apply the consultation OOD veto.",
            "Equal two-trial budget is not equal end-to-end compute.",
        ],
    }
    print(put(ART / "common_benchmark.json", result))


if __name__ == "__main__":
    main()
