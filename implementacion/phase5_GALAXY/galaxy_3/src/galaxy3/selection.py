"""Separate immutable predictions, inner-only choices, and outer outcome analysis."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from neurodev_galaxy2.durability import derived_seed, load_json
from neurodev_galaxy2.provenance import file_sha256

from .catalog import queries
from .common import ART, TARGETS, parent_key, put, query_key, settings
from .learning import clean, predict
from .models import load_predictor
from .trials import labels


def predict_reserved(catalog):
    path = ART / "reserved/predictions.json"
    if path.exists():
        return load_json(path)
    if list((ART / "reserved/contexts").glob("*/result.json")):
        raise ValueError("cannot create predictions after reserved outcomes exist")
    names = load_json(ART / "learning/feature_contract.json")["names"]
    calibration = load_json(ART / "learning/summary.json")
    models = {
        k: load_predictor(ART / "learning" / k / "model.json") for k in ("learned", "baseline")
    }
    rows = []
    for q in queries(catalog, "reserved"):
        feature = load_json(ART / "reserved/features" / (query_key(q) + ".json"))
        x = np.array([[feature["features"][k] for k in names]])
        pred = {k: predict(m, x)[0] for k, m in models.items()}
        model = models["learned"][0]
        distance = float(np.max(np.abs((x - model.mean) / model.scale)))
        radius = calibration["interval_radius"]
        safe = (
            radius[0] is not None
            and radius[1] is not None
            and pred["learned"][0] - radius[0] > 0
            and pred["learned"][1] - radius[1] >= -0.01
            and distance <= calibration["ood_distance_threshold"]
            and feature["shadow_failure"] is None
        )
        residuals = np.array(calibration["calibration_signed_group_residuals"][1])
        probability = (
            float(np.mean(pred["learned"][1] + residuals < -0.01)) if len(residuals) else None
        )
        rows.append(
            clean(
                {
                    "query": q,
                    "mean": pred,
                    "interval_radius": radius,
                    "shadow_failure": feature["shadow_failure"],
                    "ood_distance": distance,
                    "ood": distance > calibration["ood_distance_threshold"],
                    "conservative_eligible": safe,
                    "predicted_damage_probability": probability,
                    "feature_file_sha256": file_sha256(
                        ART / "reserved/features" / (query_key(q) + ".json")
                    ),
                }
            )
        )
    return put(
        path,
        {
            "rows": rows,
            "reserved_outcomes_opened": False,
            "predictor_sha256": file_sha256(ART / "learning/learned/model.json"),
            "baseline_sha256": file_sha256(ART / "learning/baseline/model.json"),
        },
    )


def rank(rows, policy):
    valid = [r for r in rows if r["shadow_failure"] is None]
    if policy == "conservative":
        valid = [r for r in valid if r["conservative_eligible"]]

    def key(r):
        q = r["query"]
        if policy == "uniform":
            score = derived_seed("G3_UNIFORM_SELECTION", parent_key(q), q["program_sha256"])
        elif policy == "resources":
            # Fixed size rule, no outcomes, expressed using the same public program description.
            score = -sum(g["value"] * 96 for g in q["genome"]["genes"] if g["kind"] == "LINEAR")
        else:
            score = r["mean"]["baseline" if policy == "baseline" else "learned"][0]
        return -score, q["program_sha256"]

    return sorted(valid, key=key)[:2]


def choose_from_inner(ranked, inner_records, conservative=False):
    best, score = None, 0.0
    for row, record in zip(ranked, inner_records):
        if "CANDIDATE" not in record["arms"]:
            continue
        c, n = record["arms"]["CANDIDATE"], record["arms"]["NOOP"]
        benefit = c["B"] - n["B"]
        if conservative and c["A"] - n["A"] < -0.01:
            continue
        if benefit > score:
            best, score = query_key(row["query"]), benefit
    return best


def commit_choices():
    path = ART / "reserved/choices.json"
    if path.exists():
        return load_json(path)
    groups = defaultdict(list)
    for r in load_json(ART / "reserved/predictions.json")["rows"]:
        groups[parent_key(r["query"])].append(r)
    choices = []
    for group, rows in sorted(groups.items()):
        assert len(rows) == 8
        for policy in ("learned", "baseline", "uniform", "resources", "conservative", "noop"):
            selected = [] if policy == "noop" else rank(rows, policy)
            records = [
                load_json(
                    ART / "reserved/contexts" / query_key(r["query"]) / "selection_inner.json"
                )
                for r in selected
            ]
            choices.append(
                {
                    "group": group,
                    "policy": policy,
                    "revealed": [query_key(r["query"]) for r in selected],
                    "chosen": choose_from_inner(selected, records, policy == "conservative"),
                    "first_ranked": query_key(selected[0]["query"]) if selected else None,
                }
            )
    return put(
        path,
        {
            "choices": choices,
            "final_outcomes_used": False,
            "predictions_sha256": file_sha256(ART / "reserved/predictions.json"),
        },
    )


def interval(mechanism_values):
    x = np.asarray([v for _, v in sorted(mechanism_values.items())])
    if x.shape != (12, 4):
        raise ValueError(f"incomplete primary comparison: {x.shape}")
    rng = np.random.default_rng(settings()["bootstrap_seed"])
    n = settings()["bootstrap_replicates"]
    m = rng.integers(12, size=(n, 12))
    s = rng.integers(4, size=(n, 12, 4))
    boot = x[m[:, :, None], s].mean((1, 2))
    return {
        "mean": float(x.mean()),
        "approximate_interval95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "independent_seed_cells": 48,
        "conditional_on_fixed_program_pool": True,
    }


def analyze_reserved():
    decisions = load_json(ART / "reserved/choices.json")
    prediction = load_json(ART / "reserved/predictions.json")
    records = {
        query_key(r["query"]): load_json(
            ART / "reserved/contexts" / query_key(r["query"]) / "result.json"
        )
        for r in prediction["rows"]
    }
    by_group = defaultdict(list)
    pred_by_key = {query_key(r["query"]): r for r in prediction["rows"]}
    for k, r in records.items():
        by_group[parent_key(r["query"])].append(k)
    outcomes, policies = {}, defaultdict(list)
    for choice in decisions["choices"]:
        group, policy = choice["group"], choice["policy"]
        keys = by_group[group]
        reference = records[keys[0]]["arms"]["NOOP"]
        key = choice["chosen"]
        chosen = reference if key is None else records[key]["arms"]["CANDIDATE"]
        delta = [
            chosen["outer"]["B"] - reference["outer"]["B"],
            chosen["outer"]["A"] - reference["outer"]["A"],
        ]
        outcomes[group, policy] = delta
        oracle = max(
            [0.0] + [labels(records[k])[0] for k in keys if labels(records[k])[0] is not None]
        )
        policies[policy].append(
            {
                "group": group,
                "chosen": key,
                "B_delta": delta[0],
                "retention_delta": delta[1],
                "regret": oracle - delta[0],
                "revealed": len(choice["revealed"]),
                "harm": key is not None and delta[1] < -0.01,
            }
        )
    paired = defaultdict(lambda: defaultdict(list))
    for group, keys in by_group.items():
        q = records[keys[0]]["query"]
        paired[q["mechanism"]][q["replica"]].append(
            outcomes[group, "learned"][0] - outcomes[group, "baseline"][0]
        )
    test = interval({m: [float(np.mean(v[s])) for s in sorted(v)] for m, v in paired.items()})
    summaries = {}
    for name, rows in policies.items():
        accepted = [r for r in rows if r["chosen"] is not None]
        summaries[name] = {
            "choices": len(rows),
            "accepted": len(accepted),
            "mean_B_delta": float(np.mean([r["B_delta"] for r in rows])),
            "mean_retention_delta": float(np.mean([r["retention_delta"] for r in rows])),
            "mean_regret": float(np.mean([r["regret"] for r in rows])),
            "mean_adaptations": float(np.mean([r["revealed"] for r in rows])),
            "selected_harm_rate": float(np.mean([r["harm"] for r in accepted]))
            if accepted
            else None,
        }
    accuracy = {}
    for k, target in enumerate(TARGETS):
        errors, covered, predicted_damage, actual_damage = [], [], [], []
        for key, record in records.items():
            actual = labels(record)[k]
            if (k in (1, 2) and not record["mastered_anchor"]) or (
                k == 3 and not record["informative_lesion"]
            ):
                actual = None
            r = pred_by_key[key]
            estimate = r["mean"]["learned"][k]
            if actual is not None and estimate is not None:
                errors.append(abs(actual - estimate))
                radius = r["interval_radius"][k]
                if radius is not None:
                    covered.append(abs(actual - estimate) <= radius)
            if k == 1 and actual is not None and r["predicted_damage_probability"] is not None:
                predicted_damage.append(r["predicted_damage_probability"])
                actual_damage.append(actual < -0.01)
        accuracy[target] = {
            "n": len(errors),
            "MAE": float(np.mean(errors)) if errors else None,
            "interval_coverage": float(np.mean(covered)) if covered else None,
            "coverage_n": len(covered),
        }
        if predicted_damage:
            accuracy[target]["damage_brier"] = float(
                np.mean((np.array(predicted_damage) - actual_damage) ** 2)
            )
    parents = [load_json(p) for p in (ART / "reserved/parents").glob("*/result.json")]
    summary = {
        "status": "COMPLETE_REQUIRES_SCIENTIFIC_REVIEW",
        "contexts": len(records),
        "programs": 24,
        "decision_contexts": len(by_group),
        "primary": test,
        "policies": summaries,
        "prediction": accuracy,
        "numerical_rejections": sum(bool(r["failures"]) for r in records.values()),
        "mastered_parents": sum(p["mastered"] for p in parents),
        "parents": len(parents),
        "informative_lesions": sum(p["damage_informative"] for p in parents),
        "utility_criterion_passed": test["mean"] >= 0.01 and test["approximate_interval95"][0] > 0,
        "automatic_conservative_deployment_allowed": False,
        "galaxy2_historical_gate_unchanged": True,
        "galaxy4_automatic_advance_allowed": False,
        "total_compute_efficiency_demonstrated": False,
        "choices_sha256": file_sha256(ART / "reserved/choices.json"),
    }
    put(ART / "reserved/selected_outcomes.json", {"policies": dict(policies)})
    return put(ART / "reserved/analysis.json", clean(summary))


def analyze_ambiguity(catalog):
    groups = defaultdict(list)
    for q in queries(catalog, "ambiguity"):
        record = load_json(ART / "ambiguity/contexts" / query_key(q) / "result.json")
        groups[q["mechanism"]].append(record)
    result = {}
    for mechanism, rows in groups.items():
        result[mechanism] = {
            "contexts": len(rows),
            "failures": sum(bool(r["failures"]) for r in rows),
            "mastered": sum(r["mastered_anchor"] for r in rows),
            "informative_lesions": sum(r["informative_lesion"] for r in rows),
            "arms": {},
        }
        for label in ("CANDIDATE", "NOOP", "PARAMETER_STATIC", "MAC_STATIC"):
            arms = [r["arms"][label] for r in rows if label in r["arms"]]
            result[mechanism]["arms"][label] = {
                "n": len(arms),
                "B": float(np.mean([a["outer"]["B"] for a in arms])) if arms else None,
                "retained_A": float(np.mean([a["outer"]["A"] for a in arms])) if arms else None,
                "return_auc": float(np.mean([a["return_A"]["auc"] for a in arms]))
                if arms
                else None,
                "repair_auc": float(np.mean([a["repair_A"]["auc"] for a in arms]))
                if arms
                else None,
            }
    return put(
        ART / "ambiguity/analysis.json",
        {"status": "DESCRIPTIVE_COMPLETE", "groups": result, "rescues_primary_test": False},
    )


def analyze_noise(catalog):
    groups = defaultdict(list)
    for q in queries(catalog, "noise"):
        groups[q["program_sha256"]].append(q)
    rows = []
    for sha, qs in sorted(groups.items()):
        original = {k: v for k, v in qs[0].items() if k != "repeat"}
        original["cohort"] = "development"
        paths = [ART / "development/contexts" / query_key(original) / "result.json"]
        paths += [ART / "noise/contexts" / query_key(q) / "result.json" for q in qs]
        records = [load_json(p) for p in paths]
        values = [labels(r)[0] for r in records]
        valid = [v for v in values if v is not None]
        rows.append(
            {
                "program_sha256": sha,
                "B_deltas": values,
                "initialization_sd": float(np.std(valid, ddof=1)) if len(valid) > 1 else None,
                "numerical_rejections": len(values) - len(valid),
            }
        )
    return put(
        ART / "noise/analysis.json",
        {
            "scope": "PIECE_INITIALIZATION_ONLY_DESCRIPTIVE",
            "host_data_schedule_fixed": True,
            "rows": rows,
            "adaptive_budget_change": False,
        },
    )
