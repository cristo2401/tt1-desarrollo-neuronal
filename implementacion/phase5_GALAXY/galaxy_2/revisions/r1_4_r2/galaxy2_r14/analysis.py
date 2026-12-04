"""Analysis fixed before the new evaluation; no success-only gate decisions."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_galaxy2.durability import load_json, save_json

from .study import anchor_key, context_key


def mean(values):
    return float(np.mean(values)) if values else None


def hierarchical(groups, settings):
    if len(groups) != 12 or any(len(v) != 4 for v in groups.values()):
        return {
            "status": "INCOMPLETE_NO_SUPERIORITY_CLAIM",
            "available_lineages": sum(map(len, groups.values())),
        }
    x = np.asarray([groups[key] for key in sorted(groups)], dtype=float)
    rng = np.random.default_rng(settings["bootstrap_seed"])
    repeats = settings["bootstrap_replicates"]
    m = rng.integers(12, size=(repeats, 12))
    s = rng.integers(4, size=(repeats, 12, 4))
    boot = x[m[:, :, None], s].mean(axis=(1, 2))
    tail = 0.05 / settings["primary_contrast_count"] / 2
    return {
        "mean": float(x.mean()),
        "paired_source_lineages": 48,
        "bonferroni_approximate_interval": np.quantile(boot, [tail, 1 - tail]).tolist(),
        "approximate_not_exact_coverage": True,
        "source_lineages_not_new_search_replication": True,
    }


def analyze(output, settings):
    catalog = load_json(output / "catalog.json")
    raw, parents = [], {}
    for row in catalog["programs"]:
        for width, insertion in settings["receivers"]:
            key = context_key(row, width, insertion)
            result = load_json(output / "contexts" / key / "result.json")
            assert result["identity"]["source"] == row
            parent_id = anchor_key(row, width, insertion)
            parent = load_json(output / "parents" / parent_id / "result.json")
            assert canonical_sha256(parent) == result["identity"]["parent"]
            parents[parent_id] = parent
            c = result["arms"].get("CANDIDATE")
            raw.append(
                {
                    "job": key,
                    "lineage": row["lineage"],
                    "mechanism": row["mechanism"],
                    "method": row["method"],
                    "selection": row["selection"],
                    "program_sha256": row["program_sha256"],
                    "genome": row["genome"],
                    "sampling_propensity": row["sampling_propensity"],
                    "receiver": f"{width}_{insertion}",
                    "mastered_anchor": result["mastered_anchor"],
                    "informative_lesion": result["informative_lesion"],
                    "failures": result["failures"],
                    "effects": result["effects"],
                    "resources": result["resources"],
                    "state": None if c is None else c["state"],
                    "absolute": None
                    if c is None
                    else {
                        "A_before": parent["anchor_eval_before"],
                        "B_candidate": c["frozen_B"],
                        "A_after_candidate": c["retained_A"],
                        "A_after_noop": result["arms"]["NOOP"]["retained_A"],
                        "return_candidate": c["return_A"]["endpoint"],
                        "return_noop": result["arms"]["NOOP"]["return_A"]["endpoint"],
                        "repair_candidate": c["repair_A"]["endpoint"],
                        "repair_noop": result["arms"]["NOOP"]["repair_A"]["endpoint"],
                    },
                }
            )
    assert len(raw) == 864 and len(parents) == 144
    # Repeated receivers and two candidates are never counted as independent searches.
    summaries, primary = {}, {}
    for method in settings["methods"]:
        summaries[method] = {}
        for selection in settings["selections"]:
            selected = [r for r in raw if r["method"] == method and r["selection"] == selection]
            by_lineage = defaultdict(list)
            for r in selected:
                by_lineage[r["lineage"]].append(r)
            summary = {
                "source_lineages": len(by_lineage),
                "context_pairs": len(selected),
                "numerical_rejections": sum(bool(r["failures"]) for r in selected),
                "noninformative_retention_pairs": sum(not r["mastered_anchor"] for r in selected),
                "noninformative_repair_pairs": sum(not r["informative_lesion"] for r in selected),
                "controls": {},
            }
            for control in ("NOOP", "PARAMETER_STATIC", "MAC_STATIC"):
                metrics, groups = {}, defaultdict(list)
                for metric in (
                    "B_delta",
                    "retention_delta",
                    "return_auc_delta",
                    "repair_auc_delta",
                ):
                    all_means, qualified_means = [], []
                    complete = 0
                    for rows in by_lineage.values():
                        if len(rows) != 3:
                            raise ValueError("missing receiver")
                        finite = [r for r in rows if control in r["effects"]]
                        if len(finite) != 3:
                            continue  # explicit denominator below, never a full-matrix pass
                        complete += 1
                        value = mean([r["effects"][control][metric] for r in finite])
                        all_means.append(value)
                        qualifier = (
                            "informative_lesion"
                            if metric == "repair_auc_delta"
                            else "mastered_anchor"
                        )
                        informative = [r for r in finite if r[qualifier]]
                        if informative:
                            qualified_means.append(
                                mean([r["effects"][control][metric] for r in informative])
                            )
                        if metric == "B_delta":
                            groups[rows[0]["mechanism"]].append(value)
                    metrics[metric] = {
                        "all_complete_lineages_mean": mean(all_means),
                        "complete_lineages": complete,
                        "qualified_contexts_lineage_mean": mean(qualified_means),
                        "qualified_lineages": len(qualified_means),
                        "positive_lineages": sum(v > 0 for v in all_means),
                    }
                summary["controls"][control] = metrics
                if selection == "CHAMPION":
                    primary[f"{method}_MINUS_{control}_B"] = hierarchical(groups, settings)
            memory_rows = [r for r in selected if r["state"] is not None]
            memory_groups = defaultdict(list)
            for r in memory_rows:
                memory_groups[r["lineage"]].append(r["state"])
            summary["memory"] = {
                "available_episodic_source_lineages": len(memory_groups),
                **{
                    k: mean([mean([r[k] for r in rows]) for rows in memory_groups.values()])
                    for k in (
                        "first_accuracy",
                        "second_accuracy",
                        "natural_minus_reset",
                        "natural_minus_permuted",
                        "state_slots",
                    )
                },
                "positive_permuted_effect_lineages": sum(
                    mean([r["natural_minus_permuted"] for r in rows]) > 0
                    for rows in memory_groups.values()
                ),
            }
            summaries[method][selection] = summary
    parent_values = list(parents.values())
    qualified_fraction = sum(p["mastered"] for p in parent_values) / len(parent_values)
    damage_fraction = sum(p["damage_informative"] for p in parent_values) / len(parent_values)
    result = {
        "schema": "galaxy2-r14-summary-v1",
        "status": "COMPLETE_REQUIRES_SCIENTIFIC_REVIEW",
        "context_pairs": len(raw),
        "source_search_lineages": 144,
        "selected_program_occurrences": 288,
        "measurement_coverage_adequate": min(qualified_fraction, damage_fraction)
        >= settings["calibration_required_fraction"],
        "measurement_delivery_complete": True,
        "parents": {
            "n": len(parents),
            "mastered": sum(p["mastered"] for p in parent_values),
            "informative_lesions": sum(p["damage_informative"] for p in parent_values),
            "initial_A_mean": mean([p["anchor_eval_before"] for p in parent_values]),
            "initial_A_median": float(np.median([p["anchor_eval_before"] for p in parent_values])),
            "lesion_drop_eval_mean": mean(
                [p["anchor_eval_before"] - p["damage_eval_before"] for p in parent_values]
            ),
        },
        "numerical_rejections": sum(bool(r["failures"]) for r in raw),
        "failure_reasons": dict(Counter(f["reason"] for r in raw for f in r["failures"].values())),
        "primary_comparisons": primary,
        "method_summaries": summaries,
        "static_inventory": {
            "source_champions_audited": len(catalog["inventory"]),
            "parameter_profiles_available": len(catalog["inventory"]),
            "logical_mac_profiles_available": len(catalog["inventory"]),
            "profile_feasibility_is_not_efficacy": True,
        },
        "claim_scope": "New evaluation of existing selected structures, not new discovery, not continual organism learning.",
        "original_gate_unchanged": True,
        "galaxy2_advance_allowed": False,
        "confirmatory_claims_allowed": False,
    }
    artifacts = {
        "context_atlas.json": {
            "schema": "galaxy2-r14-context-labels-v1",
            "rows": raw,
            "split_warning": "Group related programs, source lineage, parent seed and task to prevent leakage.",
            "missing_outcomes_are_not_zero": True,
            "galaxy2_advance_allowed": False,
        },
        "analysis.json": result,
    }
    # Publish the atlas first and the completion analysis last. A cut between them
    # resumes by validating the existing artifact, never overwriting its contents.
    for name, payload in artifacts.items():
        path = output / name
        if path.exists():
            if load_json(path) != payload:
                raise ValueError(f"analysis artifact changed: {name}")
        else:
            save_json(path, payload, exclusive=True)
    return result
