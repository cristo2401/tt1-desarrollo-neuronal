"""Fixed-matrix R1.3 discovery analysis, deliberately not a replacement gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from neurodev_galaxy2.analysis import _load_run
from neurodev_galaxy2.durability import save_json
from neurodev_galaxy2.provenance import file_sha256
from neurodev_galaxy2.revision13 import jobs, lineage_config, read_config, validate_run


def hierarchical_interval(groups, *, repeats, seed, contrast_count=7, alpha=0.05):
    if not groups or any(not values for values in groups.values()):
        raise ValueError("empty hierarchical sample")
    array = np.asarray([groups[key] for key in sorted(groups)], dtype=float)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("balanced finite paired matrix required")
    generator = np.random.default_rng(seed)
    families, replicates = array.shape
    selected_families = generator.integers(families, size=(repeats, families))
    selected_replicates = generator.integers(replicates, size=(repeats, families, replicates))
    samples = array[selected_families[:, :, None], selected_replicates].mean(axis=(1, 2))
    tail = alpha / contrast_count / 2
    return {
        "mean": float(array.mean()),
        "paired_lineages": int(array.size),
        "mechanisms": families,
        "replicates_per_mechanism": replicates,
        "nominal_interval_level": 1 - alpha / contrast_count,
        "bonferroni_percentile_interval": np.quantile(samples, [tail, 1 - tail]).tolist(),
        "bootstrap_replicates": repeats,
        "bootstrap_seed": seed,
        "positive_lineage_fraction": float((array > 0).mean()),
        "per_mechanism_mean": {key: float(np.mean(values)) for key, values in groups.items()},
        "approximate_not_exact_coverage": True,
    }


def analyze(campaign, protocol):
    expected = {
        (job[0], job[1], lineage_config(protocol, job).seed): lineage_config(
            protocol, job
        ).to_dict()
        for job in jobs(protocol)
    }
    observed = {}
    raw = {}
    hashes = set()
    dependencies = set()
    for path in sorted((campaign / "runs").glob("*/run.json")):
        run = validate_run(path, protocol=protocol)
        config = run["config"]
        key = (config["mechanism"], config["method"], config["seed"])
        if key in observed or key not in expected or config != expected[key]:
            raise ValueError("duplicate, unexpected or modified lineage")
        observed[key] = _load_run(path)
        raw[key] = run
        hashes.add(run["galaxy2_source_tree_sha256"])
        dependencies.add(run["dependency_lock_sha256"])
    if set(observed) != set(expected):
        raise ValueError(f"full fixed matrix required: {len(observed)}/{len(expected)}")
    if len(hashes) != 1 or len(dependencies) != 1:
        raise ValueError("mixed scientific source or dependencies")
    options = protocol["primary_analysis"]
    primary = options["primary_method"]
    primary_keys = sorted(key for key in observed if key[1] == primary)
    comparisons = {}
    for control in ["NOOP", "PARAMETER_MATCHED", "COMPUTE_MATCHED"]:
        groups = {}
        missing = []
        for key in primary_keys:
            run = raw[key]
            champion = next(
                c
                for c in run["candidates"]
                if c["canonical_program_sha256"] == run["static_control_champion_sha256"]
            )
            delta = champion["frozen"]["frozen_delta"]
            if control != "NOOP":
                reference = champion["static_controls"][control.lower()]
                if reference is None:
                    missing.append(list(key))
                    continue
                delta -= reference["metrics"]["frozen_delta"]
            groups.setdefault(key[0], []).append(delta)
        label = f"MAP_ELITES_MINUS_{control}_FROZEN_ACCURACY"
        comparisons[label] = {"status": "MISSING_CONTROLS_NO_UTILITY_PASS", "missing": missing}
        if not missing:
            comparisons[label] = hierarchical_interval(
                groups,
                repeats=options["bootstrap_replicates"],
                seed=options["bootstrap_seed"] + len(comparisons),
                contrast_count=options["primary_contrast_count"],
                alpha=options["familywise_alpha"],
            )
    for control in options["qd_contrasts"]:
        groups = {}
        for key in primary_keys:
            comparison_key = (key[0], control, key[2])
            delta = observed[key].qd_score - observed[comparison_key].qd_score
            groups.setdefault(key[0], []).append(delta)
        comparisons[f"MAP_ELITES_MINUS_{control}_QD"] = hierarchical_interval(
            groups,
            repeats=options["bootstrap_replicates"],
            seed=options["bootstrap_seed"] + len(comparisons) + 1,
            contrast_count=options["primary_contrast_count"],
            alpha=options["familywise_alpha"],
        )
    method_summaries = {}
    for method in protocol["methods"]:
        rows = [value for key, value in observed.items() if key[1] == method]
        method_summaries[method] = {
            "search_lineages": len(rows),
            "mean_champion_frozen_delta": float(np.mean([r.champion_frozen_delta for r in rows])),
            "mean_qd_score": float(np.mean([r.qd_score for r in rows])),
            "mean_coverage": float(np.mean([r.coverage for r in rows])),
            "static_match_fraction": float(np.mean([r.champion_resource_match for r in rows])),
            "descriptive_not_a_selection_rule": True,
        }
    return {
        "schema": "phase5-galaxy2-r13-independent-analysis-v1",
        "status": "FIXED_DISCOVERY_MATRIX_COMPLETE_EXTERNAL_CONTEXT_AND_GATE_REVIEW_PENDING",
        "run_count": len(observed),
        "source_sha256": next(iter(hashes)),
        "dependency_sha256": next(iter(dependencies)),
        "analysis_tool_sha256": file_sha256(Path(__file__).resolve()),
        "primary_comparisons": comparisons,
        "method_summaries": method_summaries,
        "run_sha256s": [raw[key]["run_sha256"] for key in sorted(raw)],
        "runtime_failures": sum(run["runtime_failures"] for run in raw.values()),
        "unit": "PAIRED_SEARCH_LINEAGE_NOT_CANDIDATE_OR_TRAINING_REPLICA",
        "galaxy2_advance_allowed": False,
        "confirmatory_claims_allowed": False,
        "gate_s_internal_pass": False,
        "gate_s_external_pass": False,
        "gate_u_pass": False,
        "memory_safety_inferred_from_stationary_metrics": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.campaign, read_config(args.config))
    save_json(args.output, result, exclusive=True)
    print(json.dumps({k: v for k, v in result.items() if k != "run_sha256s"}))


if __name__ == "__main__":
    main()
