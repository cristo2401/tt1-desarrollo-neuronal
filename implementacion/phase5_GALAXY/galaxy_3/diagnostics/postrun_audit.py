"""Post-run integrity and descriptive comparisons; cannot alter the frozen primary test."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256

from galaxy3.common import ART, assert_freeze, initialize, parent_key, put, query_key
from galaxy3.selection import interval
from galaxy3.trials import labels


def main():
    initialize()
    assert_freeze("implementation")
    assert_freeze("reserved")
    predictions = load_json(ART / "reserved/predictions.json")["rows"]
    choices = load_json(ART / "reserved/choices.json")["choices"]
    policies = load_json(ART / "reserved/selected_outcomes.json")["policies"]
    grouped = {parent_key(p["query"]): p["query"] for p in predictions}
    assert len(choices) == 96 * 6 and all(len(c["revealed"]) <= 2 for c in choices)
    assert all(c["chosen"] is None or c["chosen"] in c["revealed"] for c in choices)
    selected = {k: {r["group"]: r for r in v} for k, v in policies.items()}
    comparisons = {}
    for comparator in ("baseline", "uniform", "resources", "noop"):
        cells = defaultdict(lambda: defaultdict(list))
        for group, q in grouped.items():
            difference = (
                selected["learned"][group]["B_delta"] - selected[comparator][group]["B_delta"]
            )
            cells[q["mechanism"]][q["replica"]].append(difference)
        comparisons[comparator] = interval(
            {m: [float(np.mean(v[s])) for s in range(4)] for m, v in cells.items()}
        )
    parents = [load_json(p) for p in (ART / "reserved/parents").glob("*/result.json")]
    panels = {
        role: {r["panels"][role]["dataset_sha256"] for r in parents}
        for role in parents[0]["panels"]
    }
    assert all(len(v) == 48 for v in panels.values())
    assert len(set.union(*panels.values())) == sum(len(v) for v in panels.values())
    scores, static, state = defaultdict(list), defaultdict(list), []
    for p in predictions:
        r = load_json(ART / "reserved/contexts" / query_key(p["query"]) / "result.json")
        effects = labels(r)
        for k, value in enumerate(effects):
            if value is not None:
                scores[k].append(value)
        if "CANDIDATE" in r["arms"]:
            c = r["arms"]["CANDIDATE"]
            for comparator in ("NOOP", "PARAMETER_STATIC", "MAC_STATIC"):
                static[comparator].append(c["outer"]["B"] - r["arms"][comparator]["outer"]["B"])
            if c["state"] is not None:
                state.append(c["state"]["natural_minus_permuted"])
    seal_time = (ART / "reserved/prediction_seal.json").stat().st_mtime_ns
    assert all(
        p.stat().st_mtime_ns > seal_time
        for p in (ART / "reserved/contexts").glob("*/CANDIDATE/acquire_B.json")
    )
    result = {
        "scope": "POSTRUN_AUDIT_AND_UNADJUSTED_SECONDARY_COMPARISONS",
        "primary_unchanged": True,
        "paired_selection_comparisons": comparisons,
        "unique_reserved_data_panels_per_role": {k: len(v) for k, v in panels.items()},
        "role_panel_sets_disjoint": True,
        "prediction_seal_precedes_candidate_adaptation": True,
        "selection_budget_respected": True,
        "ood_candidate_contexts": sum(p["ood"] for p in predictions),
        "candidate_effect_means": {str(k): float(np.mean(v)) for k, v in scores.items()},
        "all_candidate_B_vs_controls_descriptive": {
            k: float(np.mean(v)) for k, v in static.items()
        },
        "episodic_tests": len(state),
        "episodic_positive": sum(v > 0 for v in state),
        "episodic_negative": sum(v < 0 for v in state),
        "episodic_zero": sum(v == 0 for v in state),
        "audit_code_sha256": file_sha256(Path(__file__)),
    }
    print(put(ART / "diagnostics/postrun_audit.json", result))


if __name__ == "__main__":
    main()
