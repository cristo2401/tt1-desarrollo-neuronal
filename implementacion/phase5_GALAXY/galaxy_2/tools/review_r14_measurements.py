"""Post-evaluation audit and descriptive diagnostics, without training or gate changes.

This file is deliberately outside the frozen R1.4-R2 implementation. The label
conflict diagnostic was proposed after seeing the main results, not preregistered.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch
from galaxy2_r14.analysis import analyze
from galaxy2_r14.study import anchor_key, job_seed

from neurodev_galaxy2.arena import ArenaSplit, Mechanism, MechanisticDataset
from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_galaxy2.durability import derived_seed, load_json, save_json
from neurodev_galaxy2.provenance import file_sha256


def review(root: Path):
    torch.set_num_threads(1)
    campaign = root / "artifacts/r1_4_r2_focal"
    settings = json.loads((root / "revisions/r1_4_r2/config.json").read_text())
    catalog = load_json(campaign / "catalog.json")
    summary = load_json(campaign / "analysis.json")
    atlas = load_json(campaign / "context_atlas.json")
    # Recompute all preregistered aggregates and check equality with publication.
    assert analyze(campaign, settings) == summary
    frozen_files = 0
    manifests = [
        "artifacts/r1_3_discovery_p1/source_freeze.json",
        "artifacts/r1_3_discovery_p1/analysis_freeze.json",
        "artifacts/r1_4_development/freeze.json",
        "artifacts/r1_4_r2_development/freeze.json",
        "artifacts/r1_4_r2_focal/freeze.json",
    ]
    for name in manifests:
        for relative, digest in load_json(root / name)["files"].items():
            assert file_sha256(root / relative) == digest, relative
            frozen_files += 1
    for relative, digest in catalog["source_run_files"].items():
        assert file_sha256(root / relative) == digest, relative

    groups, raw_counts = defaultdict(list), defaultdict(int)
    for row in atlas["rows"]:
        record = load_json(campaign / "contexts" / row["job"] / "result.json")
        identity = record["identity"]
        key = anchor_key(identity["source"], identity["width"], identity["insertion"])
        parent = load_json(campaign / "parents" / key / "result.json")
        ref = load_json(campaign / "references" / key / "result.json")
        assert canonical_sha256(parent) == identity["parent"]
        assert canonical_sha256(ref) == identity["reference"]
        assert ref["parent_result_sha256"] == identity["parent"]
        assert record["arms"]["NOOP"] == ref
        assert not record["failures"]
        resources = record["resources"]
        assert (
            resources["candidate"]["active_parameters"]
            == resources["controls"]["PARAMETER_STATIC"]["active_parameters"]
        )
        assert (
            resources["candidate"]["logical_forward_macs"]
            == resources["controls"]["MAC_STATIC"]["logical_forward_macs"]
        )
        arms = record["arms"]
        for control in ("PARAMETER_STATIC", "MAC_STATIC"):
            assert arms[control]["resource_profile"] == resources["controls"][control]
            assert resources["controls"][control]["unused_parameters"] == 0
            if arms[control]["state"] is not None:
                assert arms[control]["state"]["natural_minus_reset"] == 0
                assert arms[control]["state"]["natural_minus_permuted"] == 0
        raw_counts["identical_static_controls"] += "same_control_as" in arms["MAC_STATIC"]
        for arm in arms.values():
            assert arm["repair_mask"] == arms["NOOP"]["repair_mask"]
        flat = {
            "initial_A": parent["anchor_eval_before"],
            "damaged_A": parent["damage_eval_before"],
            "candidate_history_vs_scratch": record["effects"]["candidate_history_vs_scratch"],
            "noop_history_vs_scratch": record["effects"]["noop_history_vs_scratch"],
        }
        for label, arm in arms.items():
            flat.update({f"{label}_{k}": arm[k] for k in ("frozen_B", "retained_A")})
            for stage in ("return_A", "repair_A"):
                for metric in ("auc", "endpoint"):
                    flat[f"{label}_{stage}_{metric}"] = arm[stage][metric]
        groups[row["method"], row["selection"]].append((row["lineage"], flat, row))

    descriptions = {}
    for (method, selection), records in groups.items():
        by_lineage = defaultdict(list)
        for lineage, values, _ in records:
            by_lineage[lineage].append(values)
        assert len(by_lineage) == 48 and all(len(v) == 3 for v in by_lineage.values())
        metrics = {
            k: mean(mean(r[k] for r in rows) for rows in by_lineage.values()) for k in records[0][1]
        }
        episodic = [r for _, _, r in records if r["state"] is not None]
        stateful = [r for r in episodic if r["state"]["state_slots"] > 0]
        metrics["memory_descriptive"] = {
            "episodic_contexts": len(episodic),
            "stateful_contexts": len(stateful),
            "stateful_equal_reset_accuracy": sum(
                r["state"]["natural_minus_reset"] == 0 for r in stateful
            ),
            "positive_permuted_effect_contexts": sum(
                r["state"]["natural_minus_permuted"] > 0 for r in episodic
            ),
            "lineages": [
                {
                    "lineage": lineage,
                    "mean_natural_minus_permuted": mean(
                        r["state"]["natural_minus_permuted"] for r in rows
                    ),
                }
                for lineage in sorted({r["lineage"] for r in episodic})
                if (rows := [r for r in episodic if r["lineage"] == lineage])
            ],
            "equality_of_accuracy_is_not_equality_of_logits": True,
        }
        descriptions[f"{method}/{selection}"] = metrics

    # Diagnostic only: evaluate BOTH label rules on the SAME non-episodic B panel.
    # If labels disagree, any single task-blind output must be wrong on one rule.
    # Thus acc_A + acc_B <= 1 + agreement *on this common panel*, not on the two
    # distinct panels used by the main experiment. No model optimization occurs.
    conflicts, seen = [], set()
    for row in catalog["programs"]:
        mechanism, source_seed = row["mechanism"], row["source_seed"]
        if mechanism.endswith("EPISODIC") or (mechanism, source_seed) in seen:
            continue
        seen.add((mechanism, source_seed))
        seed = job_seed(settings, source_seed)
        teacher_rng = torch.Generator().manual_seed(
            derived_seed(derived_seed(seed, "anchor"), "teacher")
        )
        teacher = torch.randn(48, generator=teacher_rng)
        teacher /= teacher.norm()
        panel = MechanisticDataset(
            Mechanism(mechanism),
            ArenaSplit.POSTFREEZE_ECOLOGY,
            seed=derived_seed(seed, "B"),
            examples=settings["evaluation_examples"],
        )
        tokens, targets, _ = panel.device_tensors(torch.device("cpu"))
        labels_A = (tokens.mean(1) @ teacher > 0).long()
        agreement = float((labels_A == targets).double().mean())
        conflicts.append(
            {
                "mechanism": mechanism,
                "source_seed": source_seed,
                "panel_sha256": panel.sha256,
                "examples": len(targets),
                "label_agreement": agreement,
                "task_blind_mean_accuracy_upper_bound_on_common_panel": (1 + agreement) / 2,
            }
        )
    assert len(conflicts) == 36
    return {
        "schema": "galaxy2-r14-postevaluation-review-v1",
        "post_hoc_descriptive_not_preregistered": True,
        "training_performed": False,
        "primary_analysis_recomputed_identically": True,
        "frozen_file_references_verified": frozen_files,
        "original_run_files_verified": len(catalog["source_run_files"]),
        "contexts_with_checked_parents_references_controls_lesions": len(atlas["rows"]),
        "unique_program_hashes": len({r["program_sha256"] for r in atlas["rows"]}),
        "counts": dict(raw_counts),
        "descriptive_groups": descriptions,
        "label_conflict_diagnostic": {
            "panels": conflicts,
            "mean_label_agreement": mean(r["label_agreement"] for r in conflicts),
            "mean_common_panel_upper_bound": mean(
                r["task_blind_mean_accuracy_upper_bound_on_common_panel"] for r in conflicts
            ),
            "not_a_bound_on_reported_separate_A_and_B_panel_accuracies": True,
            "does_not_prove_that_task_cues_would_solve_retention": True,
            "episodic_tasks_excluded": True,
        },
        "source_sha256": {
            name: file_sha256(campaign / name)
            for name in ("analysis.json", "context_atlas.json", "catalog.json", "freeze.json")
        },
        "review_script_sha256": file_sha256(Path(__file__)),
        "gates_changed": False,
    }


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = review(Path(__file__).resolve().parents[1])
    if args.output.exists():
        assert load_json(args.output) == payload, "Refusing to overwrite a changed review"
    else:
        save_json(args.output, payload, exclusive=True)
    print(
        json.dumps(
            {
                k: v
                for k, v in payload.items()
                if k not in {"descriptive_groups", "label_conflict_diagnostic", "source_sha256"}
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
