"""Post-freeze, inference-only state interventions on saved R1.3 champions.

No training, no search feedback, no access to human sealed programs. The unit
of replication remains the search lineage, not checkpoints or episode calls.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from neurodev_galaxy2.arena import ArenaSplit, Mechanism, MechanisticDataset
from neurodev_galaxy2.atlas import AtlasStore
from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_galaxy2.durability import derived_seed, load_checkpoint, load_json, save_json
from neurodev_galaxy2.generation import ProgramGenome
from neurodev_galaxy2.provenance import file_sha256, package_source_sha256
from neurodev_galaxy2.r2_api import verify_program
from neurodev_galaxy2.revision13 import validate_run
from neurodev_galaxy2.twins import TwinBranch, _ProgramClassifier, module_sha256


@torch.inference_mode()
def state_interventions(model, panel, *, permutation_seed, permutations=8):
    if not panel.mechanism.episodic:
        raise ValueError("state ablation requires an episodic panel")
    model.eval()
    before = module_sha256(model)
    tokens, targets, _ = panel.device_tensors(torch.device("cpu"))
    episodes = len(panel) // 2
    tokens = tokens.reshape(episodes, 2, 8, 48)
    targets = targets.reshape(episodes, 2)
    first, state, writes = model(tokens[:, 0], {})
    natural, _, _ = model(tokens[:, 1], state)
    reset, _, _ = model(tokens[:, 1], {})
    generator = torch.Generator().manual_seed(permutation_seed)
    permuted = []
    for _ in range(permutations):
        # Nonzero circular shifts are derangements. Every vector keeps its
        # empirical marginal distribution but comes from another episode.
        shift = int(torch.randint(1, episodes, (), generator=generator))
        swapped = {key: value.roll(shift, dims=0) for key, value in state.items()}
        logits, _, _ = model(tokens[:, 1], swapped)
        permuted.append(float((logits.argmax(-1) == targets[:, 1]).float().mean()))
    accuracy = lambda logits, target: float((logits.argmax(-1) == target).float().mean())
    first_accuracy = accuracy(first, targets[:, 0])
    second_accuracy = accuracy(natural, targets[:, 1])
    reset_accuracy = accuracy(reset, targets[:, 1])
    permutation_accuracy = sum(permuted) / len(permuted)
    if module_sha256(model) != before:
        raise AssertionError("inference ablation mutated trained weights")
    return {
        "first_call_accuracy": first_accuracy,
        "second_call_accuracy": second_accuracy,
        "overall_accuracy": (first_accuracy + second_accuracy) / 2,
        "second_call_reset_accuracy": reset_accuracy,
        "second_call_permuted_accuracy": permutation_accuracy,
        "natural_minus_reset": second_accuracy - reset_accuracy,
        "natural_minus_permuted": second_accuracy - permutation_accuracy,
        "reset_max_logit_change": float((natural - reset).abs().max()),
        "state_slots_returned": len(state),
        "first_call_state_writes": writes,
        "model_sha256_before_and_after": before,
        "permutations": permutations,
        "permutation_replicates_are_not_search_replicates": True,
    }


def matching_key(identity):
    return canonical_sha256(
        {
            key: identity[key]
            for key in ("panels", "schedule", "adaptation_schedule", "config", "device")
        }
    )


def ablate_lineage(path, output, *, namespace, examples=1024):
    run = validate_run(path)
    mechanism = Mechanism(run["config"]["mechanism"])
    if not mechanism.episodic:
        raise ValueError("only episodic lineages may enter this diagnostic")
    if run["galaxy2_source_tree_sha256"] != package_source_sha256():
        raise ValueError("frozen scientific source changed")
    identity = {
        "run_sha256": run["run_sha256"],
        "source_sha256": package_source_sha256(),
        "analysis_sha256": file_sha256(Path(__file__).resolve()),
        "namespace": namespace,
        "examples": examples,
        "selection": "ALL_EPISODIC_LONG_SEARCH_INNER_CHAMPIONS_ALL_METHODS",
    }
    if output.exists():
        result = load_json(output)
        if result["identity"] != identity:
            raise ValueError("state ablation identity mismatch")
        return result
    champion = run["static_control_champion_sha256"]
    genome = next(
        event.payload["genome"]
        for event in AtlasStore(path.parent / "atlas").read_events()
        if event.kind == "PROPOSAL"
        and event.payload.get("accepted") is True
        and event.payload.get("canonical_program_sha256") == champion
    )
    verified = verify_program(ProgramGenome.from_dict(genome).to_program())
    candidates = []
    noops = {}
    for branch_path in sorted((path.parent / "cache/branches").glob("*/result.json")):
        branch = load_json(branch_path)
        branch_identity = branch["identity"]
        if branch_identity["panels"][2] is None:
            continue
        if branch_identity["config"]["updates"] != run["config"]["long_updates"]:
            continue
        key = matching_key(branch_identity)
        if branch_identity["branch"] == "NOOP":
            if key in noops:
                raise ValueError("ambiguous NOOP for one common panel")
            noops[key] = (branch_path, branch)
        elif branch_identity["structure"] == champion:
            candidates.append((branch_path, branch))
    if len(candidates) != run["config"]["long_seeds"]:
        raise ValueError("missing champion locked checkpoints")
    results = []
    for index, (branch_path, branch) in enumerate(candidates):
        noop_path, noop = noops[matching_key(branch["identity"])]
        # The same held-out panel is reused across methods and training seeds;
        # it never enters search, selection or optimization.
        panel_seed = derived_seed(namespace, run["config"]["seed"], "held_out_episodes")
        panel = MechanisticDataset(
            mechanism, ArenaSplit.POSTFREEZE_ECOLOGY, seed=panel_seed, examples=examples
        )
        measurements = {}
        for label, result_path, cached, active_branch in (
            ("candidate", branch_path, branch, TwinBranch.CANDIDATE),
            ("noop", noop_path, noop, TwinBranch.NOOP_RESOURCE_SHAM),
        ):
            model = _ProgramClassifier(verified, seed=0, branch=active_branch)
            checkpoint = load_checkpoint(
                result_path.parent / "training.json", device=torch.device("cpu")
            )
            if checkpoint["update"] != run["config"]["long_updates"]:
                raise ValueError("incomplete training checkpoint")
            active = model if label == "candidate" else model.head
            active.load_state_dict(checkpoint["model"], strict=True)
            if module_sha256(active) != cached["result"]["final_model_sha256"]:
                raise ValueError("checkpoint does not match the published trained model")
            measurements[label] = state_interventions(
                model, panel, permutation_seed=derived_seed(namespace, panel_seed, "shuffle")
            )
        if (
            measurements["noop"]["natural_minus_reset"] != 0
            or measurements["noop"]["natural_minus_permuted"] != 0
        ):
            raise AssertionError("NOOP acquired a state dependence")
        results.append(
            {
                "training_replica_index": index,
                "training_checkpoint_model_sha256": branch["result"]["final_model_sha256"],
                "panel": panel.manifest(),
                **measurements,
                "second_call_candidate_minus_noop": measurements["candidate"][
                    "second_call_accuracy"
                ]
                - measurements["noop"]["second_call_accuracy"],
            }
        )
    keys = ("natural_minus_reset", "natural_minus_permuted", "second_call_accuracy")
    summary = {key: sum(r["candidate"][key] for r in results) / len(results) for key in keys}
    summary["second_call_candidate_minus_noop"] = sum(
        r["second_call_candidate_minus_noop"] for r in results
    ) / len(results)
    result = {
        "schema": "phase5-galaxy2-state-ablation-v1",
        "identity": identity,
        "mechanism": mechanism.value,
        "method": run["config"]["method"],
        "program_sha256": champion,
        "genome": genome,
        "training_replicates": results,
        "lineage_summary": summary,
        "status": "POSTFREEZE_DIAGNOSTIC_NOT_CONFIRMATORY",
        "unit": "SEARCH_LINEAGE",
        "galaxy2_advance_allowed": False,
    }
    save_json(output, result, exclusive=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--namespace", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    for path in sorted((args.campaign / "runs").glob("*/run.json")):
        run = validate_run(path)
        if not Mechanism(run["config"]["mechanism"]).episodic:
            continue
        result = ablate_lineage(
            path, args.output / path.parent.name / "result.json", namespace=args.namespace
        )
        rows.append(
            {
                "lineage": path.parent.name,
                "mechanism": result["mechanism"],
                "method": result["method"],
                **result["lineage_summary"],
            }
        )
    if not rows:
        raise ValueError("no completed episodic lineages")
    summary = {
        "schema": "phase5-galaxy2-state-ablation-summary-v1",
        "lineages": rows,
        "unit": "SEARCH_LINEAGE",
        "namespace": args.namespace,
        "confirmatory_claims_allowed": False,
        "galaxy2_advance_allowed": False,
    }
    save_json(args.output / "summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
