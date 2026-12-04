"""Frozen sampling, development calibration, and independent contextual evidence."""

from __future__ import annotations

import copy
import random
from pathlib import Path

import torch

from neurodev_galaxy2.atlas import AtlasStore
from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_galaxy2.durability import derived_seed, load_json, save_json, worker_lock
from neurodev_galaxy2.provenance import file_sha256, package_source_sha256
from neurodev_galaxy2.revision13 import validate_run
from neurodev_galaxy2.twins import TwinBranch

from .core import (
    ActiveStatic,
    CarrierModel,
    accuracy,
    control_profiles,
    damage_readout,
    fit,
    load_head,
    panels,
    state_diagnostic,
    verified_from,
    verify_neutral,
)


def root():
    return Path(__file__).resolve().parents[3]


def prepare(settings, output):
    """No optimization or result-dependent sample expansion occurs here."""
    original = root() / settings["source_campaign"]
    old_snapshot = load_json(original / "source_freeze.json")
    for name in ("source_freeze.json", "analysis_freeze.json"):
        for relative, digest in load_json(original / name)["files"].items():
            if file_sha256(root() / relative) != digest:
                raise ValueError(f"frozen R1.3 input changed: {relative}")
    if old_snapshot["source_sha256"] != package_source_sha256():
        raise ValueError("legacy package changed")
    rows, inventory, sources = [], [], {}
    for path in sorted((original / "runs").glob("*/run.json")):
        run = validate_run(path)
        sources[str(path.relative_to(root()))] = file_sha256(path)
        champion = run["static_control_champion_sha256"]
        cfg = run["config"]
        promoted = {p["canonical_sha256"] for p in run["medium_promotions"]}
        pool = sorted(
            c["canonical_program_sha256"]
            for c in run["candidates"]
            if c["canonical_program_sha256"] not in promoted
            and c["canonical_program_sha256"] != champion
        )
        if not pool:
            raise ValueError("no rejected short candidate; never replace with a favorable one")
        index = random.Random(
            derived_seed(settings["namespace"], path.parent.name, "nonchampion")
        ).randrange(len(pool))
        chosen = [
            ("CHAMPION", champion, 1.0),
            ("UNIFORM_SHORT_NONCHAMPION", pool[index], 1 / len(pool)),
        ]
        wanted = {champion} | ({pool[index]} if cfg["method"] in settings["methods"] else set())
        genomes = {}
        for event in AtlasStore(path.parent / "atlas").read_events():
            sha = event.payload.get("canonical_program_sha256")
            if event.kind == "PROPOSAL" and event.payload.get("accepted") and sha in wanted:
                genomes[sha] = event.payload["genome"]
        verified = verified_from({"genome": genomes[champion], "program_sha256": champion})
        profile = control_profiles(verified)
        old = next(c for c in run["candidates"] if c["canonical_program_sha256"] == champion)
        inventory.append(
            {
                "lineage": path.parent.name,
                "method": cfg["method"],
                "program_sha256": champion,
                "target_parameters": verified.cost.resident_parameters,
                "target_macs": verified.cost.forward_macs_per_example,
                "old_parameter_match": old["static_controls"]["parameter_matched"] is not None,
                "old_mac_match": old["static_controls"]["compute_matched"] is not None,
                "new_controls": {
                    label: ActiveStatic(p, 0).profile() for label, p in profile.items()
                },
            }
        )
        if cfg["method"] not in settings["methods"]:
            continue
        for selection, sha, propensity in chosen:
            rows.append(
                {
                    "lineage": path.parent.name,
                    "method": cfg["method"],
                    "mechanism": cfg["mechanism"],
                    "source_seed": cfg["seed"],
                    "source_run_sha256": run["run_sha256"],
                    "program_sha256": sha,
                    "genome": genomes[sha],
                    "selection": selection,
                    "sampling_propensity": propensity,
                    "sampling_pool_size": 1 if selection == "CHAMPION" else len(pool),
                    "new_outcomes_used_for_selection": False,
                }
            )
    if len(inventory) != 288 or len(rows) != 288:
        raise ValueError("unexpected source matrix")
    save_json(
        output / "catalog.json",
        {
            "settings_sha256": canonical_sha256(settings),
            "source_run_files": sources,
            "inventory": inventory,
            "programs": rows,
            "source_search_is_not_replicated": True,
        },
        exclusive=True,
    )
    return len(rows)


def job_seed(settings, source_seed):
    return derived_seed(settings["namespace"], source_seed, "evaluation")


def anchor_key(row, width, insertion):
    return f"{row['mechanism']}_{row['source_seed']}_{width}_{insertion}"


def context_key(row, width, insertion):
    return f"{row['lineage']}__{row['selection']}__{width}_{insertion}"


def initialize_worker():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def calibration_job(job):
    settings, layout, replica, width, insertion, updates, directory, device_name = job
    initialize_worker()
    directory, device = Path(directory), torch.device(device_name)
    seed = derived_seed(settings["calibration_namespace"], layout, replica, "evaluation")
    mechanism = {"SET": "SET_COPY", "GRID": "GRID_LOCAL", "SEQUENCE": "SEQUENCE_LAG"}[layout]
    identity = {
        "settings": canonical_sha256(settings),
        "seed": seed,
        "width": width,
        "insertion": insertion,
        "updates": updates,
        "device": device_name,
    }
    with worker_lock(directory / ".lock"):
        if (directory / "result.json").exists():
            result = load_json(directory / "result.json")
            if result["identity"] != identity:
                raise ValueError("calibration identity mismatch")
            return result
        data = panels(seed, mechanism, settings)
        model = CarrierModel(seed, width, insertion).to(device)
        training = fit(
            model,
            data["a_train"],
            data["a_qual"],
            updates,
            seed,
            "pretrain_A",
            settings,
            directory,
            device,
        )
        before = accuracy(model, data["a_qual"], device)
        lesions = []
        for fraction in settings["lesion_fraction_grid"]:
            damaged, mask = damage_readout(model, fraction, seed)
            after = accuracy(damaged, data["a_qual"], device)
            lesions.append(
                {"fraction": fraction, "accuracy": after, "drop": before - after, "mask": mask}
            )
        result = {
            "identity": identity,
            "mastery_accuracy": before,
            "training": training,
            "lesions": lesions,
            "held_out_main_evaluation_used": False,
        }
        save_json(directory / "result.json", result, exclusive=True)
        return result


def resolve_calibration(settings, results):
    expected = len(settings["receivers"]) * settings["calibration_replicates"] * 3
    qualified = []
    for updates in settings["pretrain_grid"]:
        group = [r for r in results if r["identity"]["updates"] == updates]
        if len(group) != expected:
            raise ValueError("incomplete calibration, do not choose a budget")
        mastery = (
            sum(r["mastery_accuracy"] >= settings["anchor_mastery_accuracy"] for r in group)
            / expected
        )
        for fraction in settings["lesion_fraction_grid"]:
            good = 0
            for r in group:
                lesion = next(v for v in r["lesions"] if v["fraction"] == fraction)
                good += (
                    r["mastery_accuracy"] >= settings["anchor_mastery_accuracy"]
                    and lesion["drop"] >= settings["minimum_lesion_drop"]
                    and lesion["accuracy"] >= settings["minimum_damaged_accuracy"]
                )
            qualified.append(
                {
                    "updates": updates,
                    "fraction": fraction,
                    "mastery_fraction": mastery,
                    "qualified_damage_fraction": good / expected,
                }
            )
    eligible = [
        r
        for r in qualified
        if min(r["mastery_fraction"], r["qualified_damage_fraction"])
        >= settings["calibration_required_fraction"]
    ]
    if not eligible:
        return {"status": "CALIBRATION_FAILED_DO_NOT_RUN_MAIN", "grid": qualified}
    chosen = eligible[0]  # fixed smallest update budget, then smallest lesion fraction
    return {
        "status": "CALIBRATED",
        "grid": qualified,
        "pretrain_updates": chosen["updates"],
        "lesion_fraction": chosen["fraction"],
        "selection_not_based_on_candidate_efficacy": True,
    }


def parent_job(job):
    settings, resolved, row, width, insertion, output_name, device_name = job
    initialize_worker()
    output, device = Path(output_name), torch.device(device_name)
    directory = output / "parents" / anchor_key(row, width, insertion)
    seed = job_seed(settings, row["source_seed"])
    identity = {
        "seed": seed,
        "width": width,
        "insertion": insertion,
        "mechanism": row["mechanism"],
        "settings_sha256": canonical_sha256(settings),
        "resolved": resolved,
        "device": device_name,
    }
    with worker_lock(directory / ".lock"):
        if (directory / "result.json").exists():
            result = load_json(directory / "result.json")
            if result["identity"] != identity:
                raise ValueError("parent identity changed")
            return result
        data = panels(seed, row["mechanism"], settings)
        model = CarrierModel(seed, width, insertion).to(device)
        training = fit(
            model,
            data["a_train"],
            data["a_qual"],
            resolved["pretrain_updates"],
            seed,
            "pretrain_A",
            settings,
            directory,
            device,
        )
        before = accuracy(model, data["a_qual"], device)
        damaged, mask = damage_readout(model, resolved["lesion_fraction"], seed)
        after = accuracy(damaged, data["a_qual"], device)
        result = {
            "identity": identity,
            "training": training,
            "mastery_accuracy": before,
            "mastered": before >= settings["anchor_mastery_accuracy"],
            "anchor_eval_before": accuracy(model, data["a_eval"], device),
            "damage_qualification_accuracy": after,
            "damage_qualification_drop": before - after,
            "damage_eval_before": accuracy(damaged, data["a_eval"], device),
            "lesion": mask,
            "damage_informative": before >= settings["anchor_mastery_accuracy"]
            and before - after >= settings["minimum_lesion_drop"]
            and after >= settings["minimum_damaged_accuracy"],
            "panels": {k: v.manifest() for k, v in data.items()},
        }
        save_json(directory / "result.json", result, exclusive=True)
        return result


def evaluate_arm(model, parent, data, seed, settings, resolved, directory, device):
    verify_neutral(model, parent, data["b_qual"], device)
    acquisition = fit(
        model,
        data["b_train"],
        data["b_qual"],
        settings["adaptation_updates"],
        seed,
        "acquire_B",
        settings,
        directory,
        device,
    )
    result = {
        "acquisition": acquisition,
        "frozen_B": accuracy(model, data["b_eval"], device),
        "retained_A": accuracy(model, data["a_eval"], device),
        "state": state_diagnostic(
            model, data["b_eval"], seed, settings["state_permutations"], device
        ),
    }
    result["return_A"] = fit(
        copy.deepcopy(model),
        data["a_return"],
        data["a_eval"],
        settings["return_updates"],
        seed,
        "return_A",
        settings,
        directory,
        device,
    )
    # Clean repair arm: same previously mastered A, same damage BEFORE B, no A->B confound.
    repair = copy.deepcopy(model)
    repair.head.load_state_dict(parent.head.state_dict())
    repair.active_gain.data.zero_()
    if repair.block is not None:
        # Candidate and controls start from their ORIGINAL initialization, not B-trained weights.
        # The caller supplies the pristine block as a registered-independent snapshot.
        repair.block.load_state_dict(model._initial_block, strict=True)
    repair, mask = damage_readout(repair, resolved["lesion_fraction"], seed)
    damaged_parent, _ = damage_readout(parent, resolved["lesion_fraction"], seed)
    verify_neutral(repair, damaged_parent, data["a_qual"], device)
    result["repair_A"] = fit(
        repair,
        data["a_return"],
        data["a_eval"],
        settings["lesion_repair_updates"],
        seed,
        "repair_A",
        settings,
        directory,
        device,
    )
    result["repair_intervention"] = (
        "INSERT_FRESH_STRUCTURE_IN_DAMAGED_MASTERED_PARENT_NOT_REGENERATION"
    )
    result["repair_mask"] = mask
    return result


def reference_job(job):
    settings, resolved, row, width, insertion, output_name, device_name = job
    initialize_worker()
    output, device = Path(output_name), torch.device(device_name)
    directory = output / "references" / anchor_key(row, width, insertion)
    parent_dir = output / "parents" / anchor_key(row, width, insertion)
    seed = job_seed(settings, row["source_seed"])
    parent_result = load_json(parent_dir / "result.json")
    with worker_lock(directory / ".lock"):
        if (directory / "result.json").exists():
            return load_json(directory / "result.json")
        data = panels(seed, row["mechanism"], settings)
        parent = load_head(
            CarrierModel(seed, width, insertion).to(device), parent_dir, "pretrain_A", device
        )
        model = copy.deepcopy(parent)
        result = evaluate_arm(model, parent, data, seed, settings, resolved, directory, device)
        if result["state"] is not None:
            assert (
                result["state"]["natural_minus_permuted"]
                == result["state"]["natural_minus_reset"]
                == 0
            )
        fresh = CarrierModel(seed, width, insertion).to(device)
        result["scratch_A"] = fit(
            fresh,
            data["a_return"],
            data["a_eval"],
            settings["return_updates"],
            seed,
            "scratch_A",
            settings,
            directory,
            device,
        )
        result["parent_result_sha256"] = canonical_sha256(parent_result)
        save_json(directory / "result.json", result, exclusive=True)
        return result


def context_job(job):
    settings, resolved, row, width, insertion, output_name, device_name = job
    initialize_worker()
    output, device = Path(output_name), torch.device(device_name)
    directory = output / "contexts" / context_key(row, width, insertion)
    parent_dir = output / "parents" / anchor_key(row, width, insertion)
    reference = load_json(output / "references" / anchor_key(row, width, insertion) / "result.json")
    parent_result = load_json(parent_dir / "result.json")
    seed = job_seed(settings, row["source_seed"])
    identity = {
        "source": row,
        "width": width,
        "insertion": insertion,
        "seed": seed,
        "settings": canonical_sha256(settings),
        "resolved": resolved,
        "device": device_name,
        "parent": canonical_sha256(parent_result),
        "reference": canonical_sha256(reference),
    }
    with worker_lock(directory / ".lock"):
        if (directory / "result.json").exists():
            result = load_json(directory / "result.json")
            if result["identity"] != identity:
                raise ValueError("context identity changed")
            return result
        data = panels(seed, row["mechanism"], settings)
        parent = load_head(
            CarrierModel(seed, width, insertion).to(device), parent_dir, "pretrain_A", device
        )
        verified = verified_from(row)
        profiles = control_profiles(verified)
        arms, failures, static_cache = {"NOOP": reference}, {}, {}
        for label, count in [("CANDIDATE", None), *profiles.items()]:
            arm_dir = directory / label
            if label != "CANDIDATE" and count in static_cache:
                arms[label] = {**static_cache[count], "same_control_as": "PARAMETER_STATIC"}
                continue
            if (arm_dir / "result.json").exists():
                saved = load_json(arm_dir / "result.json")
                if saved["status"] == "NUMERICAL_REJECTION":
                    failures[label] = saved
                    continue
                arms[label] = saved["metrics"]
                if label != "CANDIDATE":
                    static_cache[count] = arms[label]
                continue
            model = CarrierModel(
                seed,
                width,
                insertion,
                verified=verified if label == "CANDIDATE" else None,
                static_parameters=count,
            ).to(device)
            model.head.load_state_dict(parent.head.state_dict())
            model.branch = TwinBranch.CANDIDATE
            model._initial_block = copy.deepcopy(model.block.state_dict())
            try:
                metrics = evaluate_arm(
                    model, parent, data, seed, settings, resolved, arm_dir, device
                )
                if label == "CANDIDATE":
                    fresh = CarrierModel(seed, width, insertion, verified=verified).to(device)
                    fresh.branch = TwinBranch.CANDIDATE
                    metrics["scratch_A"] = fit(
                        fresh,
                        data["a_return"],
                        data["a_eval"],
                        settings["return_updates"],
                        seed,
                        "scratch_A",
                        settings,
                        arm_dir,
                        device,
                    )
                else:
                    metrics["resource_profile"] = model.block.profile()
                    static_cache[count] = metrics
                arms[label] = metrics
                save_json(
                    arm_dir / "result.json",
                    {"status": "COMPLETE", "metrics": metrics},
                    exclusive=True,
                )
            except FloatingPointError as error:
                if label != "CANDIDATE":
                    raise  # A broken control is not evidence for a candidate.
                failure = {
                    "status": "NUMERICAL_REJECTION",
                    "branch": label,
                    "reason": str(error),
                    "replaced": False,
                    "program_sha256": row["program_sha256"],
                }
                save_json(arm_dir / "result.json", failure, exclusive=True)
                failures[label] = failure
        effects = {}
        if "CANDIDATE" in arms:
            c = arms["CANDIDATE"]
            for label in ("NOOP", "PARAMETER_STATIC", "MAC_STATIC"):
                ref = arms[label]
                effects[label] = {
                    "B_delta": c["frozen_B"] - ref["frozen_B"],
                    "retention_delta": c["retained_A"] - ref["retained_A"],
                    "return_auc_delta": c["return_A"]["auc"] - ref["return_A"]["auc"],
                    "repair_auc_delta": c["repair_A"]["auc"] - ref["repair_A"]["auc"],
                }
            effects["candidate_history_vs_scratch"] = c["return_A"]["auc"] - c["scratch_A"]["auc"]
            effects["noop_history_vs_scratch"] = (
                reference["return_A"]["auc"] - reference["scratch_A"]["auc"]
            )
        result = {
            "schema": "galaxy2-r14-context-v1",
            "identity": identity,
            "arms": arms,
            "failures": failures,
            "effects": effects,
            "resources": {
                "host_parameters": sum(p.numel() for p in parent.head.parameters()),
                "shared_gate_parameters": 1,
                "candidate": {
                    "active_parameters": verified.cost.resident_parameters,
                    "logical_forward_macs": verified.cost.forward_macs_per_example,
                    "state_bytes_per_example": verified.cost.persistent_state_bytes_per_example,
                },
                "controls": {
                    label: ActiveStatic(count, 0).profile() for label, count in profiles.items()
                },
                "cost_axes_are_not_total_runtime": True,
            },
            "parent": parent_result,
            "status": "COMPLETE_WITH_REJECTION" if failures else "COMPLETE",
            "mastered_anchor": parent_result["mastered"],
            "informative_lesion": parent_result["damage_informative"],
            "galaxy2_advance_allowed": False,
            "confirmatory_claims_allowed": False,
        }
        save_json(directory / "result.json", result, exclusive=True)
        return result
