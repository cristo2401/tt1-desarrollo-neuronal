"""Read-only integrity audit and immutable delivery manifest for R1."""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET

import torch
from galaxy35.catalog import parent_key
from galaxy35.experiment import arm_specs
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256

from .catalog import key, queries
from .common import ART, ROOT, put, verify_freeze, verify_predecessor


def audit():
    old = verify_predecessor()
    verify_freeze()
    verify_freeze(ART / "learning/freeze.json")
    verify_freeze(ART / "diagnostics/freeze.json")
    catalog = load_json(ART / "catalog.json")
    blocks = {b["id"]: b for b in catalog["blocks"]}
    rows = queries(catalog)
    total, failed, neutral, noop_hashes = 0, 0, 0, {}
    parent_hashes, qualifications = {}, []
    for q in rows:
        parent_id = parent_key(q)
        if parent_id not in parent_hashes:
            record = load_json(ART / "parents" / parent_id / "result.json")
            parent_hashes[parent_id] = record["training"]["model_sha256"]
            qualifications.append(record["qualification"]["accuracy"])
        feature = load_json(ART / "features" / (key(q) + ".json"))
        if (
            feature["query"] != q
            or feature["features"]["outer_panels_used"]
            or feature["features"]["optimizer_steps"]
        ):
            raise AssertionError("predecision provenance mismatch")
        for name, spec in arm_specs(blocks[q["block"]])[0].items():
            result = load_json(ART / "contexts" / key(q) / name / "result.json")
            if (
                result["query"] != q
                or result["spec"] != spec
                or result["parent_hash"] != parent_hashes[parent_id]
            ):
                raise AssertionError("arm/twin identity mismatch")
            total += 1
            failed += bool(result["failure"])
            neutral += bool(
                result.get("neutrality", {}).get("public_and_output_neutral")
            )
            if not result["failure"]:
                training = result["training"]
                if training["updates"] != 256 or set(training["horizons"]) != {
                    "64",
                    "256",
                }:
                    raise AssertionError("training budget/horizon mismatch")
                if name == "NOOP":
                    noop_hashes[key({**q, "policy": "strict"}) + "/" + q["policy"]] = (
                        training["model_sha256"]
                    )
    for q in rows:
        if q["policy"] == "strict":
            base = key(q)
            if noop_hashes[base + "/strict"] != noop_hashes[base + "/private"]:
                raise AssertionError("NOOP twins are not exact")
    fits = sorted((ART / "learning").glob("*/fold*_seed*/predictions.json"))
    if len(fits) != 45 or total != 22016 or len(parent_hashes) != 96:
        raise AssertionError("incomplete fixed campaign")
    splits = load_json(ART / "learning/splits.json")
    for split in splits["folds"]:
        train_blocks, test_blocks = (
            {q["block"] for q in split[part]} for part in ("train", "test")
        )
        if (
            train_blocks & test_blocks
            or {q["data_replica"] for q in split["train"]} != {0, 1}
            or {q["data_replica"] for q in split["test"]} != {2, 3}
        ):
            raise AssertionError("root or stream leakage")
    return put(
        ART / "integrity_audit.json",
        {
            "predecessor": old,
            "parents": len(parent_hashes),
            "minimum_parent_accuracy": min(qualifications),
            "pools": len(rows),
            "arms": total,
            "failed_arms": failed,
            "neutral_insertions": neutral,
            "NOOP_twins_exact_model_hash": True,
            "fits": len(fits),
            "total_development_fits": 162,
            "reserved_cohort_opened": False,
            "hash_freezes_verified": True,
        },
    )


def release():
    initial_audit = audit()
    correction = ROOT / "numerical_correction"
    verify_freeze(correction / "artifacts/learning/freeze.json")
    verify_freeze(ART / "state_attribution/freeze.json")
    corrected = load_json(correction / "artifacts/learning/results.json")
    if (
        corrected["development_fits_total"] != 207
        or len(
            list(
                (correction / "artifacts/learning").glob(
                    "*/fold*_seed*/predictions.json"
                )
            )
        )
        != 45
    ):
        raise AssertionError("corrective ledger incomplete")
    test_files = [
        ART / name
        for name in (
            "tests_r1.xml",
            "tests_original35.xml",
            "tests_galaxy3_regression.xml",
        )
    ]
    test_files.append(correction / "artifacts/tests_numeric.xml")
    suites = [
        suite
        for path in test_files
        for suite in ET.parse(path).getroot().iter("testsuite")
    ]
    counts = {
        name: sum(int(s.attrib.get(name, 0)) for s in suites)
        for name in ("tests", "failures", "errors", "skipped")
    }
    if counts != {"tests": 244, "failures": 0, "errors": 0, "skipped": 0}:
        raise AssertionError("final test evidence incomplete")
    numeric = load_json(correction / "artifacts/numeric_safety_audit.json")
    invalid = sum(
        r["corrected"]["invalid_candidate_forecasts"]
        for r in numeric["configs"].values()
    )
    put(
        ART / "final_validation.json",
        {
            "test_counts": counts,
            "original_pilot_files_verified": initial_audit["predecessor"]["files"],
            "atlas_arms": initial_audit["arms"],
            "initial_predictor_fits": 45,
            "corrective_predictor_fits": 45,
            "total_development_fits": 207,
            "corrected_invalid_candidate_forecasts": invalid,
            "automatic_deployment_allowed": False,
            "reserved_cohort_opened": False,
            "numerical_safety_sha256": file_sha256(
                correction / "artifacts/numeric_safety_audit.json"
            ),
        },
    )
    paths = list((ROOT / "src").rglob("*.py")) + list((ROOT / "tests").rglob("*.py"))
    paths += list(ROOT.glob("*.md")) + list(ROOT.glob("*.sh"))
    paths += [
        p
        for p in correction.rglob("*")
        if p.is_file()
        and p.suffix in (".py", ".md", ".sh", ".json", ".pt", ".xml")
        and p.name != "learning_status.json"
    ]
    paths += [
        p
        for p in ART.rglob("*")
        if p.is_file()
        and p.suffix in (".json", ".pt", ".xml")
        and p.name
        not in {"delivery_manifest.json", "live_status.json", "learning_status.json"}
    ]
    result = put(
        ART / "delivery_manifest.json",
        {
            "files": {str(p.relative_to(ROOT)): file_sha256(p) for p in sorted(paths)},
            "status": "R1_N1_DEVELOPMENT_COMPLETE_MAIN_RESERVE_CLOSED",
            "environment": sys.prefix,
            "python": sys.version,
            "torch": str(torch.__version__),
            "automatic_deployment_allowed": False,
            "development_fits_total_including_corrective_replays": 207,
        },
    )
    return {"files": len(result["files"]), "status": result["status"]}


def verify_delivery():
    record = load_json(ART / "delivery_manifest.json")
    for name, digest in record["files"].items():
        if file_sha256(ROOT / name) != digest:
            raise ValueError(f"R1 delivery changed: {name}")
    return {"files_verified": len(record["files"]), "predecessor": verify_predecessor()}


if __name__ == "__main__":
    from .costs import run as measure_costs
    from .representation_audit import run as audit_representation

    choices = {
        "audit": audit,
        "release": release,
        "verify": verify_delivery,
        "costs": lambda: measure_costs(load_json(ART / "catalog.json")),
        "representation": audit_representation,
    }
    if len(sys.argv) != 2 or sys.argv[1] not in choices:
        raise SystemExit("usage: audit.sh audit|release|verify|costs")
    print(json.dumps(choices[sys.argv[1]]()))
