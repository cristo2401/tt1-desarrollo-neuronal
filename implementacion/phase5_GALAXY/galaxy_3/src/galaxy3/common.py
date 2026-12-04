from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import sklearn
import torch
from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_galaxy2.durability import derived_seed, load_json, save_json
from neurodev_galaxy2.provenance import file_sha256
from neurodev_galaxy2.r2_api import CORE_WHEEL_ACTIVE

ROOT = Path(__file__).resolve().parents[2]
G2 = ROOT.parent / "galaxy_2"
OLD = G2 / "artifacts/r1_4_r2_focal"
SOURCE = G2 / "artifacts/r1_3_discovery_p1"
ART = ROOT / "artifacts/v1"
TARGETS = (
    "B_delta",
    "retention_delta",
    "return_auc_delta",
    "repair_auc_delta",
    "natural_minus_permuted",
    "natural_minus_reset",
)


def settings():
    base = json.loads((G2 / "revisions/r1_4_r2/config.json").read_text())
    base.update(
        {
            "namespace": "GALAXY3_V1_20261015",
            "pretrain_updates": 256,
            "lesion_fraction": 0.5,
            "predictor_epochs": 160,
            "minimum_effect": 0.01,
            "damage_tolerance": 0.01,
            "bootstrap_seed": 310151026,
            "bootstrap_replicates": 20000,
            "max_workers": 12,
            "minimum_available_ram_gib": 12,
            "minimum_free_disk_gib": 30,
            "maximum_session_seconds": 7200,
            "minimum_calibration_groups": 8,
            "minimum_accepted_groups": 20,
            "maximum_selected_harm_rate": 0.10,
        }
    )
    return base


def put(path, value):
    """Immutable results; a retry must produce precisely the same payload."""
    path = Path(path)
    if path.exists():
        if load_json(path) != value:
            raise ValueError(f"refusing to overwrite an incompatible result: {path}")
    else:
        save_json(path, value, exclusive=True)
    return value


def initialize():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def seeds(query):
    base = (settings()["namespace"], query["cohort"], query["mechanism"], query["replica"])
    return {role: derived_seed(*base, role) for role in ("data", "host", "piece", "schedule")}


def parent_key(query):
    return f"{query['mechanism']}_{query['replica']}_{query['width']}_{query['insertion']}"


def query_key(query):
    key = f"{parent_key(query)}__{query['program_sha256'][:20]}"
    return key if "repeat" not in query else key + f"__repeat{query['repeat']}"


def verify_predecessors():
    checked = 0
    for folder, name in [
        (SOURCE, "source_freeze.json"),
        (SOURCE, "analysis_freeze.json"),
        (OLD, "freeze.json"),
    ]:
        for relative, digest in load_json(folder / name)["files"].items():
            if file_sha256(G2 / relative) != digest:
                raise ValueError(f"frozen predecessor changed: {relative}")
            checked += 1
    return checked


def freeze(name, extras=()):
    checked = verify_predecessors()
    if not CORE_WHEEL_ACTIVE:
        raise ValueError("certified core-only wheel required")
    inputs_path = ART / "input_manifest.json"
    if not inputs_path.exists():
        inputs = [OLD / n for n in ("catalog.json", "context_atlas.json", "analysis.json")]
        inputs += list((OLD / "parents").glob("*/result.json"))
        inputs += list((OLD / "parents").glob("*/pretrain_A.json"))
        for pointer in list((OLD / "parents").glob("*/pretrain_A.json")):
            inputs.append(pointer.parent / load_json(pointer)["blob"])
        inputs += list((SOURCE / "runs").glob("*/run.json"))
        put(inputs_path, {"files": {str(p): file_sha256(p) for p in sorted(set(inputs))}})
    for path, digest in load_json(inputs_path)["files"].items():
        if file_sha256(Path(path)) != digest:
            raise ValueError(f"source data changed: {path}")
    files = list((ROOT / "src").rglob("*.py")) + list((ROOT / "tests").rglob("*.py"))
    files += [ROOT / "PLAN.md", ROOT / "PROTOCOL.md", ROOT / "pyproject.toml", ROOT / "run.sh"]
    files += [Path(x) for x in extras] + [inputs_path]
    payload = {
        "schema": "galaxy3-freeze-v1",
        "settings": settings(),
        "files": {str(p.relative_to(ROOT)): file_sha256(p) for p in sorted(set(files))},
        "predecessor_file_references_checked": checked,
        "python": sys.version,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "environment": sys.prefix,
        "galaxy2_historical_gate_unchanged": True,
    }
    return put(ART / f"{name}_freeze.json", payload)


def assert_freeze(name):
    record = load_json(ART / f"{name}_freeze.json")
    for relative, digest in record["files"].items():
        if file_sha256(ROOT / relative) != digest:
            raise ValueError(f"source changed after {name} freeze: {relative}")
    if canonical_sha256(record["settings"]) != canonical_sha256(settings()):
        raise ValueError("settings changed")
    verify_predecessors()
    for path, digest in load_json(ART / "input_manifest.json")["files"].items():
        if file_sha256(Path(path)) != digest:
            raise ValueError(f"source data changed: {path}")
