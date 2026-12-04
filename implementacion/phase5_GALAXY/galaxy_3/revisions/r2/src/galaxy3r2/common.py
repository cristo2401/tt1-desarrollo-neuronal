from pathlib import Path

from galaxy3r1.common import assert_freeze as check_r1
from galaxy3r1.common import settings as settings_r1
from neurodev_galaxy2.durability import derived_seed, load_json
from neurodev_galaxy2.provenance import file_sha256

from galaxy3.common import initialize, put

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
R1 = ROOT.parent / "r1"
__all__ = ["initialize", "put"]


def settings():
    return {
        **settings_r1(),
        "namespace": "GALAXY3_R2_PILOT_20261015",
        "perturbation_std": 0.1,
        "families_per_layout": 4,
        "programs_per_family": 4,
        "data_replicates_per_family": 2,
        "initialization_replicates": 2,
        "bootstrap_seed": 310181026,
    }


def seeds(q):
    base = (settings()["namespace"], q["mechanism"], q["replica"])
    return {
        "data": derived_seed(*base, "data"),
        **{k: derived_seed(*base, q["init"], k) for k in ("host", "piece", "schedule")},
    }


def parent_key(q):
    return (
        f"{q['mechanism']}_{q['replica']}_{q['init']}_{q['width']}_{q['insertion']}_{q['regime']}"
    )


def query_key(q):
    return parent_key(q) + "__" + q["program_sha256"][:20]


def freeze():
    check_r1("reserved")
    files = list((ROOT / "src").rglob("*.py")) + list((ROOT / "tests").rglob("*.py"))
    files += [ROOT / "PROTOCOL.md", ROOT / "run.sh", ART / "catalog.json"]
    return put(
        ART / "freeze.json",
        {
            "files": {str(p): file_sha256(p) for p in files},
            "settings": settings(),
            "r1_delivery": file_sha256(R1 / "artifacts/delivery_manifest.json"),
            "retention_is_not_a_selection_constraint": True,
            "pilot_only_no_confirmatory_test_or_phase_advance": True,
        },
    )


def verify():
    check_r1("reserved")
    saved = load_json(ART / "freeze.json")
    assert saved["settings"] == settings()
    assert saved["r1_delivery"] == file_sha256(R1 / "artifacts/delivery_manifest.json")
    for path, digest in saved["files"].items():
        if file_sha256(Path(path)) != digest:
            raise ValueError(f"frozen R2 file changed: {path}")
    manifest = ART / "learning/input_manifest.json"
    if manifest.exists():
        for path, digest in load_json(manifest)["files"].items():
            if file_sha256(Path(path)) != digest:
                raise ValueError(f"learning input changed: {path}")
