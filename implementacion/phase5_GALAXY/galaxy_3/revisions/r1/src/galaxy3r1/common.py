from pathlib import Path

from neurodev_galaxy2.durability import derived_seed, load_json
from neurodev_galaxy2.provenance import file_sha256

from galaxy3.common import ART as V1
from galaxy3.common import assert_freeze as check_v1
from galaxy3.common import initialize, parent_key, put, query_key
from galaxy3.common import settings as v1_settings

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
__all__ = ["initialize", "parent_key", "put", "query_key"]


def settings():
    return {
        **v1_settings(),
        "namespace": "GALAXY3_R1_20261015",
        "ranker_epochs": 200,
        "bootstrap_seed": 310161026,
        "minimum_decision_effect": 0.005,
    }


def seeds(q):
    base = (settings()["namespace"], q["cohort"], q["mechanism"], q["replica"])
    return {k: derived_seed(*base, k) for k in ("data", "host", "piece", "schedule")}


def verify_sources():
    check_v1("implementation")
    check_v1("reserved")
    for relative, digest in load_json(V1 / "delivery_manifest.json")["files"].items():
        if file_sha256(V1.parent.parent / relative) != digest:
            raise ValueError(f"V1 delivery changed: {relative}")


def freeze(name, extras=()):
    verify_sources()
    files = list((ROOT / "src").rglob("*.py")) + list((ROOT / "tests").rglob("*.py"))
    files += [ROOT / "PROTOCOL.md", ROOT / "run.sh", ART / "catalog.json"] + list(extras)
    return put(
        ART / (name + "_freeze.json"),
        {
            "files": {str(p): file_sha256(p) for p in files},
            "settings": settings(),
            "v1_delivery_sha256": file_sha256(V1 / "delivery_manifest.json"),
        },
    )


def assert_freeze(name):
    verify_sources()
    value = load_json(ART / (name + "_freeze.json"))
    assert value["settings"] == settings()
    for path, digest in value["files"].items():
        if file_sha256(Path(path)) != digest:
            raise ValueError(f"R1 frozen file changed: {path}")
    manifest = ART / "learning/input_manifest.json"
    if manifest.exists():
        for path, digest in load_json(manifest)["files"].items():
            if file_sha256(Path(path)) != digest:
                raise ValueError(f"learning input changed: {path}")
