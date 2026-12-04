from pathlib import Path
from galaxy35.common import put, capture_rng, restore_rng
from galaxy4.common import initialize_worker
from neurodev_galaxy2.durability import derived_seed, load_json
from neurodev_galaxy2.contracts import canonical_sha256 as digest
from neurodev_galaxy2.provenance import file_sha256

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parent.parent
ART, OUT, TECH = (
    ROOT / p for p in ("artifacts", "auditor_artifacts", "technical_artifacts")
)
POLICIES = (
    "DYNAMIC_FREE",
    "DYNAMIC_REPLAY",
    "DYNAMIC_ISOLATE",
    "FIXED_REPLAY",
    "NO_GROW_REPLAY",
)
NAMESPACE = "GALAXY50_PERSISTENT_20261023_V1"


def seed(*parts):
    return derived_seed(NAMESPACE, *parts)


def settings():
    return dict(
        namespace=NAMESPACE,
        contexts_per_family=16,
        workers=12,
        bank_size=512,
        bank_attempts=32000,
        probe_updates=256,
        commit_updates=1024,
        recovery_updates=512,
        replay_units=128,
        max_branches=2,
        max_parameters=9200,
        checkpoint_interval=16,
        learning_rate=0.0007,
        weight_decay=0.00008,
        gradient_clip=3.0,
        batch_size=32,
        max_seconds=7200,
        max_gib=24,
    )


def design():
    return [
        dict(id=f"G50_{layout}_{i:02}", layout=layout, replica=i, order=i % 2)
        for layout in ("SET", "GRID")
        for i in range(16)
    ]


def verify():
    r = load_json(ART / "freeze.json")
    if r["settings"] != settings():
        raise ValueError("settings changed after freeze")
    for p, h in r["files"].items():
        if file_sha256(Path(p)) != h:
            raise ValueError("frozen file changed: " + p)
    return r
