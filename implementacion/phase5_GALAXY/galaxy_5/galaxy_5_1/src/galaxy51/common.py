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
POLICIES = ("ISOLATE", "REPLAY8", "SHORT", "RIDGE", "LEARNED", "FIXED_REPLAY")
REGIMES = ("ISOLATE", "BODY8", "REPLAY8", "REPLAY16")
NAMESPACE = "GALAXY51_CONTROL_20261023_V1"


def seed(*parts):
    return derived_seed(NAMESPACE, *parts)


def settings():
    return dict(
        namespace=NAMESPACE,
        train_contexts=32,
        calibration_contexts=16,
        evaluation_contexts=32,
        workers=12,
        bank_size=512,
        bank_attempts=64000,
        probe_updates=128,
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


def design(split="EVAL"):
    count = {"TRAIN": 32, "CAL": 16, "EVAL": 32}[split] // 2
    return [
        dict(
            id=f"G51_{split}_{layout}_{i:02}",
            layout=layout,
            replica=i,
            order=i % 2,
            split=split,
        )
        for layout in ("SET", "GRID")
        for i in range(count)
    ]


def verify():
    r = load_json(ART / "freeze.json")
    if r["settings"] != settings():
        raise ValueError("settings changed after freeze")
    for p, h in r["files"].items():
        if file_sha256(Path(p)) != h:
            raise ValueError("frozen file changed: " + p)
    return r
