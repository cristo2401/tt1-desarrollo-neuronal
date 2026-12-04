"""Post-run verification only; never imported by the scientific worker."""

import concurrent.futures as cf
from pathlib import Path
import sys
from galaxy51.common import (
    ROOT,
    ART,
    OUT,
    TECH,
    put,
    verify,
    file_sha256,
    design,
    initialize_worker,
)
from galaxy51.factory import structural_group, partition
from neurodev_galaxy2.durability import load_json


def bank_check(path):
    initialize_worker("cpu")
    b = load_json(path)
    groups = set()
    for a in b["bank"]:
        assert partition(a["program"]) == b["query"]["split"]
        assert (
            a["behavior"]["labels_used"] is False
            and a["spatial"]["labels_used"] is False
        )
        groups.add(structural_group(a["program"]))
    assert len(b["bank"]) == 512 and len(b["menu"]) == 5
    return b["query"]["split"], groups, len(b["bank"])


def audit():
    verify()
    seal = load_json(OUT / "decision_seal.json")
    for p, h in seal["files"].items():
        assert file_sha256(Path(p)) == h, p
    latest = previous = 0
    for root in (ART, OUT / "counterfactual"):
        for p in root.rglob("*.json"):
            d = load_json(p)
            if "blob" not in d or "sha256" not in d:
                continue
            assert Path(d["blob"]).name == d["blob"]
            assert file_sha256(p.parent / d["blob"]) == d["sha256"]
            latest += 1
            if d.get("previous"):
                f = p.parent / d["previous"]
                assert f.is_file()
                assert file_sha256(f) == f.stem.rsplit(".", 1)[1]
                previous += 1
    banks = list((ART / "pools").glob("G51_*/*.json"))
    groups = {s: set() for s in ("TRAIN", "CAL", "EVAL")}
    entries = 0
    with cf.ProcessPoolExecutor(max_workers=12) as ex:
        for split, gg, n in ex.map(bank_check, banks):
            groups[split] |= gg
            entries += n
    for a, b in (("TRAIN", "CAL"), ("TRAIN", "EVAL"), ("CAL", "EVAL")):
        assert not groups[a] & groups[b]
    old = load_json(TECH / "freeze_r0.json")
    assert (
        file_sha256(TECH / "r0_control.py.txt")
        == old["files"][str(ROOT / "src/galaxy51/control.py")]
    )
    intermediate = load_json(TECH / "freeze_r1.json")
    assert (
        file_sha256(TECH / "r1_worker.py.txt")
        == intermediate["files"][str(ROOT / "src/galaxy51/worker.py")]
    )
    for p, h in load_json(TECH / "spawn_validation.json")["collection_hashes"].items():
        assert file_sha256(Path(p)) == h
    result = dict(
        decision_files_verified=len(seal["files"]),
        latest_checkpoints_verified=latest,
        previous_generations_verified=previous,
        bank_entries=entries,
        structural_groups={s: len(g) for s, g in groups.items()},
        structural_split_disjoint=True,
        amendment_original_preserved=True,
        unchanged=True,
    )
    put(OUT / "durability.json", result)
    print(result)


def delivery():
    assert (OUT / "summary.json").exists() and (OUT / "durability.json").exists()
    assert (ROOT / "RESULTS.md").exists() and (TECH / "historical_after.json").exists()
    target = OUT / "delivery_manifest.json"
    paths = [
        p
        for p in sorted(ROOT.rglob("*"))
        if p.is_file()
        and p != target
        and "__pycache__" not in p.parts
        and ".pytest_cache" not in p.parts
    ]
    manifest = dict(
        files={str(p): file_sha256(p) for p in paths},
        file_count=len(paths),
        bytes=sum(p.stat().st_size for p in paths),
    )
    put(target, manifest)
    print({k: v for k, v in manifest.items() if k != "files"})


if __name__ == "__main__":
    delivery() if len(sys.argv) > 1 and sys.argv[1] == "delivery" else audit()
