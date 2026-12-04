"""Copy training caches into a new revision; never rewrite the original evidence."""

from __future__ import annotations

import argparse
import json
import subprocess
import tarfile
from pathlib import Path

from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from neurodev_galaxy2.provenance import file_sha256, package_source_sha256
from neurodev_galaxy2.revision13 import freeze, read_config, validate_run


def prepare(original, destination, old_config, new_config):
    original, destination = original.resolve(), destination.resolve()
    if original == destination or original in destination.parents or destination in original.parents:
        raise ValueError("recovery must use a distinct sibling campaign")
    old, new = read_config(old_config), read_config(new_config)
    metadata = new["numerical_recovery"]
    unchanged = {k: v for k, v in new.items() if k != "numerical_recovery"}
    if unchanged != old or metadata["original_config_sha256"] != canonical_sha256(old):
        raise ValueError("recovery changed seeds, matrix, training or analysis")
    snapshot = load_json(original / "source_freeze.json")
    if snapshot["source_sha256"] != metadata["original_source_sha256"]:
        raise ValueError("unexpected original source")
    if destination.exists():
        raise FileExistsError("refusing to overwrite an existing recovery campaign")
    with worker_lock(original / ".pipeline.lock"), worker_lock(original / ".campaign.lock"):
        rows = []
        for path in sorted((original / "runs").glob("*/run.json")):
            run = validate_run(path, protocol=old)
            if run["galaxy2_source_tree_sha256"] != snapshot["source_sha256"]:
                raise ValueError("mixed original source")
            rows.append({"lineage": path.parent.name, "run_sha256": run["run_sha256"],
                         "file_sha256": file_sha256(path)})
        destination.mkdir()
        save_json(destination / "recovery_origin.json", {
            "schema": "phase5-galaxy2-r13-p1-cache-recovery-v1",
            "original": str(original), "original_source_sha256": snapshot["source_sha256"],
            "old_config_sha256": canonical_sha256(old), "new_config_sha256": canonical_sha256(new),
            "completed_original_runs": rows,
            "new_revision_replays_selection_and_atlas": True,
            "old_and_replayed_results_are_not_independent_replicates": True,
        }, exclusive=True)
        for old_run in sorted((original / "runs").iterdir()):
            cache = old_run / "cache"
            if not cache.is_dir():
                continue
            target = destination / "runs" / old_run.name
            target.mkdir(parents=True)
            # Independent copies (or filesystem copy-on-write), never shared
            # mutable hard links. A resumed checkpoint cannot change the origin.
            subprocess.run(["cp", "-a", "--reflink=auto", str(cache), str(target / "cache")],
                           check=True)
            print(json.dumps({"copied_cache": old_run.name}), flush=True)
        save_json(destination / "cache_import_complete.json", {
            "original_completed": len(rows), "original_preserved": True,
            "source_and_atlas_replay_required": True,
        }, exclusive=True)


def audit(original, destination, config_path, require_all=False):
    protocol = read_config(config_path)
    origin = load_json(destination / "recovery_origin.json")
    compared, pending = [], []
    # Compare scientific decisions/results, not new provenance hashes or added
    # failure diagnostics. Every candidate, promotion and selected champion counts.
    fields = ("config", "candidates", "medium_promotions", "long_promotions",
              "static_control_champion_sha256", "arena_manifests", "attempted_proposals")
    for row in origin["completed_original_runs"]:
        old_path = original / "runs" / row["lineage"] / "run.json"
        if file_sha256(old_path) != row["file_sha256"]:
            raise ValueError(f"original evidence changed: {old_path}")
        path = destination / "runs" / row["lineage"] / "run.json"
        if not path.exists():
            pending.append(row["lineage"])
            continue
        new = validate_run(path, protocol=protocol)
        old = json.loads(old_path.read_text())
        if any(new[field] != old[field] for field in fields):
            raise ValueError(f"replayed scientific result differs: {path}")
        compared.append(row["lineage"])
    if require_all and pending:
        raise ValueError(f"replay still pending: {len(pending)}")
    return {"compared": len(compared), "pending": len(pending),
            "identical_scientific_results": True, "original_evidence_unchanged": True}


def freeze_recovery(destination, config_path):
    project = Path(__file__).resolve().parents[1]
    load_json(destination / "cache_import_complete.json")
    protocol = read_config(config_path)
    freeze(config_path, destination / "source_freeze.json")
    paths = [project / "tools" / name for name in (
        "analyze_discovery.py", "campaign_control.py", "discovery_pipeline.py",
        "postfreeze_contexts.py", "state_ablation.py", "prepare_numerical_recovery.py",
    )] + [project / "docs" / name for name in (
        "R1_3_DISCOVERY_PROTOCOL.md", "R1_3_P1_NUMERICAL_RECOVERY.md",
    )]
    save_json(destination / "analysis_freeze.json", {
        "schema": "phase5-galaxy2-analysis-freeze-v1",
        "config_sha256": canonical_sha256(protocol),
        "source_sha256": package_source_sha256(),
        "files": {str(p.relative_to(project)): file_sha256(p) for p in paths},
    }, exclusive=True)
    source = load_json(destination / "source_freeze.json")
    analysis = load_json(destination / "analysis_freeze.json")
    archive = destination / "frozen_source.tar.gz"
    with tarfile.open(archive, "x:gz") as handle:
        for relative in sorted(set(source["files"]) | set(analysis["files"])):
            handle.add(project / relative, arcname=relative, recursive=False)
    save_json(destination / "source_archive_manifest.json", {
        "archive": str(archive), "sha256": file_sha256(archive),
        "source_sha256": package_source_sha256(), "includes_sealed_human_templates": False,
    }, exclusive=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "audit", "freeze"))
    parser.add_argument("--original", type=Path)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--old-config", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--require-all", action="store_true")
    args = parser.parse_args()
    if args.mode != "freeze" and args.original is None:
        parser.error("prepare and audit require --original")
    if args.mode == "freeze":
        freeze_recovery(args.destination, args.config)
    elif args.mode == "prepare":
        if args.old_config is None:
            parser.error("prepare requires --old-config")
        prepare(args.original, args.destination, args.old_config, args.config)
    else:
        print(json.dumps(audit(args.original, args.destination, args.config, args.require_all)))


if __name__ == "__main__":
    main()
