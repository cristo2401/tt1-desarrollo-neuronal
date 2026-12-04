"""Prospective contextual extension of a complete fixed discovery matrix."""

from __future__ import annotations

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from neurodev_galaxy2.atlas import AtlasStore
from neurodev_galaxy2.context_probe import ContextConfig
from neurodev_galaxy2.durability import derived_seed, save_json, worker_lock
from neurodev_galaxy2.provenance import file_sha256, package_source_sha256
from neurodev_galaxy2.revision13 import (
    _context_job,
    jobs,
    lineage_config,
    read_config,
    validate_run,
)


def prepare(campaign, protocol, output):
    expected = {
        (m, method, lineage_config(protocol, (m, method, replica)).seed)
        for m, method, replica in jobs(protocol)
    }
    runs = [
        validate_run(path, protocol=protocol)
        for path in sorted((campaign / "runs").glob("*/run.json"))
    ]
    observed = [
        (r["config"]["mechanism"], r["config"]["method"], r["config"]["seed"]) for r in runs
    ]
    if set(observed) != expected or len(observed) != len(expected):
        raise ValueError("context extension requires complete fixed matrix")
    settings = protocol["postfreeze"]
    queue, sources = [], []
    for path in sorted((campaign / "runs").glob("*/run.json")):
        run = validate_run(path, protocol=protocol)
        if run["galaxy2_source_tree_sha256"] != package_source_sha256():
            raise ValueError("scientific source changed before context extension")
        if run["config"]["method"] != "MAP_ELITES":
            continue
        champion = run["static_control_champion_sha256"]
        genome = next(
            e.payload["genome"]
            for e in AtlasStore(path.parent / "atlas").read_events()
            if e.kind == "PROPOSAL"
            and e.payload.get("accepted") is True
            and e.payload.get("canonical_program_sha256") == champion
        )
        sources.append(
            {
                "run_sha256": run["run_sha256"],
                "program_sha256": champion,
                "lineage": path.parent.name,
            }
        )
        for width, insertion in settings["receivers"]:
            config = ContextConfig(
                seed=derived_seed(settings["context_namespace"], run["config"]["seed"]),
                width=width,
                insertion=insertion,
                pretrain_updates=settings["context_pretrain_updates"],
                adaptation_updates=settings["context_adaptation_updates"],
                recovery_updates=settings["context_recovery_updates"],
                examples=settings["context_examples"],
            )
            target = output / path.parent.name / f"{width}_{insertion}"
            queue.append((genome, run["config"]["mechanism"], config.__dict__, str(target), "cpu"))
    if len(queue) != settings["context_pairs"]:
        raise ValueError("context matrix differs from preregistration")
    return queue, sources


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol = read_config(args.config)
    if not 1 <= args.workers <= protocol["max_workers"]:
        raise ValueError("workers outside configured budget")
    queue, sources = prepare(args.campaign, protocol, args.output)
    with worker_lock(args.output / ".campaign.lock"):
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            results = list(pool.map(_context_job, queue))
        save_json(
            args.output / "summary.json",
            {
                "schema": "phase5-galaxy2-r13-discovery-context-summary-v1",
                "analysis_tool_sha256": file_sha256(Path(__file__).resolve()),
                "independent_search_lineages": len(sources),
                "context_pairs": len(results),
                "contexts_are_not_independent_search_replicates": True,
                "sources": sources,
                "results": [{"identity": r["identity"], "effects": r["effects"]} for r in results],
                "galaxy2_advance_allowed": False,
                "confirmatory_claims_allowed": False,
            },
        )
        print(
            f"Context extension complete: {len(results)} pairs nested in {len(sources)} lineages."
        )


if __name__ == "__main__":
    main()
