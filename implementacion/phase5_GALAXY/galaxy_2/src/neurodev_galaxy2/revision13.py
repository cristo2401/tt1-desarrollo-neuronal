"""Bounded R1.3 correction pilot, benchmark and validated/resumable orchestration.

Never silently escalates a pilot to a full or confirmatory campaign. Worker
parallelism is numerical multiprocessing, not autonomous research delegation.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import torch

from .arena import ArenaSplit, Mechanism, MechanisticDataset
from .atlas import AtlasStore
from .context_probe import ContextConfig, run_context_probe
from .contracts import SearchMethod, SearchStratum, canonical_sha256
from .durability import derived_seed, load_json, save_json, worker_lock
from .generation import Gene, GeneKind, ProgramGenome
from .provenance import file_sha256, load_dependency_lock, package_source_sha256
from .r2_api import CORE_WHEEL_ACTIVE, Layout, verify_program
from .runner import LineageConfig, run_search_lineage
from .twins import TwinConfig, evaluate_twins


def root():
    return Path(__file__).resolve().parents[2]


def read_config(path):
    value = json.loads(path.read_text())
    if value.get("schema") != "phase5-galaxy2-r13-pilot-config-v1":
        raise ValueError("R1.3 requires its own explicitly bounded protocol")
    if value.get("automatic_full_campaign_after_pilot") is not False:
        raise ValueError("automatic scientific escalation is prohibited")
    return value


def jobs(config):
    return [
        (mechanism, method, replica)
        for replica in range(config["replicates"])
        for mechanism in config["mechanisms"]
        for method in config["methods"]
    ]


def lineage_config(protocol, job):
    mechanism, method, replica = job
    m = Mechanism(mechanism)
    return LineageConfig(
        seed=derived_seed(protocol["seed_namespace"], mechanism, replica),
        method=SearchMethod(method),
        mechanism=m,
        stratum=SearchStratum.CROSS_CALL_STATE if m.episodic else SearchStratum.STATELESS,
        **protocol["funnel"],
        static_control_scope="FROZEN_CHAMPION_ONLY",
        seed_namespace=protocol["seed_namespace"],
    )


def validate_run(path, *, protocol=None):
    value = json.loads(path.read_text())
    unsigned = {k: v for k, v in value.items() if k != "run_sha256"}
    if canonical_sha256(unsigned) != value.get("run_sha256"):
        raise ValueError(f"invalid run hash: {path}")
    if value.get("revision") != "GALAXY.2-R1.3" or value.get("lineage_complete") is not True:
        raise ValueError(f"incomplete or legacy lineage: {path}")
    if protocol is not None and value.get("campaign_config_sha256") != canonical_sha256(protocol):
        raise ValueError(f"run belongs to a different protocol: {path}")
    atlas = AtlasStore(path.parent / "atlas")
    if (
        atlas.snapshot(dependency_lock_sha256=value["dependency_lock_sha256"])
        != value["atlas_snapshot"]
    ):
        raise ValueError(f"atlas integrity mismatch: {path}")
    return value


def freeze(config_path, output):
    protocol = read_config(config_path)
    project = root()
    wheel = project / "vendor/r2_core/neurodev_galaxy1_core-0.2.0-py3-none-any.whl"
    dependency = load_dependency_lock(
        project / "configs/dependency_lock.json", project.parent / "galaxy_1"
    )
    files = sorted(
        list((project / "src/neurodev_galaxy2").glob("*.py"))
        + list((project / "scripts").glob("*.sh"))
        + [config_path.resolve()]
    )
    payload = {
        "schema": "phase5-galaxy2-r13-freeze-v1",
        "revision": "GALAXY.2-R1.3",
        "source_sha256": package_source_sha256(),
        "config_sha256": canonical_sha256(protocol),
        "dependency_sha256": dependency.sha256,
        "wheel_sha256": file_sha256(wheel),
        "files": {str(p.relative_to(project)): file_sha256(p) for p in files},
        "job_count": len(jobs(protocol)),
        "confirmatory_claims_allowed": False,
    }
    save_json(output, payload, exclusive=True)
    return payload


def worker(arguments):
    if not CORE_WHEEL_ACTIVE:
        raise RuntimeError("isolated worker requires the core-only wheel")
    protocol = read_config(arguments.config)
    snapshot = load_json(arguments.snapshot)
    if snapshot["source_sha256"] != package_source_sha256():
        raise ValueError("source changed after pilot freeze")
    if snapshot["config_sha256"] != canonical_sha256(protocol):
        raise ValueError("protocol changed after pilot freeze")
    if file_sha256(Path("/galaxy2/r2_core.whl")) != snapshot["wheel_sha256"]:
        raise ValueError("R2 wheel changed")
    forbidden = [
        name for name in sys.modules if name.startswith(("neurodev_phase", "neurodev_galaxy1."))
    ]
    if forbidden:
        raise RuntimeError(f"forbidden imports: {forbidden}")
    if arguments.job < 0 or arguments.job >= len(jobs(protocol)):
        raise ValueError("job absent from frozen manifest")
    config = lineage_config(protocol, jobs(protocol)[arguments.job])
    started = time.perf_counter()
    run = run_search_lineage(
        config,
        arguments.output,
        dependency_lock_sha256=snapshot["dependency_sha256"],
        device=torch.device(arguments.device),
        campaign_config_sha256=canonical_sha256(protocol),
    )
    print(
        json.dumps(
            {
                "job": arguments.job,
                "complete": run["lineage_complete"],
                "short": run["safe_unique_short"],
                "run_sha256": run["run_sha256"],
                "wall_seconds": time.perf_counter() - started,
            }
        ),
        flush=True,
    )


def _available_ram_gib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    raise RuntimeError("cannot read available RAM")


def _free_vram_gib():
    value = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
    )
    return float(value.splitlines()[0]) / 1024


def campaign(arguments):
    protocol = read_config(arguments.config)
    snapshot = load_json(arguments.snapshot)
    if snapshot["source_sha256"] != package_source_sha256() or snapshot[
        "config_sha256"
    ] != canonical_sha256(protocol):
        raise ValueError("pilot freeze mismatch")
    for relative, digest in snapshot["files"].items():
        if file_sha256(root() / relative) != digest:
            raise ValueError(f"frozen file changed: {relative}")
    if not 1 <= arguments.workers <= protocol["max_workers"]:
        raise ValueError("worker count outside budget")
    arguments.output.mkdir(parents=True, exist_ok=True)
    with worker_lock(arguments.output / ".campaign.lock"):
        queue = []
        for index, job in enumerate(jobs(protocol)):
            target = arguments.output / "runs" / f"{index:03d}_{job[0]}_{job[1]}"
            if (target / "run.json").exists():
                validate_run(target / "run.json", protocol=protocol)
            else:
                queue.append((index, target))
        if arguments.limit is not None:
            queue = queue[: arguments.limit]
        environment = {**os.environ, "GALAXY2_RUNTIME_PREFIX": sys.prefix}
        stop = arguments.output / "STOP"

        def execute(item):
            index, target = item
            if stop.exists():
                return {"job": index, "status": "NOT_STARTED_STOP_MARKER"}
            if _available_ram_gib() < protocol["minimum_available_ram_gib"]:
                return {"job": index, "status": "NOT_STARTED_RAM_BUDGET"}
            if arguments.device == "cuda" and _free_vram_gib() < protocol["minimum_free_vram_gib"]:
                return {"job": index, "status": "NOT_STARTED_VRAM_BUDGET"}
            target.mkdir(parents=True, exist_ok=True)
            log = target / "worker.log"
            with log.open("a", encoding="utf-8") as handle:
                code = subprocess.call(
                    [
                        "bash",
                        str(root() / "scripts/run_isolated_r1_3_worker.sh"),
                        str(target.resolve()),
                        str(arguments.config.resolve()),
                        str(arguments.snapshot.resolve()),
                        str(index),
                        arguments.device,
                    ],
                    env=environment,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                )
            if code == 0:
                validate_run(target / "run.json", protocol=protocol)
            else:
                # Stop dispatching further work after a scientific/infrastructure failure.
                stop.touch(exist_ok=True)
            return {
                "job": index,
                "status": "COMPLETE" if code == 0 else "FAILED",
                "exit_code": code,
            }

        outcomes = []
        with ThreadPoolExecutor(max_workers=arguments.workers) as pool:
            futures = [pool.submit(execute, item) for item in queue]
            for future in as_completed(futures):
                outcome = future.result()
                outcomes.append(outcome)
                print(json.dumps(outcome), flush=True)
        summary = summarize(arguments.output, protocol)
        summary["invocation_outcomes"] = sorted(outcomes, key=lambda value: value["job"])
        save_json(arguments.output / "status.json", summary)
        print(json.dumps(summary), flush=True)


def summarize(output, protocol):
    values = [
        validate_run(path, protocol=protocol)
        for path in sorted((output / "runs").glob("*/run.json"))
    ]
    by_family = {}
    for run in values:
        mechanism = run["config"]["mechanism"]
        champion = next(
            c
            for c in run["candidates"]
            if c["canonical_program_sha256"] == run["static_control_champion_sha256"]
        )
        by_family.setdefault(mechanism, []).append(
            {
                "method": run["config"]["method"],
                "frozen_delta": champion["frozen"]["frozen_delta"],
                "adaptation_auc_delta": champion["frozen"]["adaptation_auc_delta"],
                "parameters": champion["frozen"]["active_parameters"],
                "runtime_failures": run["runtime_failures"],
            }
        )
    return {
        "schema": "phase5-galaxy2-r13-pilot-status-v1",
        "completed": len(values),
        "expected": len(jobs(protocol)),
        "families": by_family,
        "unit": "SEARCH_LINEAGE_NOT_CANDIDATE",
        "status": "DIAGNOSTIC_ONLY",
        "retention_not_inferred_from_stationary_metrics": True,
        "galaxy2_advance_allowed": False,
        "confirmatory_claims_allowed": False,
    }


def bench_worker(arguments):
    device = torch.device(arguments.device)
    verified = verify_program(
        ProgramGenome(
            Layout.GRID,
            SearchStratum.STATELESS,
            (
                Gene(GeneKind.LINEAR, 24),
                Gene(GeneKind.GELU),
                Gene(GeneKind.SHIFT_Y, 1),
                Gene(GeneKind.ADD_INPUT),
                Gene(GeneKind.LINEAR, 24),
            ),
        ).to_program()
    )
    panels = [
        MechanisticDataset(Mechanism.GRID_LOCAL, split, seed=1145, examples=256)
        for split in (ArenaSplit.SEARCH_TRAIN, ArenaSplit.SEARCH_INNER)
    ]
    # Warm libraries before timing; report throughput and peak allocation separately.
    evaluate_twins(
        verified,
        *panels,
        seed=1155,
        device=device,
        config=TwinConfig(updates=4, evaluation_interval=2),
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    hashes = []
    for index in range(arguments.repeats):
        outcome = evaluate_twins(
            verified,
            *panels,
            seed=1147 + index,
            device=device,
            config=TwinConfig(
                updates=64, evaluation_interval=16, batched_finite_checks=not arguments.reference
            ),
        )
        hashes.append(outcome.candidate.final_model_sha256)
    if device.type == "cuda":
        torch.cuda.synchronize()
    result = {
        "device": str(device),
        "seconds": time.perf_counter() - started,
        "evaluations": arguments.repeats,
        "candidate_updates": 64 * arguments.repeats,
        "reference_node_checks": arguments.reference,
        "hashes": hashes,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20
        if device.type == "cuda"
        else None,
    }
    save_json(arguments.output, result)


def _context_job(item):
    torch.set_num_threads(1)
    genome, mechanism, context, output, device = item
    verified = verify_program(ProgramGenome.from_dict(genome).to_program())
    return run_context_probe(
        verified,
        Mechanism(mechanism),
        ContextConfig(**context),
        Path(output),
        device=torch.device(device),
    )


def contexts(arguments):
    """Prespecified MAP champion per mechanism, not the best observed method."""
    queue = []
    sources = []
    for path in sorted((arguments.pilot_root / "runs").glob("*/run.json")):
        run = validate_run(path)
        if run["config"]["method"] != "MAP_ELITES":
            continue
        if run["galaxy2_source_tree_sha256"] != package_source_sha256():
            raise ValueError("contextual extension requires its frozen source")
        champion = run["static_control_champion_sha256"]
        events = AtlasStore(path.parent / "atlas").read_events()
        genome = next(
            e.payload["genome"]
            for e in events
            if e.kind == "PROPOSAL"
            and e.payload.get("canonical_program_sha256") == champion
            and e.payload.get("accepted") is True
        )
        mechanism = run["config"]["mechanism"]
        sources.append(
            {"run_sha256": run["run_sha256"], "program_sha256": champion, "mechanism": mechanism}
        )
        for width, insertion in ((16, "PRE_BODY"), (16, "POST_BODY"), (32, "POST_BODY")):
            config = ContextConfig(
                seed=derived_seed("R13_CONTEXT_PILOT", mechanism), width=width, insertion=insertion
            )
            target = arguments.output / mechanism / f"{width}_{insertion}"
            queue.append((genome, mechanism, config.__dict__, str(target), arguments.device))
    if len(sources) != 12:
        raise ValueError("context pilot requires all 12 prespecified mechanisms")
    with worker_lock(arguments.output / ".campaign.lock"):
        with ProcessPoolExecutor(
            max_workers=arguments.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            results = list(pool.map(_context_job, queue))
        summary = {
            "schema": "phase5-galaxy2-context-pilot-summary-v1",
            "source_sha256": package_source_sha256(),
            "status": "DIAGNOSTIC_ONLY",
            "program_selection": "PRESPECIFIED_MAP_CHAMPION_ON_LONG_SEARCH_INNER",
            "programs": sources,
            "context_pairs": len(results),
            "independent_search_lineages": len(sources),
            "contexts_are_not_independent_search_replicates": True,
            "results": [
                {
                    "mechanism": r["identity"]["mechanism"],
                    "context": r["identity"]["context"],
                    "effects": r["effects"],
                }
                for r in results
            ],
            "galaxy2_advance_allowed": False,
        }
        save_json(arguments.output / "summary.json", summary)
        print(json.dumps(summary), flush=True)


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("freeze", "worker", "campaign"):
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        if name != "freeze":
            p.add_argument("--snapshot", type=Path, required=True)
        if name == "worker":
            p.add_argument("--job", type=int, required=True)
        if name != "freeze":
            p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        if name == "campaign":
            p.add_argument("--workers", type=int, default=4)
            p.add_argument("--limit", type=int)
    p = sub.add_parser("bench-worker")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), required=True)
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--reference", action="store_true")
    p = sub.add_parser("contexts")
    p.add_argument("--pilot-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    arguments = parser.parse_args()
    if arguments.command == "freeze":
        print(json.dumps(freeze(arguments.config, arguments.output)))
    elif arguments.command == "worker":
        worker(arguments)
    elif arguments.command == "campaign":
        campaign(arguments)
    elif arguments.command == "contexts":
        contexts(arguments)
    else:
        bench_worker(arguments)


if __name__ == "__main__":
    main()
