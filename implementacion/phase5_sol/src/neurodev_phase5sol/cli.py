"""CLI de discovery de Phase 5-SOL; no expone ejecución confirmatoria prematura."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from neurodev_phase5sol.analysis import analyze_discovery_pilots
from neurodev_phase5sol.analysis_resource import analyze_resource_controls
from neurodev_phase5sol.arena import ArenaSplit, PrimitiveArena
from neurodev_phase5sol.arena_modal import ModalPrimitiveArena
from neurodev_phase5sol.baselines import ArenaInputSpec
from neurodev_phase5sol.io import write_json_atomic
from neurodev_phase5sol.pilot import (
    ArenaPilotConfig,
    PilotCondition,
    arena_features,
    build_pilot_model,
    run_arena_pilot,
    summarize_arena_pilots,
)
from neurodev_phase5sol.pilot_modal import ModalPilotConfig, run_modal_pilot
from neurodev_phase5sol.pilot_static import (
    StaticPilotCondition,
    run_static_arena_pilot,
    summarize_static_arena_pilots,
)
from neurodev_phase5sol.provenance import source_snapshot
from neurodev_phase5sol.resource_match import (
    match_static_controls,
    profile_module,
    v12_arena_functional_supplement,
)


def _seed_list(value: str) -> tuple[int, ...]:
    seeds = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not seeds:
        raise argparse.ArgumentTypeError("at least one seed is required")
    return seeds


def main() -> None:
    parser = argparse.ArgumentParser(prog="neurodev-phase5sol")
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser("audit-arena")
    audit.add_argument("--output", required=True, type=Path)

    audit_modal = subparsers.add_parser("audit-modal-arena")
    audit_modal.add_argument("--output", required=True, type=Path)
    audit_modal.add_argument("--pairs-per-template", type=int, default=16)

    snapshot = subparsers.add_parser("snapshot-source")
    snapshot.add_argument("--root", required=True, type=Path)
    snapshot.add_argument("--output", required=True, type=Path)

    pilot = subparsers.add_parser("pilot-arena")
    pilot.add_argument("--seeds", required=True, type=_seed_list)
    pilot.add_argument(
        "--conditions",
        type=lambda raw: tuple(PilotCondition(item.strip()) for item in raw.split(",")),
        default=(PilotCondition.SOL_FULL_T2,),
    )
    pilot.add_argument("--output-root", required=True, type=Path)
    pilot.add_argument("--device", default="cuda")
    pilot.add_argument("--steps", type=int, default=240)
    pilot.add_argument("--batch-size", type=int, default=64)

    modal = subparsers.add_parser("pilot-modal")
    modal.add_argument("--seeds", required=True, type=_seed_list)
    modal.add_argument(
        "--conditions",
        type=lambda raw: tuple(PilotCondition(item.strip()) for item in raw.split(",")),
        default=(PilotCondition.SOL_FULL_T2,),
    )
    modal.add_argument("--output-root", required=True, type=Path)
    modal.add_argument("--device", default="cuda")
    modal.add_argument("--steps-per-stage", type=int, default=80)
    modal.add_argument("--batch-size", type=int, default=64)
    modal.add_argument("--pairs-per-template", type=int, default=16)

    static = subparsers.add_parser("pilot-static-arena")
    static.add_argument("--seeds", required=True, type=_seed_list)
    static.add_argument(
        "--conditions",
        type=lambda raw: tuple(
            StaticPilotCondition(item.strip()) for item in raw.split(",")
        ),
        default=tuple(StaticPilotCondition),
    )
    static.add_argument("--output-root", required=True, type=Path)
    static.add_argument("--device", default="cuda")
    static.add_argument("--summary-output", type=Path)

    resources = subparsers.add_parser("match-arena-resources")
    resources.add_argument("--output", required=True, type=Path)
    resources.add_argument("--config", required=True, type=Path)
    resources.add_argument("--batch-size", type=int, default=64)
    resources.add_argument("--seed", type=int, default=50991)

    summary = subparsers.add_parser("summarize-pilots")
    summary.add_argument("--root", required=True, type=Path)
    summary.add_argument("--output", required=True, type=Path)

    analysis = subparsers.add_parser("analyze-discovery")
    analysis.add_argument("--root", required=True, type=Path)
    analysis.add_argument("--output", required=True, type=Path)
    analysis.add_argument("--bootstrap-resamples", type=int, default=10_000)
    analysis.add_argument("--bootstrap-seed", type=int, default=5_900_731)

    resource_analysis = subparsers.add_parser("analyze-resource-controls")
    resource_analysis.add_argument("--sol-root", required=True, type=Path)
    resource_analysis.add_argument("--static-root", required=True, type=Path)
    resource_analysis.add_argument("--output", required=True, type=Path)
    resource_analysis.add_argument("--bootstrap-resamples", type=int, default=10_000)
    resource_analysis.add_argument("--bootstrap-seed", type=int, default=5_912_031)

    args = parser.parse_args()
    if args.command == "audit-arena":
        algebra_arena = PrimitiveArena()
        payload = algebra_arena.audit().to_dict()
        write_json_atomic(args.output, payload)
        result: object = payload
    elif args.command == "audit-modal-arena":
        modal_arena = ModalPrimitiveArena(pairs_per_template=args.pairs_per_template)
        payload = modal_arena.audit().to_dict()
        write_json_atomic(args.output, payload)
        result = payload
    elif args.command == "snapshot-source":
        payload = source_snapshot(args.root).to_dict()
        write_json_atomic(args.output, payload)
        result = payload
    elif args.command == "pilot-arena":
        arena_config = ArenaPilotConfig(steps=args.steps, batch_size=args.batch_size)
        results = []
        for seed in args.seeds:
            for condition in args.conditions:
                output = args.output_root / f"{seed}_{condition.value}.json"
                results.append(
                    run_arena_pilot(
                        seed=seed,
                        condition=condition,
                        output_path=output,
                        device=torch.device(args.device),
                        config=arena_config,
                    )
                )
        result = {"status": "PILOTS_COMPLETE", "runs": len(results)}
    elif args.command == "pilot-modal":
        modal_config = ModalPilotConfig(
            steps_per_stage=args.steps_per_stage,
            batch_size=args.batch_size,
            arena_pairs_per_template=args.pairs_per_template,
        )
        results = []
        for seed in args.seeds:
            for condition in args.conditions:
                output = args.output_root / f"{seed}_{condition.value}.json"
                payload = run_modal_pilot(
                    seed=seed,
                    condition=condition,
                    device=torch.device(args.device),
                    config=modal_config,
                )
                write_json_atomic(output, payload)
                results.append(payload)
        result = {"status": "MODAL_PILOTS_COMPLETE", "runs": len(results)}
    elif args.command == "pilot-static-arena":
        results = []
        for seed in args.seeds:
            for condition in args.conditions:
                output = args.output_root / f"{seed}_{condition.value}.json"
                results.append(
                    run_static_arena_pilot(
                        seed=seed,
                        condition=condition,
                        output_path=output,
                        device=torch.device(args.device),
                    )
                )
        result = {
            "status": "RETROSPECTIVE_CONTAMINATED_DISCOVERY_COMPLETE",
            "scientific_claims_allowed": False,
            "causal_claims_allowed": False,
            "runs": len(results),
        }
        if args.summary_output is not None:
            result["summary"] = summarize_static_arena_pilots(
                args.output_root,
                args.summary_output,
            )
    elif args.command == "match-arena-resources":
        resource_arena = PrimitiveArena()
        dataset = resource_arena.dataset(ArenaSplit.TRAIN_DISCOVERY)
        batch = next(
            iter(DataLoader(dataset, batch_size=args.batch_size, shuffle=False))
        )
        device = torch.device("cpu")
        model = build_pilot_model(
            resource_arena,
            PilotCondition.SOL_FULL_T2,
            seed=args.seed,
            device=device,
        )
        values = arena_features(batch, resource_arena, device)
        supplement = v12_arena_functional_supplement(
            batch_size=int(batch["target"].shape[0])
        )
        target = profile_module(
            model,
            ("primitive_arena", values),
            batch_size=int(batch["target"].shape[0]),
            supplement=supplement,
        )
        spec = ArenaInputSpec.from_sample(dataset[0])
        report = match_static_controls(
            target,
            spec,
            config_path=args.config,
            batch_size=int(batch["target"].shape[0]),
        )
        payload = report.to_dict()
        payload["technical_target_state"] = {
            "seed": args.seed,
            "condition": PilotCondition.SOL_FULL_T2.value,
            "residual_memory_occupied": 0,
            "recycler_token_count": 2 * model.tokens,
            "performance_used_for_selection": False,
        }
        write_json_atomic(args.output, payload)
        result = payload
    elif args.command == "summarize-pilots":
        result = summarize_arena_pilots(args.root, args.output)
    elif args.command == "analyze-resource-controls":
        result = analyze_resource_controls(
            args.sol_root,
            args.static_root,
            output_path=args.output,
            bootstrap_resamples=args.bootstrap_resamples,
            bootstrap_seed=args.bootstrap_seed,
        )
    else:
        result = analyze_discovery_pilots(
            args.root,
            output_path=args.output,
            bootstrap_resamples=args.bootstrap_resamples,
            bootstrap_seed=args.bootstrap_seed,
        )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
