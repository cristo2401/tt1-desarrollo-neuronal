"""Interfaz reproducible para la campaña Phase 5.5."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from neurodev_phase5.experiments.learned_suite import SuitePartition
from neurodev_phase5.tasks.structural_need_suite import StructuralNeed

from neurodev_phase55.actual_meta_rl import (
    ActualMetaRLConfig,
    train_actual_option_controller,
)
from neurodev_phase55.controller import (
    ControllerConfig,
    ControllerMode,
    FrozenController,
    load_controller,
    save_controller,
    save_option_controller,
    save_safe_controller,
)
from neurodev_phase55.curriculum import (
    CampaignCondition,
    CurriculumConfig,
    RecoveryCondition,
    run_lifetime,
    run_recovery,
)
from neurodev_phase55.simulator import train_controller, train_safe_controller
from neurodev_phase55.trial_bank import (
    TrialBankConfig,
    build_trial_record,
    read_records,
    write_records,
)


def _device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(name)


def _bank(arguments: argparse.Namespace) -> None:
    config = TrialBankConfig(training_steps=arguments.steps)
    partition = SuitePartition(arguments.partition)
    records = []
    device = _device(arguments.device)
    for seed in arguments.seeds:
        for need_index, need in enumerate(
            (
                StructuralNeed.LOCAL_MOTIF,
                StructuralNeed.DELAYED_CUE,
                StructuralNeed.DISTANT_MATCH,
                StructuralNeed.GLOBAL_COMBINATION,
            )
        ):
            records.append(
                build_trial_record(
                    partition=partition,
                    need=need,
                    seed=seed,
                    variant=arguments.variant_offset + need_index + seed % 17,
                    intensity=0.84 + 0.08 * ((seed + need_index) % 5),
                    config=config,
                    device=device,
                )
            )
    write_records(records, arguments.output)
    print(json.dumps({"records": len(records), "output": str(arguments.output)}))


def _controller(arguments: argparse.Namespace) -> None:
    records = read_records(arguments.bank)
    config = ControllerConfig(updates=arguments.updates)
    model, normalizer, summary = train_controller(
        records=records,
        mode=ControllerMode(arguments.mode),
        seed=arguments.seed,
        config=config,
        device=_device(arguments.device),
    )
    save_controller(
        arguments.output,
        model=model,
        normalizer=normalizer,
        mode=ControllerMode(arguments.mode),
        seed=arguments.seed,
        summary=summary,
    )
    print(json.dumps(summary))


def _safe_controller(arguments: argparse.Namespace) -> None:
    device = _device(arguments.device)
    source = load_controller(arguments.phenotype_source, device)
    if not isinstance(source, FrozenController):
        raise ValueError("phenotype source must be a v1 controller")
    config = ControllerConfig(
        updates=arguments.updates,
        genome_logit_strength=0.90,
        entropy_weight=0.012,
    )
    model, summary = train_safe_controller(
        records=read_records(arguments.bank),
        phenotype_source=source.model,
        normalizer=source.normalizer,
        seed=arguments.seed,
        config=config,
        device=device,
    )
    save_safe_controller(
        arguments.output,
        model=model,
        normalizer=source.normalizer,
        seed=arguments.seed,
        summary=summary,
    )
    print(json.dumps(summary))


def _option_controller(arguments: argparse.Namespace) -> None:
    device = _device(arguments.device)
    source = load_controller(arguments.phenotype_source, device)
    if not isinstance(source, FrozenController):
        raise ValueError("phenotype source must be a v1 controller")
    controller_config = ControllerConfig(
        updates=arguments.updates,
        episodes_per_update=arguments.episodes,
        episode_length=arguments.episode_length,
        genome_logit_strength=1.10,
        genome_step=0.22,
        learning_rate=2.5e-4,
        entropy_weight=0.010,
        minibatch_size=arguments.episodes * arguments.episode_length,
    )
    actual_config = ActualMetaRLConfig(
        updates=arguments.updates,
        episodes_per_update=arguments.episodes,
        episode_length=arguments.episode_length,
        organism_steps_per_task=arguments.organism_steps,
    )
    model, summary = train_actual_option_controller(
        records=read_records(arguments.bank),
        phenotype_source=source.model,
        normalizer=source.normalizer,
        seed=arguments.seed,
        controller_config=controller_config,
        actual_config=actual_config,
        device=device,
    )
    save_option_controller(
        arguments.output,
        model=model,
        normalizer=source.normalizer,
        seed=arguments.seed,
        summary=summary,
    )
    print(json.dumps(summary))


def _lifetime(arguments: argparse.Namespace) -> None:
    config = CurriculumConfig(
        steps_per_task=arguments.steps,
        recovery_steps=arguments.recovery_steps,
    )
    result = run_lifetime(
        condition=CampaignCondition(arguments.condition),
        seed=arguments.seed,
        history=arguments.history,
        controller_path=arguments.controller,
        reference_records=read_records(arguments.bank),
        config=config,
        device=_device(arguments.device),
        output_path=arguments.output,
    )
    print(
        json.dumps(
            {
                "condition": result["condition"],
                "seed": result["seed"],
                "final_parameters": result["final_parameters"],
                "wall_seconds": result["wall_seconds"],
            }
        )
    )


def _recovery(arguments: argparse.Namespace) -> None:
    records = run_recovery(
        checkpoint_path=arguments.checkpoint,
        recovery_condition=RecoveryCondition(arguments.recovery_condition),
        controller_path=arguments.controller,
        reference_records=read_records(arguments.bank),
        device=_device(arguments.device),
        output_path=arguments.output,
    )
    print(json.dumps({"records": len(records), "output": str(arguments.output)}))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    bank = subparsers.add_parser("bank")
    bank.add_argument("--partition", required=True, choices=[item.value for item in SuitePartition])
    bank.add_argument("--seeds", required=True, nargs="+", type=int)
    bank.add_argument("--variant-offset", type=int, default=0)
    bank.add_argument("--steps", type=int, default=36)
    bank.add_argument("--device", default="cuda")
    bank.add_argument("--output", required=True, type=Path)
    bank.set_defaults(handler=_bank)
    controller = subparsers.add_parser("controller")
    controller.add_argument("--bank", required=True, type=Path)
    controller.add_argument(
        "--mode", required=True, choices=[item.value for item in ControllerMode]
    )
    controller.add_argument("--seed", required=True, type=int)
    controller.add_argument("--updates", type=int, default=140)
    controller.add_argument("--device", default="cuda")
    controller.add_argument("--output", required=True, type=Path)
    controller.set_defaults(handler=_controller)
    safe_controller = subparsers.add_parser("safe-controller")
    safe_controller.add_argument("--bank", required=True, type=Path)
    safe_controller.add_argument("--phenotype-source", required=True, type=Path)
    safe_controller.add_argument("--seed", required=True, type=int)
    safe_controller.add_argument("--updates", type=int, default=180)
    safe_controller.add_argument("--device", default="cuda")
    safe_controller.add_argument("--output", required=True, type=Path)
    safe_controller.set_defaults(handler=_safe_controller)
    option_controller = subparsers.add_parser("option-controller")
    option_controller.add_argument("--bank", required=True, type=Path)
    option_controller.add_argument("--phenotype-source", required=True, type=Path)
    option_controller.add_argument("--seed", required=True, type=int)
    option_controller.add_argument("--updates", type=int, default=72)
    option_controller.add_argument("--episodes", type=int, default=4)
    option_controller.add_argument("--episode-length", type=int, default=8)
    option_controller.add_argument("--organism-steps", type=int, default=10)
    option_controller.add_argument("--device", default="cuda")
    option_controller.add_argument("--output", required=True, type=Path)
    option_controller.set_defaults(handler=_option_controller)
    lifetime = subparsers.add_parser("lifetime")
    lifetime.add_argument(
        "--condition", required=True, choices=[item.value for item in CampaignCondition]
    )
    lifetime.add_argument("--seed", required=True, type=int)
    lifetime.add_argument(
        "--history", required=True, choices=("local", "temporal", "relational")
    )
    lifetime.add_argument("--controller", type=Path)
    lifetime.add_argument("--bank", required=True, type=Path)
    lifetime.add_argument("--steps", type=int, default=56)
    lifetime.add_argument("--recovery-steps", type=int, default=48)
    lifetime.add_argument("--device", default="cuda")
    lifetime.add_argument("--output", required=True, type=Path)
    lifetime.set_defaults(handler=_lifetime)
    recovery = subparsers.add_parser("recovery")
    recovery.add_argument("--checkpoint", required=True, type=Path)
    recovery.add_argument(
        "--recovery-condition",
        required=True,
        choices=[item.value for item in RecoveryCondition],
    )
    recovery.add_argument("--controller", type=Path)
    recovery.add_argument("--bank", required=True, type=Path)
    recovery.add_argument("--device", default="cuda")
    recovery.add_argument("--output", required=True, type=Path)
    recovery.set_defaults(handler=_recovery)
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    arguments.handler(arguments)


if __name__ == "__main__":
    main()
