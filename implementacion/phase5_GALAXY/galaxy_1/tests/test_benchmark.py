from __future__ import annotations

import torch
from neurodev_phase5sol1.arena import Capability, CapabilityDataset, DiscoverySplit

from neurodev_galaxy1.benchmark import (
    BenchmarkCondition,
    BenchmarkConfig,
    BenchmarkOrganism,
    paired_schedule,
    run_benchmark_trial,
)
from neurodev_galaxy1.templates import ReferenceProgram, native_skill, reference_program


def test_program_implant_is_exactly_neutral_at_zero_gain() -> None:
    torch.manual_seed(2)
    program = reference_program(ReferenceProgram.GLOBAL_ATTENTION)
    organism = BenchmarkOrganism(program, native_skill(ReferenceProgram.GLOBAL_ATTENTION), activation_gain=0.25)
    dataset = CapabilityDataset(
        DiscoverySplit.TRAIN,
        generation_seed=3,
        pairs_per_capability=2,
        capabilities=(Capability.DISTANT_BINDING,),
    )
    samples = [dataset[index] for index in range(len(dataset))]
    batch = {name: torch.stack([sample[name] for sample in samples]) for name in samples[0]}
    from neurodev_galaxy1.benchmark import _primitive

    primitive = _primitive(batch, torch.device("cpu"))
    with torch.no_grad():
        organism.gains[BenchmarkCondition.GALAXY_PROGRAM.value].zero_()
    noop = organism(primitive, BenchmarkCondition.NOOP)
    program_logits = organism(primitive, BenchmarkCondition.GALAXY_PROGRAM)
    assert torch.equal(noop, program_logits)


def test_tiny_paired_trial_runs() -> None:
    config = BenchmarkConfig(batch_size=4, updates=2, evaluation_interval=1)
    datasets = {
        split: CapabilityDataset(
            split,
            generation_seed=13,
            pairs_per_capability=2,
            capabilities=(Capability.LOCAL_2D,),
        )
        for split in (
            DiscoverySplit.TRAIN,
            DiscoverySplit.ACQUISITION_REPORT,
            DiscoverySplit.FROZEN_INFERENCE,
        )
    }
    schedule = paired_schedule(datasets[DiscoverySplit.TRAIN], updates=2, batch_size=4, seed=9)
    result = run_benchmark_trial(
        BenchmarkCondition.GALAXY_PROGRAM,
        ReferenceProgram.GRID_CONV2D,
        datasets[DiscoverySplit.TRAIN],
        datasets[DiscoverySplit.ACQUISITION_REPORT],
        datasets[DiscoverySplit.FROZEN_INFERENCE],
        schedule,
        model_seed=17,
        device=torch.device("cpu"),
        config=config,
    )
    assert len(result.curve) == 3
    assert result.training_examples == 8
