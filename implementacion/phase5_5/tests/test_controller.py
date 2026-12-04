from __future__ import annotations

import torch

from neurodev_phase55.controller import (
    STATE_DIMENSION,
    ControllerConfig,
    JointActorCritic,
    OptionJointActorCritic,
    apply_genome_option,
    update_genome,
)


def test_actor_critic_shapes() -> None:
    model = JointActorCritic(ControllerConfig())
    phenotype, genotype, value = model(torch.zeros(3, STATE_DIMENSION))
    assert phenotype.shape == (3, 7)
    assert genotype.shape == (3, 15)
    assert value.shape == (3,)


def test_genome_updates_and_clamps() -> None:
    genome = (0.0,) * 7
    assert update_genome(genome, 1, 0.2)[0] == 0.2
    assert update_genome(genome, 8, 0.2)[0] == -0.2
    saturated = (0.95, *genome[1:])
    assert update_genome(saturated, 1, 0.2)[0] == 1.0


def test_option_controller_propagates_recurrent_state() -> None:
    model = OptionJointActorCritic(ControllerConfig())
    states = torch.zeros(2, STATE_DIMENSION)
    genomes = torch.zeros(2, 7)
    hidden = torch.zeros(2, 128)
    phenotype, options, values, gates, next_hidden = model(states, genomes, hidden)
    assert phenotype.shape == (2, 7)
    assert options.shape == (2, 5)
    assert values.shape == (2,)
    assert gates.shape == (2, 7)
    assert next_hidden.shape == hidden.shape


def test_genetic_options_have_distinct_auditable_semantics() -> None:
    genome = (0.4, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0)
    committed = apply_genome_option(genome, 2, 1, 0.2)
    decayed = apply_genome_option(genome, 2, 2, 0.2)
    erased = apply_genome_option(genome, 2, 3, 0.2)
    consolidated = apply_genome_option(genome, 2, 4, 0.2)
    assert committed[2] > genome[2]
    assert decayed[0] < genome[0]
    assert erased[0] == genome[0] / 2
    assert consolidated[2] > committed[2]
