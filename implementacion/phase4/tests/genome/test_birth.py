from __future__ import annotations

import torch

from neurodev_phase4.genome.birth import BirthSpec, birth_organism, model_state_hash
from neurodev_phase4.genome.representation import TypedGenome, zero_founder


def _spec(birth_id: str, seed: int) -> BirthSpec:
    return BirthSpec(birth_id, seed, replay_seed=seed + 100)


def test_birth_resets_weights() -> None:
    genome = zero_founder("g0", "l0")
    adult = birth_organism(genome, _spec("adult", 10))
    with torch.no_grad():
        for parameter in adult.model.parameters():
            parameter.add_(10)
    child = birth_organism(genome, _spec("child", 10))
    assert model_state_hash(adult.model) != child.initial_model_hash


def test_birth_resets_optimizer() -> None:
    newborn = birth_organism(zero_founder("g0", "l0"), _spec("birth", 10))
    assert newborn.optimizer.state == {}


def test_birth_resets_memory() -> None:
    newborn = birth_organism(zero_founder("g0", "l0"), _spec("birth", 10))
    assert newborn.lifetime.replay.items == []
    assert newborn.lifetime.decision_history == []
    assert newborn.lifetime.latest_diagnostics is None


def test_birth_resets_architecture() -> None:
    newborn = birth_organism(zero_founder("g0", "l0"), _spec("birth", 10))
    assert len(newborn.model.blocks) == 0
    assert newborn.model.hidden_width == 128


def test_same_genome_same_seed_same_life() -> None:
    genome = zero_founder("g0", "l0")
    first = birth_organism(genome, _spec("same", 11))
    second = birth_organism(genome, _spec("same", 11))
    assert first.initial_model_hash == second.initial_model_hash
    assert first.decoded == second.decoded


def test_same_genome_different_seed_creates_valid_replicate() -> None:
    genome = zero_founder("g0", "l0")
    first = birth_organism(genome, _spec("first", 11))
    second = birth_organism(genome, _spec("second", 12))
    assert first.initial_model_hash != second.initial_model_hash
    assert first.genome.genome_hash == second.genome.genome_hash


def test_birth_accepts_perturbed_genome_without_inheriting_somatic_state() -> None:
    genome = TypedGenome("perturbed", "lineage", 2, (0.2,) * 44 + (0.0,) * 20)
    newborn = birth_organism(genome, _spec("perturbed", 12))
    newborn.assert_newborn()
