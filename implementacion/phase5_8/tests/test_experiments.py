from __future__ import annotations

from neurodev_phase58.campaign import GeneticTrainingMode
from neurodev_phase58.experiments import candidate_registry
from neurodev_phase58.genome import GenomeKind


def test_discovery_registry_covers_architecture_training_and_capacity() -> None:
    registry = candidate_registry()
    assert len(registry) == 16
    kinds = {condition.genome.kind for condition in registry.values()}
    assert kinds == set(GenomeKind)
    modes = {condition.training.mode for condition in registry.values()}
    assert modes == set(GeneticTrainingMode)
    consolidated = [
        condition
        for condition in registry.values()
        if condition.training.mode is GeneticTrainingMode.CONSOLIDATED
    ]
    assert len(consolidated) >= 4

