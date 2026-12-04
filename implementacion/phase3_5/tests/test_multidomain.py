from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from neurodev_phase35.data.multidomain import (
    MultidomainManifest,
    PreparedPartitions,
    _group_splits,
)
from neurodev_phase35.experiments.rl_runner import (
    ReplayBuffer,
    _scale_return,
    _shadow_actions,
    validate_rl_config,
)
from neurodev_phase35.experiments.runner import load_config
from neurodev_phase35.experiments.supervised_runner import (
    _balanced_accuracy_tensor,
    _classification_metrics,
    validate_multidomain_config,
)
from neurodev_phase35.models.anatomy import ArchitectureSpec, build_model

PROJECT = Path(__file__).resolve().parents[1]


def test_prepared_manifests_are_integral_and_match_configs() -> None:
    for scenario in ("text20", "har", "k49lt", "cifar100"):
        manifest_path = PROJECT / "data_multidomain" / scenario / "manifest.json"
        manifest = MultidomainManifest.load(manifest_path)
        partitions = PreparedPartitions.load(manifest_path)
        config = load_config(PROJECT / "configs" / "multidomain" / f"{scenario}.yaml")
        validate_multidomain_config(config, PROJECT)
        combined = torch.cat(tuple(partitions.split_indices.values()))
        assert len(torch.unique(combined)) == len(combined) == len(partitions.labels)
        assert manifest.input_features == partitions.features.shape[1]
    assert MultidomainManifest.load(
        PROJECT / "data_multidomain" / "k49lt" / "manifest.json"
    ).imbalance_ratio == 100.0


def test_training_runners_cannot_import_sealed_multidomain_loader() -> None:
    for name in ("supervised_runner.py", "rl_runner.py"):
        source = (PROJECT / "src" / "neurodev_phase35" / "experiments" / name).read_text()
        assert "multidomain_sealed" not in source
        assert "load_sealed_scenario_test" not in source


def test_balanced_metrics_penalize_ignored_minority() -> None:
    targets = torch.tensor([0, 0, 0, 1])
    predictions = torch.tensor([0, 0, 0, 0])
    accuracy, balanced, macro_f1 = _classification_metrics(predictions, targets, 2)
    assert accuracy == 0.75
    assert balanced == 0.5
    assert macro_f1 < balanced
    assert _balanced_accuracy_tensor(torch.tensor([2]), torch.tensor([0]), 3) == 0.0


def test_har_group_split_is_disjoint_and_class_complete() -> None:
    subjects = np.repeat(np.arange(21), 6)
    labels = np.tile(np.arange(6), 21)
    splits = _group_splits(labels, subjects, 7)
    subject_sets = [set(subjects[indices].tolist()) for indices in splits.values()]
    assert subject_sets[0].isdisjoint(subject_sets[1])
    assert subject_sets[0].isdisjoint(subject_sets[2])
    assert subject_sets[1].isdisjoint(subject_sets[2])
    assert all(set(labels[indices].tolist()) == set(range(6)) for indices in splits.values())


def test_replay_and_rl_score_contract() -> None:
    buffer = ReplayBuffer(8, 2)
    for index in range(8):
        observation = np.asarray([index, -index], dtype=np.float32)
        buffer.add(observation, index % 2, 1.0, observation + 1, index == 7)
    batch = buffer.sample(4, np.random.default_rng(1), torch.device("cpu"))
    assert all(len(item) == 4 for item in batch)
    assert _scale_return(-500.0, -500.0, -80.0) == 0.0
    assert _scale_return(-80.0, -500.0, -80.0) == 1.0
    assert _scale_return(1000.0, 0.0, 500.0) == 1.0
    actions = _shadow_actions(build_model(ArchitectureSpec(2, 4, 2)), torch.ones(3, 2))
    assert not torch.is_inference(actions)


def test_rl_configs_are_valid() -> None:
    for scenario in ("cartpole", "acrobot"):
        validate_rl_config(load_config(PROJECT / "configs" / "multidomain" / f"{scenario}.yaml"))
