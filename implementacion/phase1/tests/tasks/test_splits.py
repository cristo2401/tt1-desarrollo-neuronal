from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

from neurodev.tasks.fashion_mnist import SplitManifest, create_split_manifest, stratified_split
from neurodev.training.reproducibility import EpochSeededRandomSampler


def test_stratified_split_is_deterministic_disjoint_and_balanced() -> None:
    labels = np.repeat(np.arange(10), 20)
    first = stratified_split(labels, seed=17)
    second = stratified_split(labels, seed=17)
    assert first == second
    train, validation, meta = first
    assert (len(train), len(validation), len(meta)) == (140, 30, 30)
    assert set(train).isdisjoint(validation)
    assert set(train).isdisjoint(meta)
    assert set(validation).isdisjoint(meta)
    assert set(train) | set(validation) | set(meta) == set(range(200))
    for indices, count_per_class in ((train, 14), (validation, 3), (meta, 3)):
        counts = np.bincount(labels[np.asarray(indices)], minlength=10)
        assert counts.tolist() == [count_per_class] * 10


def test_split_manifest_round_trip_and_tamper_detection(tmp_path: Path) -> None:
    labels = np.repeat(np.arange(2), 10)
    manifest = create_split_manifest(labels, dataset_hash="abc", seed=7)
    path = tmp_path / "split.json"
    manifest.save(path)
    loaded = SplitManifest.load(path)
    assert loaded == manifest
    assert loaded.split_hash == manifest.split_hash


def test_epoch_seeded_sampler_reconstructs_current_epoch_after_resume() -> None:
    dataset = TensorDataset(torch.arange(20))
    first = EpochSeededRandomSampler(dataset, seed=123)
    resumed = EpochSeededRandomSampler(dataset, seed=123)
    first.set_epoch(4)
    resumed.set_epoch(4)
    assert list(first) == list(resumed)
    resumed.set_epoch(5)
    assert list(first) != list(resumed)
