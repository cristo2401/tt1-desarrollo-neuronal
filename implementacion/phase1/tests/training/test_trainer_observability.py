from pathlib import Path

import pytest
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset

from neurodev.core.budget import BudgetSpec
from neurodev.core.events import EventType
from neurodev.core.safety import SafetyKernel
from neurodev.core.specs import OrganismSpec, SeedSpec
from neurodev.models.factory import build_organism
from neurodev.models.mlp import build_mlp_architecture
from neurodev.observability.event_store import EventStore
from neurodev.observability.metric_store import MetricStore, read_metrics
from neurodev.training.checkpoint import load_checkpoint
from neurodev.training.reproducibility import (
    EpochSeededRandomSampler,
    configure_reproducibility,
)
from neurodev.training.trainer import SupervisedTrainer


@pytest.mark.training
def test_trainer_records_epoch_metrics_and_runs_periodic_callback(tmp_path: Path) -> None:
    organism = build_organism(OrganismSpec("org_test", build_mlp_architecture("small")))
    dataset = TensorDataset(
        torch.zeros((8, 1, 28, 28), dtype=torch.float32),
        torch.zeros(8, dtype=torch.long),
    )
    events = EventStore(tmp_path / "events.jsonl", fsync=False)
    callback_coordinates: list[tuple[int, int]] = []
    safety = SafetyKernel(
        BudgetSpec(
            max_parameters=1_000_000,
            max_vram_bytes=1_000_000_000,
            max_gpu_seconds=60.0,
            max_wall_seconds=60.0,
            max_steps=100,
        )
    )
    with MetricStore(tmp_path / "metrics", flush_every=10) as metrics:
        trainer = SupervisedTrainer(
            run_id="run_test",
            organism=organism,
            optimizer=AdamW(organism.parameters(), lr=3e-4),
            device=torch.device("cpu"),
            safety=safety,
            config_hash="config_hash",
            event_store=events,
            metric_store=metrics,
            checkpoint_dir=tmp_path / "checkpoints",
            num_classes=10,
        )
        trainer.fit(
            DataLoader(dataset, batch_size=2),
            epochs=2,
            task_id="synthetic",
            evaluate_every_steps=3,
            evaluation_callback=lambda step, epoch: callback_coordinates.append((step, epoch)),
        )

    frame = read_metrics(tmp_path / "metrics")
    assert frame.height == 6
    assert set(frame["split"].to_list()) == {"train"}
    assert set(frame["metric_name"].to_list()) == {
        "loss",
        "accuracy",
        "balanced_accuracy",
    }
    assert set(frame["epoch"].to_list()) == {1, 2}
    assert callback_coordinates == [(3, 1), (6, 2)]
    assert (tmp_path / "checkpoints" / "step_000008.pt").is_file()
    records = list(events.records())
    assert sum(
        record["event_type"] == EventType.TRAINING_EPOCH_COMPLETED for record in records
    ) == 2
    assert sum(record["event_type"] == EventType.CHECKPOINT_SAVED for record in records) == 1


@pytest.mark.training
def test_epoch_boundary_resume_matches_continuous_trajectory(tmp_path: Path) -> None:
    seeds = SeedSpec(11, 12, 13, 14, 15)
    observations = torch.arange(16 * 28 * 28, dtype=torch.float32).reshape(16, 1, 28, 28)
    observations /= observations.max()
    dataset = TensorDataset(observations, torch.arange(16, dtype=torch.long) % 10)
    safety = SafetyKernel(
        BudgetSpec(
            max_parameters=1_000_000,
            max_vram_bytes=1_000_000_000,
            max_gpu_seconds=60.0,
            max_wall_seconds=60.0,
            max_steps=100,
        )
    )

    def build_trainer(label: str) -> SupervisedTrainer:
        organism = build_organism(
            OrganismSpec(f"org_{label}", build_mlp_architecture("small"))
        )
        return SupervisedTrainer(
            run_id=f"run_{label}",
            organism=organism,
            optimizer=AdamW(organism.parameters(), lr=3e-4),
            device=torch.device("cpu"),
            safety=safety,
            config_hash="config_hash",
            event_store=EventStore(tmp_path / label / "events.jsonl", fsync=False),
            metric_store=MetricStore(tmp_path / label / "metrics", flush_every=10),
            checkpoint_dir=tmp_path / label / "checkpoints",
            num_classes=10,
        )

    def loader() -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
        return DataLoader(
            dataset,
            batch_size=4,
            sampler=EpochSeededRandomSampler(dataset, seed=seeds.dataloader),
        )

    configure_reproducibility(seeds)
    continuous = build_trainer("continuous")
    continuous.fit(loader(), epochs=2, task_id="synthetic")
    continuous.metric_store.close()

    configure_reproducibility(seeds)
    interrupted = build_trainer("interrupted")
    interrupted.fit(loader(), epochs=1, task_id="synthetic")
    interrupted.metric_store.close()
    checkpoint = interrupted.checkpoint_dir / "step_000004.pt"

    resumed = build_trainer("resumed")
    resumed.state, resumed.organism.resources = load_checkpoint(
        checkpoint,
        model=resumed.organism,
        optimizer=resumed.optimizer,
        expected_architecture_hash=resumed.organism.architecture_spec.architecture_hash,
        expected_config_hash="config_hash",
        restore_rng=True,
    )
    resumed.fit(loader(), epochs=2, task_id="synthetic")
    resumed.metric_store.close()

    assert continuous.state.global_step == resumed.state.global_step == 8
    for name, tensor in continuous.organism.state_dict().items():
        assert torch.equal(tensor, resumed.organism.state_dict()[name])
