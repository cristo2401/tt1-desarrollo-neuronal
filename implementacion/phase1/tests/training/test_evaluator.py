from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from neurodev.core.specs import OrganismSpec
from neurodev.models.factory import build_organism
from neurodev.models.mlp import build_mlp_architecture
from neurodev.observability.event_store import EventStore
from neurodev.observability.metric_store import MetricStore, read_metrics
from neurodev.training.evaluator import Evaluator


def test_evaluator_records_cpu_inference_without_weight_updates(tmp_path: Path) -> None:
    organism = build_organism(
        OrganismSpec("org_test", build_mlp_architecture("small"))
    )
    before = {name: tensor.detach().clone() for name, tensor in organism.state_dict().items()}
    dataset = TensorDataset(
        torch.zeros((8, 1, 28, 28), dtype=torch.float32),
        torch.zeros(8, dtype=torch.long),
    )
    events = EventStore(tmp_path / "events.jsonl", fsync=False)
    with MetricStore(tmp_path / "metrics", flush_every=10) as metrics:
        result = Evaluator(
            run_id="run_test",
            organism=organism,
            device=torch.device("cpu"),
            num_classes=10,
            event_store=events,
            metric_store=metrics,
        ).evaluate(
            DataLoader(dataset, batch_size=4),
            task_id="synthetic",
            split="validation",
            global_step=0,
            epoch=0,
        )
    assert result.samples == 8
    assert set(result.metrics) == {"loss", "accuracy", "balanced_accuracy"}
    assert events.validate() == 1
    assert read_metrics(tmp_path / "metrics").height == 3
    for name, value in organism.state_dict().items():
        assert torch.equal(value, before[name])

