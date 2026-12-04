import json
from pathlib import Path

from neurodev.core.specs import OrganismSpec, RunSpec, SeedSpec, TaskSpec
from neurodev.models.mlp import build_mlp_architecture
from neurodev.observability.run_layout import RunLayout


def test_run_layout_writes_complete_immutable_identity(tmp_path: Path) -> None:
    architecture = build_mlp_architecture("small")
    run_spec = RunSpec(
        run_id="run_test",
        experiment_id="SUP_STATIC_SMALL",
        organism=OrganismSpec("org_test", architecture),
        task=TaskSpec(
            task_id="FMNIST_STANDARD",
            family="fashion_mnist",
            view="standard",
            dataset_hash="dataset_hash",
            split_hash="split_hash",
        ),
        seeds=SeedSpec(1, 2, 3, 4, 5),
        config_hash="config_hash",
        command=("neurodev-train", "--config", "experiment.yaml"),
    )
    layout = RunLayout.create(tmp_path / "runs", run_spec.run_id)
    layout.write_identity(run_spec, {"experiment_id": "SUP_STATIC_SMALL"}, project_dir=tmp_path)
    manifest = json.loads(layout.manifest.read_text(encoding="utf-8"))
    assert manifest["run_id"] == "run_test"
    assert manifest["organism_id"] == "org_test"
    assert manifest["dataset_hash"] == "dataset_hash"
    assert manifest["split_hash"] == "split_hash"
    assert manifest["architecture_hash_initial"] == architecture.architecture_hash
    assert (layout.architectures / f"{architecture.architecture_hash}.json").is_file()
    assert layout.metrics.is_dir()
    assert layout.checkpoints.is_dir()

