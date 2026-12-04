from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from neurodev_phase5sol1.arena import Capability, CapabilityDataset, DiscoverySplit

from neurodev_galaxy0.analysis import analyze_campaign
from neurodev_galaxy0.contracts import ActionKind, Galaxy0Config
from neurodev_galaxy0.experiment import paired_batch_schedule, run_trial
from neurodev_galaxy0.runner import load_config, write_campaign


def test_paired_trial_is_deterministic() -> None:
    config = Galaxy0Config(
        discovery_seeds=(1,),
        evaluation_seeds=(2,),
        pairs_per_split=2,
        batch_size=4,
        updates=2,
        evaluation_interval=1,
        controller_epochs=2,
        ensemble_size=1,
        minimum_action_support=1,
        bootstrap_replicates=10,
    )
    datasets = {
        split: CapabilityDataset(
            split,
            generation_seed=44,
            pairs_per_capability=2,
            capabilities=(Capability.DISTANT_BINDING,),
        )
        for split in (
            DiscoverySplit.TRAIN,
            DiscoverySplit.ACQUISITION_REPORT,
            DiscoverySplit.FROZEN_INFERENCE,
        )
    }
    schedule = paired_batch_schedule(datasets[DiscoverySplit.TRAIN], updates=2, batch_size=4, seed=3)
    left = run_trial(
        ActionKind.NOOP,
        datasets[DiscoverySplit.TRAIN],
        datasets[DiscoverySplit.ACQUISITION_REPORT],
        datasets[DiscoverySplit.FROZEN_INFERENCE],
        schedule,
        model_seed=9,
        device=torch.device("cpu"),
        config=config,
    )
    right = run_trial(
        ActionKind.NOOP,
        datasets[DiscoverySplit.TRAIN],
        datasets[DiscoverySplit.ACQUISITION_REPORT],
        datasets[DiscoverySplit.FROZEN_INFERENCE],
        schedule,
        model_seed=9,
        device=torch.device("cpu"),
        config=config,
    )
    assert left == right


def test_locked_config_loads() -> None:
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "discovery.json")
    assert config.updates == 64
    assert len(config.discovery_seeds) == 10


@pytest.mark.slow
def test_tiny_campaign_roundtrip(tmp_path: Path) -> None:
    config = Galaxy0Config(
        discovery_seeds=(31,),
        evaluation_seeds=(41,),
        pairs_per_split=1,
        batch_size=2,
        updates=2,
        evaluation_interval=1,
        controller_epochs=3,
        ensemble_size=1,
        minimum_action_support=1,
        bootstrap_replicates=20,
    )
    output = tmp_path / "run"
    payload = write_campaign(output, config, device=torch.device("cpu"))
    assert payload["counts"]["condition_cells"] == 40
    analysis = analyze_campaign(output / "campaign.json", output_path=output / "analysis.json")
    assert analysis["observed_cells"] == 40
    with pytest.raises(FileExistsError):
        write_campaign(output, config, device=torch.device("cpu"))
    json.loads((output / "analysis.json").read_text())
