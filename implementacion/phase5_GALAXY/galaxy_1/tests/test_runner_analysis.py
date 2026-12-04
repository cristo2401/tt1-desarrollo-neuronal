from __future__ import annotations

from pathlib import Path

import pytest
import torch

from neurodev_galaxy1.analysis import analyze_campaign
from neurodev_galaxy1.runner import Galaxy1Config, load_config, write_campaign


def test_locked_config_loads() -> None:
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "discovery.json")
    assert len(config.evaluation_seeds) == 8
    assert config.grammar_samples_per_layout == 1_000


@pytest.mark.slow
def test_tiny_campaign_analysis_roundtrip(tmp_path: Path) -> None:
    config = Galaxy1Config(
        evaluation_seeds=(91,),
        pairs_per_split=1,
        batch_size=2,
        updates=1,
        evaluation_interval=1,
        grammar_samples_per_layout=5,
        bootstrap_replicates=20,
    )
    root = tmp_path / "run"
    campaign = write_campaign(root, config, device=torch.device("cpu"))
    assert campaign["counts"]["cells"] == 28
    analysis = analyze_campaign(root / "campaign.json", output_path=root / "analysis.json")
    assert analysis["observed_cells"] == 28
    with pytest.raises(FileExistsError):
        write_campaign(root, config, device=torch.device("cpu"))
