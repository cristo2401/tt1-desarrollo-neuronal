import importlib.util
from pathlib import Path

import pytest

from neurodev_galaxy2.durability import save_json


@pytest.fixture
def controller():
    path = Path(__file__).resolve().parents[1] / "tools/campaign_control.py"
    spec = importlib.util.spec_from_file_location("campaign_control", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_failure_not_hidden_by_zero_child_exit(controller, tmp_path):
    save_json(tmp_path / "status.json", {"invocation_outcomes": [{"status": "FAILED"}]})
    protocol = {"mechanisms": ["SET_COPY"], "methods": ["MAP_ELITES"], "replicates": 1}
    result, code = controller.final_status(tmp_path, protocol, 0, None)
    assert code == 1
    assert result["status"] == "FAILED_REQUIRES_INSPECTION"


def test_time_budget_is_pause_not_completion(controller, tmp_path):
    protocol = {"mechanisms": ["SET_COPY"], "methods": ["MAP_ELITES"], "replicates": 1}
    result, code = controller.final_status(tmp_path, protocol, -15, "SESSION_TIME_BUDGET")
    assert code == 2
    assert result["status"] == "PAUSED_RESUMABLE_NOT_COMPLETE"


def test_corrupt_run_never_counts_complete(controller, tmp_path):
    directory = tmp_path / "runs/000_SET_COPY_MAP_ELITES"
    directory.mkdir(parents=True)
    (directory / "run.json").write_text('{"revision":"GALAXY.2-R1.3"}')
    with pytest.raises(ValueError, match="invalid run hash"):
        controller.final_status(tmp_path, {}, 0, None)
