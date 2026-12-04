import importlib.util
from pathlib import Path

import pytest


def module(name):
    path = Path(__file__).resolve().parents[1] / f"tools/{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def test_hierarchical_interval_keeps_pairing_and_is_deterministic():
    analysis = module("analyze_discovery")
    groups = {"A": [0.1] * 4, "B": [0.1] * 4}
    result = analysis.hierarchical_interval(groups, repeats=1000, seed=7)
    assert result == analysis.hierarchical_interval(groups, repeats=1000, seed=7)
    assert result["bonferroni_percentile_interval"] == pytest.approx([0.1, 0.1])
    assert result["paired_lineages"] == 8
    assert result["nominal_interval_level"] == pytest.approx(1 - 0.05 / 7)


def test_partial_matrix_cannot_produce_final_analysis(tmp_path):
    from neurodev_galaxy2.revision13 import read_config

    config = Path(__file__).resolve().parents[1] / "configs/discovery_r1_3.json"
    protocol = read_config(config)
    with pytest.raises(ValueError, match="full fixed matrix"):
        module("analyze_discovery").analyze(tmp_path, protocol)
    with pytest.raises(ValueError, match="complete fixed matrix"):
        module("postfreeze_contexts").prepare(tmp_path, protocol, tmp_path / "contexts")


def test_pipeline_rejects_changed_analysis_code(tmp_path):
    from neurodev_galaxy2.contracts import canonical_sha256
    from neurodev_galaxy2.durability import save_json
    from neurodev_galaxy2.provenance import file_sha256, package_source_sha256

    tool = tmp_path / "tool.py"
    tool.write_text("original")
    protocol = {"example": 1}
    manifest = tmp_path / "freeze.json"
    save_json(
        manifest,
        {
            "config_sha256": canonical_sha256(protocol),
            "source_sha256": package_source_sha256(),
            "files": {"tool.py": file_sha256(tool)},
        },
    )
    pipeline = module("discovery_pipeline")
    pipeline.validate_tools(tmp_path, manifest, protocol)
    tool.write_text("modified")
    with pytest.raises(ValueError, match="analysis file changed"):
        pipeline.validate_tools(tmp_path, manifest, protocol)


def test_pipeline_propagates_failure_and_time_pause(tmp_path):
    import sys

    pipeline = module("discovery_pipeline")
    assert (
        pipeline.run_stage(
            [sys.executable, "-c", "raise SystemExit(3)"], tmp_path / "failure.log", 10, []
        )
        == 3
    )
    assert (
        pipeline.run_stage(
            [sys.executable, "-c", "import time; time.sleep(10)"], tmp_path / "pause.log", 0.05, []
        )
        == 2
    )
