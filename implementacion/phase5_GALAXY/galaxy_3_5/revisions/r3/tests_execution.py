"""Technical E1 tests do not add scientific fits or modify the initial freeze."""
import torch
from neurodev_galaxy2.durability import load_json, load_checkpoint
from galaxy35r3.common import put
from galaxy35r3 import training
from tests.test_revision import dataset  # noqa: F401
import execution_parallel as execution


def test_execution_routing_preserves_exact_fit(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(training, "EPOCHS", 3)
    direct = tmp_path / "direct"
    monkeypatch.setattr(training, "ART", direct)
    put(direct / "freeze.json", {"fixture": True})
    expected = training.fit("D_ATTN", 1, 3511, dataset, "cpu", float("inf"), lambda: False)
    routed = tmp_path / "routed"
    monkeypatch.setattr(training, "ART", routed)
    monkeypatch.setattr(execution, "ART", routed)
    monkeypatch.setattr(execution, "_domain", dataset)
    monkeypatch.setattr(execution, "_device", "cpu")
    put(routed / "freeze.json", {"fixture": True})
    public = {"coordinator_owned": True}
    put(routed / "fit_ledger.json", public)
    actual = execution.routed_fit(("D_ATTN", 1, 3511, float("inf")))
    assert expected["predictions_pp"] == actual["predictions_pp"]
    a = load_checkpoint(direct / "fits/D_ATTN_fold1_seed3511/checkpoint.json", device=torch.device("cpu"))
    b = load_checkpoint(routed / "fits/D_ATTN_fold1_seed3511/checkpoint.json", device=torch.device("cpu"))
    assert all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())
    assert load_json(routed / "fit_ledger.json") == public
    assert load_json(routed / "worker_ledgers/D_ATTN_fold1_seed3511.json")["fits"]["D_ATTN_fold1_seed3511"]["status"] == "COMPLETE"
