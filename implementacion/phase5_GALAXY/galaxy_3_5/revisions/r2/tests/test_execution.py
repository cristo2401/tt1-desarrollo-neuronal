from concurrent.futures import ThreadPoolExecutor

from neurodev_galaxy2.durability import load_json


def test_ledger_serializes_concurrent_reservations(tmp_path, monkeypatch):
    from galaxy35r2 import learning
    from galaxy35r2.execution import ledger_aware_lock

    monkeypatch.setattr(learning, "ART", tmp_path)
    monkeypatch.setattr(learning, "worker_lock", ledger_aware_lock)

    def reserve(i):
        learning.reserve_fit("technical_" + str(i), "test")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(reserve, range(40)))
    ledger = load_json(tmp_path / "learning/fit_ledger.json")
    assert len(ledger["fits"]) == 40
