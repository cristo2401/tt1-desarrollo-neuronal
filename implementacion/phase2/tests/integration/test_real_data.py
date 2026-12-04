from pathlib import Path

import pytest

from neurodev_phase2.cli.validate_engine import validate_real_fashion_mnist

PHASE1 = Path(__file__).resolve().parents[3] / "phase1"
DATA_DIR = PHASE1 / "data" / "fashion-mnist"


@pytest.mark.data
def test_real_fashion_validation_widen_is_safe() -> None:
    if not (DATA_DIR / "splits" / "seed_20260819.json").is_file():
        pytest.skip("Fashion-MNIST has not been downloaded")
    report = validate_real_fashion_mnist(DATA_DIR, batch_size=32)
    assert report["status"] == "PASSED"
    assert report["split"] == "validation"
    assert report["prediction_agreement"] == 1.0
    assert report["optimizer_dry_step"] == "PASSED"
    assert report["optimizer_state_valid"] is True
    assert report["parameters_updated_on_copy"] is True
