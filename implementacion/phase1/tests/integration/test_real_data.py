from pathlib import Path

import pytest

from neurodev.tasks.audit import audit_fashion_mnist
from neurodev.tasks.fashion_mnist import FashionMNISTRepository

PROJECT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT / "data" / "fashion-mnist"
SPLIT_MANIFEST = DATA_DIR / "splits" / "seed_20260819.json"


@pytest.mark.data
def test_downloaded_fashion_mnist_and_real_splits_are_auditable() -> None:
    if not SPLIT_MANIFEST.is_file():
        pytest.skip("Fashion-MNIST has not been downloaded")
    report = audit_fashion_mnist(FashionMNISTRepository(DATA_DIR, SPLIT_MANIFEST))
    assert report["dataset_hash"] == (
        "3c47d47f22711f103a263627a001f78b26c9147e49e7d350abef4bbea6d654f2"
    )
    assert report["split_hash"] == (
        "8dd8dc69f28a23f093b3a13775e1a4666dd4ba2c9af748367987a937e87d3183"
    )
    assert report["splits"]["train"]["examples"] == 42_000
    assert report["splits"]["sealed_test"]["examples"] == 10_000

