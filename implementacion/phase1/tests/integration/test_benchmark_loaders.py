from __future__ import annotations

from pathlib import Path

import pytest

from neurodev.tasks.benchmark_suite import BenchmarkSuiteRepository

PROJECT = Path(__file__).resolve().parents[2]
MANIFEST = PROJECT / "data" / "benchmark_suite_manifest.json"


@pytest.mark.data
@pytest.mark.parametrize(
    ("name", "expected_shape", "expected_classes"),
    [
        ("mnist", (1, 28, 28), 10),
        ("kmnist", (1, 28, 28), 10),
        ("k49", (1, 28, 28), 49),
        ("cifar10", (3, 32, 32), 10),
        ("cifar100", (3, 32, 32), 100),
    ],
)
def test_benchmark_suite_loaders(
    name: str, expected_shape: tuple[int, int, int], expected_classes: int
) -> None:
    if not MANIFEST.is_file():
        pytest.skip("the complementary benchmark suite has not been downloaded")
    repository = BenchmarkSuiteRepository(PROJECT / "data")
    dataset = repository.dataset(name, "sealed_test")  # type: ignore[arg-type]
    image, label = dataset[0]
    assert tuple(image.shape) == expected_shape
    assert 0 <= label.item() < expected_classes
    assert 0 <= image.min().item() <= image.max().item() <= 1


@pytest.mark.data
def test_cifar100_coarse_label_space_is_available() -> None:
    if not MANIFEST.is_file():
        pytest.skip("the complementary benchmark suite has not been downloaded")
    repository = BenchmarkSuiteRepository(PROJECT / "data")
    dataset = repository.dataset("cifar100", "sealed_test", cifar100_label_space="coarse")
    _, label = dataset[0]
    assert 0 <= label.item() < 20
