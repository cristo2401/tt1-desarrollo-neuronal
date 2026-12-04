"""Carga fija de las cuatro familias supervisadas no selladas."""

from __future__ import annotations

from pathlib import Path

from neurodev_phase365.data import FamilyDataset, IndexBatchStream

SUPERVISED_FAMILIES = ("text20", "har", "k49lt", "cifar100")


def load_families(data_root: Path) -> dict[str, FamilyDataset]:
    return {
        name: FamilyDataset.load(name, data_root / name / "manifest.json")
        for name in SUPERVISED_FAMILIES
    }


__all__ = ["SUPERVISED_FAMILIES", "FamilyDataset", "IndexBatchStream", "load_families"]
