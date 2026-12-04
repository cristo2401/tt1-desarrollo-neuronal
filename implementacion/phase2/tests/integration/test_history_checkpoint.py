from __future__ import annotations

from pathlib import Path

import torch
from conftest import mlp_state

from neurodev_phase2.development.actions import PruneKind, StructuralAction
from neurodev_phase2.development.checkpoint import (
    load_checkpoint_payload,
    restore_structural_checkpoint,
    save_structural_checkpoint,
)
from neurodev_phase2.development.engine import StructuralEngine
from neurodev_phase2.development.proposals import MutationProposal
from neurodev_phase2.development.transaction import OrganismState
from neurodev_phase2.models.dynamic_mlp import DynamicMLP


def test_checkpoint_roundtrip_after_widen_and_prune(tmp_path: Path) -> None:
    engine = StructuralEngine(mlp_state(), history_dir=tmp_path / "history")
    shadow = torch.randn(5, 16, dtype=torch.float64)
    widened = engine.mutate(
        MutationProposal("widen", StructuralAction.WIDEN, "hidden", new_size=12), shadow
    )
    assert widened.committed
    widen_path = tmp_path / "widen.pt"
    save_structural_checkpoint(widen_path, engine.state)
    widen_payload = load_checkpoint_payload(widen_path)
    assert widen_payload["architecture_hash"] == widened.architecture_hash_after
    restored_model = DynamicMLP(16, 12, 3).double()
    restored_optimizer = torch.optim.AdamW(restored_model.parameters())
    restored_state = OrganismState(
        restored_model,
        restored_optimizer,
        engine.state.architecture,
    )
    restore_structural_checkpoint(widen_path, restored_state)
    assert restored_state.widen_records["hidden"].original_width == 8
    assert all(
        torch.equal(expected, actual)
        for expected, actual in zip(
            engine.state.model.state_dict().values(),
            restored_state.model.state_dict().values(),
            strict=True,
        )
    )
    pruned = engine.mutate(
        MutationProposal(
            "prune",
            StructuralAction.PRUNE,
            "hidden",
            prune_kind=PruneKind.EXACT_MERGE,
        ),
        shadow,
    )
    assert pruned.committed
    prune_path = tmp_path / "prune.pt"
    save_structural_checkpoint(prune_path, engine.state)
    prune_payload = load_checkpoint_payload(prune_path)
    assert prune_payload["architecture_hash"] == pruned.architecture_hash_after
    assert prune_payload["widen_records"] == {}
    assert (tmp_path / "history" / "architecture_v001.json").is_file()
    assert (tmp_path / "history" / "architecture_v002.json").is_file()
