from __future__ import annotations

from pathlib import Path

import torch

from neurodev_phase5sol.arena import ArenaSplit, PrimitiveArena
from neurodev_phase5sol.pilot import (
    ArenaPilotConfig,
    PilotCondition,
    arena_features,
    build_pilot_model,
    pilot_forward,
    run_arena_pilot,
)


def test_arena_features_preserve_instruction_sequence_contract() -> None:
    arena = PrimitiveArena(samples_per_program=4)
    dataset = arena.dataset(ArenaSplit.TRAIN_DISCOVERY)
    samples = [dataset[index] for index in range(2)]
    batch = {
        name: torch.stack([sample[name] for sample in samples]) for name in samples[0]
    }
    values = arena_features(batch, arena, torch.device("cpu"))
    interface = build_pilot_model(
        arena, PilotCondition.SOL_FULL_T2, seed=7, device=torch.device("cpu")
    ).interface_specs["primitive_arena"]
    assert values.shape == (2, interface.input_features)
    assert interface.length == arena.instruction_schema.max_steps


def test_tiny_pilot_writes_auditable_artifacts_without_memory_or_external_data(
    tmp_path: Path,
) -> None:
    output = tmp_path / "pilot.json"
    result = run_arena_pilot(
        seed=50999,
        condition=PilotCondition.SOL_FULL_T2,
        output_path=output,
        device=torch.device("cpu"),
        config=ArenaPilotConfig(steps=3, batch_size=16, evaluation_batch_size=256),
    )
    assert output.exists()
    assert output.with_suffix(".pt").exists()
    assert output.with_suffix(".pt.sha256.json").exists()
    assert result["status"] == "TECHNICAL_DISCOVERY_ONLY"
    assert result["integrity"]["frozen_eval_unchanged"] is True
    assert result["integrity"]["legacy_data_loaded"] is False
    assert result["integrity"]["new_external_data_loaded"] is False
    assert result["integrity"]["memory_writes"] == 0
    assert result["arena_audit"]["zero_graph_overlap"] is True
    assert result["training_objective"]["revision"] == (
        "CAUSALLY_ISOLATED_CONSERVATIVE_CORRECTION_V12"
    )


def test_no_pattern_sham_removes_pattern_tokens_from_the_recycler_bank() -> None:
    arena = PrimitiveArena(samples_per_program=4)
    model = build_pilot_model(
        arena,
        PilotCondition.SOL_NO_PATTERN_SHAM,
        seed=50998,
        device=torch.device("cpu"),
    )
    batch = next(iter(torch.utils.data.DataLoader(
        arena.dataset(ArenaSplit.TRAIN_DISCOVERY), batch_size=4
    )))
    values = arena_features(batch, arena, torch.device("cpu"))
    output = pilot_forward(
        model,
        "primitive_arena",
        values,
        PilotCondition.SOL_NO_PATTERN_SHAM,
    )
    assert torch.count_nonzero(output.patterns) == 0
    assert torch.count_nonzero(output.audit.pattern_rms) == 0
