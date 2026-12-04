from __future__ import annotations

import pytest

from neurodev_phase5sol1.memory_pilot import (
    MemoryCondition,
    MemoryPilotConfig,
    run_memory_pilot,
    write_memory_pilot,
)


@pytest.mark.parametrize(
    "condition",
    [MemoryCondition.EPISODIC, MemoryCondition.STATELESS, MemoryCondition.SHUFFLED_STATE],
)
def test_tiny_memory_pilot_is_frozen_paired_and_json_safe(condition: MemoryCondition) -> None:
    payload = run_memory_pilot(
        seed=31,
        condition=condition,
        device="cpu",
        config=MemoryPilotConfig(
            pairs=2,
            batch_size=4,
            acquisition_updates=1,
            recovery_updates=1,
            evaluation_interval=1,
        ),
    )
    assert payload["frozen_state_sha256_before"] == payload["frozen_state_sha256_after"]
    assert payload["confirmatory_claims_allowed"] is False
    assert payload["external_suite_accessed"] is False
    recovery = payload["recovery"]
    assert isinstance(recovery, dict)
    assert len(recovery["fresh_body_pair_sha256"]) == 64


def test_memory_config_rejects_invalid_values() -> None:
    with pytest.raises(ValueError):
        MemoryPilotConfig(pairs=0)


def test_memory_writer_is_atomic_and_refuses_overwrite(tmp_path) -> None:  # type: ignore[no-untyped-def]
    config = MemoryPilotConfig(
        pairs=1,
        batch_size=2,
        acquisition_updates=1,
        recovery_updates=1,
        evaluation_interval=1,
    )
    path, digest = write_memory_pilot(
        tmp_path,
        seed=32,
        condition=MemoryCondition.EPISODIC,
        device="cpu",
        config=config,
    )
    assert path.exists()
    assert len(digest) == 64
    with pytest.raises(FileExistsError):
        write_memory_pilot(
            tmp_path,
            seed=32,
            condition=MemoryCondition.EPISODIC,
            device="cpu",
            config=config,
        )
