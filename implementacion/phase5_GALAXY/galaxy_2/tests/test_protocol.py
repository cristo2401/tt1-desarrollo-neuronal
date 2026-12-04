from __future__ import annotations

from pathlib import Path

from neurodev_galaxy2.protocol import (
    gate_s_jobs,
    gate_u_jobs,
    load_protocol,
    static_control_scope,
)


def test_preregistered_campaign_manifests_are_exact_and_collision_free() -> None:
    root = Path(__file__).resolve().parents[1]
    gate_s, gate_s_sha = load_protocol(
        root / "configs/gate_s_discovery.json",
        schema="phase5-galaxy2-gate-s-config-v2",
    )
    gate_u, gate_u_sha = load_protocol(
        root / "configs/gate_u_discovery.json",
        schema="phase5-galaxy2-gate-u-config-v2",
    )
    jobs_s = gate_s_jobs(gate_s)
    jobs_u = gate_u_jobs(gate_u)
    assert len(gate_s_sha) == len(gate_u_sha) == 64
    assert len(jobs_s) == 288
    assert len({(item.seed, item.method, item.mechanism) for item in jobs_s}) == 288
    assert len(jobs_u) == 144
    assert len({(item.seed, item.method) for item in jobs_u}) == 144


def test_gate_s_seed_is_mechanism_specific_but_method_paired() -> None:
    root = Path(__file__).resolve().parents[1]
    payload, _ = load_protocol(
        root / "configs/gate_s_discovery.json",
        schema="phase5-galaxy2-gate-s-config-v2",
    )
    jobs = gate_s_jobs(payload)
    by_seed: dict[int, set[str]] = {}
    for item in jobs:
        by_seed.setdefault(item.seed, set()).add(item.mechanism.value)
    assert len(by_seed) == 48
    assert all(len(mechanisms) == 1 for mechanisms in by_seed.values())
    assert all(sum(item.seed == seed for item in jobs) == 6 for seed in by_seed)


def test_r1_2_sequential_manifest_is_balanced_and_uses_new_seeds() -> None:
    root = Path(__file__).resolve().parents[1]
    payload, _ = load_protocol(
        root / "configs/gate_s_discovery_r1_2.json",
        schema="phase5-galaxy2-gate-s-config-v2",
    )
    interim = gate_s_jobs(payload, stage="interim")
    full = gate_s_jobs(payload, stage="full")
    assert len(interim) == 144
    assert len(full) == 288
    assert set(interim).issubset(set(full))
    assert all(item.seed >= 620221001 for item in full)
    assert static_control_scope(payload) == "FROZEN_CHAMPION_ONLY"
    counts: dict[str, int] = {}
    for item in interim:
        counts[item.method.value] = counts.get(item.method.value, 0) + 1
    assert set(counts.values()) == {24}
    assert len({item.mechanism for item in interim}) == 12


def test_r1_2_schedule_reaches_multiple_mechanisms_before_second_replicate() -> None:
    root = Path(__file__).resolve().parents[1]
    payload, _ = load_protocol(
        root / "configs/gate_s_discovery_r1_2.json",
        schema="phase5-galaxy2-gate-s-config-v2",
    )
    jobs = gate_s_jobs(payload, stage="interim")
    first_replicate = jobs[:72]
    assert len({item.mechanism for item in first_replicate}) == 12
    assert len({item.seed for item in first_replicate}) == 12
