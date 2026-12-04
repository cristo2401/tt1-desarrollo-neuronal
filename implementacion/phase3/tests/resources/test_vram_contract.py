from __future__ import annotations

import torch
from neurodev_phase2.models.dynamic_mlp import DynamicMLP

from neurodev_phase3.resources.vram import VRAMContract


def test_cpu_vram_contract_is_explicitly_non_limiting() -> None:
    contract = VRAMContract()
    model = DynamicMLP(2, 4, 2)
    allowed, tier, estimated = contract.mutation_preflight(torch.device("cpu"), model, 10_000)
    assert allowed
    assert tier == "CPU_NO_VRAM_LIMIT"
    assert estimated == 0
    assert contract.snapshot(torch.device("cpu")).total_bytes == 0


def test_vram_tiers_preserve_eight_gibibyte_reserve() -> None:
    contract = VRAMContract()
    assert contract.normal_soft_limit_gib == 8.0
    assert contract.high_headroom_limit_gib == 16.0
    assert contract.stress_limit_gib == 22.0
    assert contract.emergency_stop_gib == 24.0
    assert contract.minimum_free_reserve_gib == 8.0
