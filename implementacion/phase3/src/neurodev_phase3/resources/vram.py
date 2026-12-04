"""Presupuesto de VRAM con reserva explícita y preflight de mutaciones."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

GIB = 1024**3


@dataclass(frozen=True, slots=True)
class VRAMSnapshot:
    allocated_bytes: int
    reserved_bytes: int
    peak_allocated_bytes: int
    free_bytes: int
    total_bytes: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class VRAMContract:
    """Normal 8 GiB, holgura 16, estrés 22, emergencia 24 y reserva de 8 GiB."""

    normal_soft_limit_gib: float = 8.0
    high_headroom_limit_gib: float = 16.0
    stress_limit_gib: float = 22.0
    emergency_stop_gib: float = 24.0
    minimum_free_reserve_gib: float = 8.0

    def __post_init__(self) -> None:
        limits = (
            self.normal_soft_limit_gib,
            self.high_headroom_limit_gib,
            self.stress_limit_gib,
            self.emergency_stop_gib,
        )
        if tuple(sorted(limits)) != limits or limits[0] <= 0:
            raise ValueError("VRAM tiers must be positive and ordered")
        if self.minimum_free_reserve_gib <= 0:
            raise ValueError("VRAM reserve must be positive")

    def snapshot(self, device: torch.device) -> VRAMSnapshot:
        if device.type != "cuda":
            return VRAMSnapshot(0, 0, 0, 0, 0)
        free, total = torch.cuda.mem_get_info(device)
        return VRAMSnapshot(
            allocated_bytes=int(torch.cuda.memory_allocated(device)),
            reserved_bytes=int(torch.cuda.memory_reserved(device)),
            peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
            free_bytes=int(free),
            total_bytes=int(total),
        )

    def mutation_preflight(
        self,
        device: torch.device,
        model: nn.Module,
        estimated_parameters_after: int,
    ) -> tuple[bool, str, int]:
        """Conservador: modelo activo + candidato + AdamW candidato + shadow."""
        if device.type != "cuda":
            return True, "CPU_NO_VRAM_LIMIT", 0
        snapshot = self.snapshot(device)
        bytes_per_parameter = next(model.parameters()).element_size()
        candidate_bytes = estimated_parameters_after * bytes_per_parameter
        # candidato (1x), AdamW moments (2x) y un margen de activaciones/validación (1x)
        estimated_peak = snapshot.allocated_bytes + 4 * candidate_bytes
        emergency = int(self.emergency_stop_gib * GIB)
        reserve = int(self.minimum_free_reserve_gib * GIB)
        usable_from_total = max(0, snapshot.total_bytes - reserve)
        limit = min(emergency, usable_from_total)
        if estimated_peak > limit:
            return False, "VRAM_RESERVE_OR_EMERGENCY_LIMIT", estimated_peak
        tier = (
            "NORMAL"
            if estimated_peak <= int(self.normal_soft_limit_gib * GIB)
            else "HIGH_HEADROOM"
            if estimated_peak <= int(self.high_headroom_limit_gib * GIB)
            else "STRESS"
        )
        return True, tier, estimated_peak

    def to_dict(self) -> dict[str, float]:
        return asdict(self)
