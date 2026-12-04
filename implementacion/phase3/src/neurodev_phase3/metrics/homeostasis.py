"""Métricas homeostáticas puras y auditables."""

from __future__ import annotations


def structural_volatility(distances: tuple[float, ...], lifetime_steps: int) -> float:
    if lifetime_steps <= 0:
        raise ValueError("lifetime steps must be positive")
    return sum(distances) / lifetime_steps


def oscillation_rate(actions: tuple[tuple[str, str, int], ...], window: int) -> float:
    structural = [action for action in actions if action[0] != "NOOP"]
    if not structural:
        return 0.0
    oscillations = 0
    for index, (action, module, step) in enumerate(structural):
        for previous, previous_module, previous_step in structural[:index]:
            if previous_module != module or step - previous_step > window:
                continue
            growth_then_reduction = previous in {"WIDEN", "ADD_BLOCK"} and action in {
                "MARK_DORMANT",
                "PRUNE_COMPACT",
            }
            reduction_then_growth = previous in {"MARK_DORMANT", "PRUNE_COMPACT"} and action in {
                "WIDEN",
                "ADD_BLOCK",
            }
            if growth_then_reduction or reduction_then_growth:
                oscillations += 1
                break
    return oscillations / len(structural)


def maturation_yield(born: int, matured: int) -> float:
    return 0.0 if born == 0 else matured / born


def destructive_prune_rate(accepted_prunes: int, destructive_prunes: int) -> float:
    return 0.0 if accepted_prunes == 0 else destructive_prunes / accepted_prunes


def rollback_rate(proposals: int, rollbacks: int) -> float:
    return 0.0 if proposals == 0 else rollbacks / proposals


def budget_pressure(active: float, hard_cap: float) -> float:
    if hard_cap <= 0:
        raise ValueError("hard cap must be positive")
    return active / hard_cap
