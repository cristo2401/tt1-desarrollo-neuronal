"""Métricas para controles conocidos de XAI estructural."""

from __future__ import annotations


def sign_accuracy(expected: tuple[int, ...], measured: tuple[float, ...]) -> float:
    if len(expected) != len(measured) or not expected:
        raise ValueError("expected and measured signs must be non-empty and aligned")
    observed = tuple(1 if value > 0 else -1 if value < 0 else 0 for value in measured)
    return sum(a == b for a, b in zip(expected, observed, strict=True)) / len(expected)


def ranking_accuracy(expected_order: tuple[str, ...], measured: dict[str, float]) -> float:
    if set(expected_order) != set(measured):
        raise ValueError("ranking controls and measurements differ")
    observed = tuple(sorted(measured, key=lambda key: (-measured[key], key)))
    concordant = sum(a == b for a, b in zip(expected_order, observed, strict=True))
    return concordant / len(expected_order)
