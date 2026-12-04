"""Common multi-fidelity promotion with prospective audit propensities."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .contracts import JsonValue, Rung


@dataclass(frozen=True, slots=True)
class PromotionCandidate:
    canonical_sha256: str
    quality: float
    cell: tuple[int, int]


@dataclass(frozen=True, slots=True)
class PromotionRecord:
    canonical_sha256: str
    source_rung: Rung
    target_rung: Rung
    reason: str
    propensity: float
    reproduction_eligible: bool

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "canonical_sha256": self.canonical_sha256,
            "source_rung": self.source_rung.value,
            "target_rung": self.target_rung.value,
            "reason": self.reason,
            "propensity": self.propensity,
            "reproduction_eligible": self.reproduction_eligible,
        }


def select_medium(
    candidates: list[PromotionCandidate],
    *,
    global_top: int = 32,
    niche_top: int = 32,
    audit_count: int = 32,
    seed: int,
) -> tuple[PromotionRecord, ...]:
    if len({item.canonical_sha256 for item in candidates}) != len(candidates):
        raise ValueError("promotion candidates must be unique")
    ranked = sorted(candidates, key=_rank_key, reverse=True)
    selected: list[PromotionCandidate] = ranked[: min(global_top, len(ranked))]
    selected_hashes = {item.canonical_sha256 for item in selected}
    best_by_cell: dict[tuple[int, int], PromotionCandidate] = {}
    for item in ranked:
        if item.canonical_sha256 in selected_hashes:
            continue
        best_by_cell.setdefault(item.cell, item)
    for item in sorted(best_by_cell.values(), key=_rank_key, reverse=True):
        if len(selected) >= global_top + niche_top:
            break
        selected.append(item)
        selected_hashes.add(item.canonical_sha256)
    for item in ranked:
        if len(selected) >= global_top + niche_top:
            break
        if item.canonical_sha256 not in selected_hashes:
            selected.append(item)
            selected_hashes.add(item.canonical_sha256)
    records = [
        PromotionRecord(
            item.canonical_sha256,
            Rung.SHORT,
            Rung.MEDIUM,
            "QUALITY_OR_NICHE",
            1.0,
            True,
        )
        for item in selected
    ]
    remaining = [item for item in candidates if item.canonical_sha256 not in selected_hashes]
    audited = _uniform_sample(remaining, audit_count, seed)
    propensity = 1.0 if not remaining else min(audit_count, len(remaining)) / len(remaining)
    records.extend(
        PromotionRecord(
            item.canonical_sha256,
            Rung.SHORT,
            Rung.MEDIUM,
            "RANDOM_REJECT_AUDIT",
            propensity,
            False,
        )
        for item in audited
    )
    return tuple(records)


def select_long(
    candidates: list[PromotionCandidate],
    *,
    top_count: int = 8,
    audit_count: int = 8,
    seed: int,
) -> tuple[PromotionRecord, ...]:
    if len({item.canonical_sha256 for item in candidates}) != len(candidates):
        raise ValueError("promotion candidates must be unique")
    ranked = sorted(candidates, key=_rank_key, reverse=True)
    top = ranked[: min(top_count, len(ranked))]
    top_hashes = {item.canonical_sha256 for item in top}
    remaining = [item for item in candidates if item.canonical_sha256 not in top_hashes]
    audited = _uniform_sample(remaining, audit_count, seed)
    propensity = 1.0 if not remaining else min(audit_count, len(remaining)) / len(remaining)
    return tuple(
        [
            PromotionRecord(
                item.canonical_sha256,
                Rung.MEDIUM,
                Rung.LONG,
                "QUALITY",
                1.0,
                True,
            )
            for item in top
        ]
        + [
            PromotionRecord(
                item.canonical_sha256,
                Rung.MEDIUM,
                Rung.LONG,
                "RANDOM_REJECT_AUDIT",
                propensity,
                False,
            )
            for item in audited
        ]
    )


def _uniform_sample(
    candidates: list[PromotionCandidate], count: int, seed: int
) -> list[PromotionCandidate]:
    if count < 0 or seed < 0:
        raise ValueError("sample count and seed cannot be negative")
    if not candidates or count == 0:
        return []
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(candidates), generator=generator)[: min(count, len(candidates))]
    return [candidates[int(index.item())] for index in order]


def _rank_key(item: PromotionCandidate) -> tuple[float, str]:
    return item.quality, item.canonical_sha256
