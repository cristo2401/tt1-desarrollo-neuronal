"""Lineage-level analysis for the OptimizerUpdateIR search gate."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .atlas import AtlasStore
from .contracts import JsonValue, SearchMethod, as_json_mapping, canonical_json, canonical_sha256
from .protocol import gate_u_jobs, load_protocol


@dataclass(frozen=True, slots=True)
class _UpdateRun:
    seed: int
    method: SearchMethod
    qd_score: float
    coverage: float
    best_quality: float
    success: float
    source_tree_sha256: str
    certification_sha256: str
    champion_frozen_delta: float
    champion_safe: float
    campaign_config_sha256: str | None
    canonical: bool


def analyze_update_search_root(
    root: Path,
    *,
    output_path: Path | None = None,
    bootstrap_replicates: int = 10_000,
    bootstrap_seed: int = 62_021_731,
    campaign_config_path: Path | None = None,
) -> dict[str, JsonValue]:
    if bootstrap_replicates < 100:
        raise ValueError("bootstrap requires at least 100 replicates")
    paths = sorted(root.rglob("run.json"))
    if not paths:
        raise ValueError("no OptimizerUpdateIR search runs found")
    runs = [_load(path) for path in paths]
    identities = [(item.method, item.seed) for item in runs]
    if len(identities) != len(set(identities)):
        raise ValueError("update campaign contains duplicate lineages")
    source_hashes = {item.source_tree_sha256 for item in runs}
    if len(source_hashes) != 1:
        raise ValueError("update campaign mixes GALAXY.2 source snapshots")
    certification_hashes = {item.certification_sha256 for item in runs}
    if len(certification_hashes) != 1:
        raise ValueError("update campaign mixes OptimizerUpdateIR certifications")
    canonical_runs = [item for item in runs if item.canonical]
    campaign_hash: str | None = None
    if canonical_runs:
        if len(canonical_runs) != len(runs):
            raise ValueError("update campaign mixes smoke and canonical lineages")
        if campaign_config_path is None:
            raise ValueError("canonical update analysis requires the Gate-U config")
        protocol, campaign_hash = load_protocol(
            campaign_config_path,
            schema="phase5-galaxy2-gate-u-config-v2",
        )
        if {item.campaign_config_sha256 for item in runs} != {campaign_hash}:
            raise ValueError("update campaign is not linked to its preregistration")
        expected = {(item.seed, item.method) for item in gate_u_jobs(protocol)}
        observed_jobs = {(item.seed, item.method) for item in runs}
        if observed_jobs != expected:
            missing = len(expected - observed_jobs)
            unexpected = len(observed_jobs - expected)
            raise ValueError(
                f"update campaign differs from preregistration: {missing=} {unexpected=}"
            )
    grouped: dict[SearchMethod, list[_UpdateRun]] = {}
    for run in runs:
        grouped.setdefault(run.method, []).append(run)
    summaries: dict[str, JsonValue] = {
        method.value: {
            "lineages": len(items),
            "mean_qd_score": sum(item.qd_score for item in items) / len(items),
            "mean_coverage": sum(item.coverage for item in items) / len(items),
            "mean_best_quality": sum(item.best_quality for item in items) / len(items),
            "success_rate": sum(item.success for item in items) / len(items),
            "mean_champion_frozen_delta": sum(
                item.champion_frozen_delta for item in items
            )
            / len(items),
            "safe_champion_rate": sum(item.champion_safe for item in items) / len(items),
        }
        for method, items in sorted(grouped.items(), key=lambda pair: pair[0].value)
    }
    comparisons: dict[str, JsonValue] = {}
    primary = grouped.get(SearchMethod.MAP_ELITES)
    if primary is not None:
        for control in (
            SearchMethod.UNIFORM_RANDOM_P0,
            SearchMethod.AGING_EVOLUTION,
            SearchMethod.MAP_DESCRIPTOR_CONTROL,
        ):
            observed_control = grouped.get(control)
            if observed_control is not None:
                comparisons[f"MAP_ELITES_minus_{control.value}"] = _compare(
                    primary,
                    observed_control,
                    bootstrap_replicates,
                    bootstrap_seed + len(comparisons),
                )
    minimum = min(
        (
            len(grouped.get(method, []))
            for method in (
                SearchMethod.UNIFORM_RANDOM_P0,
                SearchMethod.AGING_EVOLUTION,
                SearchMethod.MAP_ELITES,
                SearchMethod.MAP_DESCRIPTOR_CONTROL,
            )
        ),
        default=0,
    )
    required_methods = (
        SearchMethod.UNIFORM_RANDOM_P0,
        SearchMethod.AGING_EVOLUTION,
        SearchMethod.MAP_ELITES,
        SearchMethod.MAP_DESCRIPTOR_CONTROL,
    )
    seed_sets = [{item.seed for item in grouped.get(method, [])} for method in required_methods]
    if canonical_runs and seed_sets and any(item != seed_sets[0] for item in seed_sets[1:]):
        raise ValueError("update methods do not contain the same seed matrix")
    attribution = minimum >= 20 and _attribution_pass(comparisons)
    primary = grouped.get(SearchMethod.MAP_ELITES, [])
    utility = _utility_analysis(primary, bootstrap_replicates, bootstrap_seed + 100)
    utility_pass = bool(utility["pass"])
    internal_pass = attribution and utility_pass
    payload: dict[str, JsonValue] = {
        "schema": "phase5-galaxy2-update-search-analysis-v1",
        "status": (
            "GATE_U_SEARCH_ATTRIBUTION_PASS_EXTERNAL_PENDING"
            if attribution
            else "UPDATE_SEARCH_ATTRIBUTION_NOT_ESTABLISHED"
            if minimum >= 20
            else "PILOT_UNDERPOWERED"
        ),
        "run_count": len(runs),
        "minimum_lineages_per_required_method": minimum,
        "method_summaries": summaries,
        "galaxy2_source_tree_sha256": next(iter(source_hashes)),
        "update_certification_sha256": next(iter(certification_hashes)),
        "campaign_config_sha256": campaign_hash,
        "paired_comparisons": comparisons,
        "bootstrap": {"replicates": bootstrap_replicates, "seed": bootstrap_seed},
        "unit_of_analysis": "SEARCH_LINEAGE",
        "gate_u_search_attribution_pass": attribution,
        "program_utility": utility,
        "gate_u_program_utility_pass": utility_pass,
        "gate_u_internal_pass": internal_pass,
        "gate_u_external_pass": False,
        "factorial_pass": False,
        "galaxy2_advance_allowed": False,
        "null_imputed": False,
        "confirmatory_claims_allowed": False,
    }
    payload["analysis_sha256"] = canonical_sha256(payload)
    if output_path is not None:
        _write_exclusive(output_path, canonical_json(payload) + "\n")
    return payload


def _load(path: Path) -> _UpdateRun:
    payload = as_json_mapping(json.loads(path.read_text()), "update search run")
    if payload.get("schema") != "phase5-galaxy2-update-search-lineage-v1":
        raise ValueError(f"unexpected update run schema: {path}")
    observed_hash = payload.get("run_sha256")
    unsigned = dict(payload)
    del unsigned["run_sha256"]
    if not isinstance(observed_hash, str) or canonical_sha256(unsigned) != observed_hash:
        raise ValueError(f"update run hash mismatch: {path}")
    if payload.get("architecture_cosearched") is not False or payload.get("advance_allowed") is not False:
        raise ValueError("update search violated its scientific boundary")
    status = payload.get("status")
    if status not in {"DISCOVERY_NOT_CONFIRMATORY", "TECHNICAL_SMOKE_ONLY"}:
        raise ValueError(f"incomplete update lineage: {path}")
    if payload.get("lineage_complete") is not True:
        raise ValueError(f"incomplete update lineage: {path}")
    if payload.get("common_random_panels") is not True:
        raise ValueError(f"update lineage lacks common random panels: {path}")
    if payload.get("frozen_or_external_outcomes_visible_to_search") is not False:
        raise ValueError("update search observed frozen outcomes")
    config = as_json_mapping(payload.get("config"), "update search config")
    if canonical_sha256(config) != payload.get("config_sha256"):
        raise ValueError("update search config hash mismatch")
    if status == "DISCOVERY_NOT_CONFIRMATORY":
        _validate_canonical_config(config, path)
    certification = payload.get("update_certification_sha256")
    if not isinstance(certification, str):
        raise TypeError("update certification hash is missing")
    expected_snapshot = AtlasStore(path.parent / "atlas").snapshot(
        dependency_lock_sha256=certification
    )
    if as_json_mapping(payload.get("atlas_snapshot"), "update atlas snapshot") != expected_snapshot:
        raise ValueError("update atlas snapshot mismatch")
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("update run contains no candidates")
    cells: dict[tuple[int, int], float] = {}
    best = -1e9
    champions: list[tuple[float, float, bool]] = []
    for raw in candidates:
        candidate = as_json_mapping(raw, "update candidate")
        descriptor = as_json_mapping(candidate.get("descriptor"), "update descriptor")
        cell = descriptor.get("cell")
        if not isinstance(cell, list) or len(cell) != 2:
            raise ValueError("update descriptor cell is invalid")
        raw_frozen = candidate.get("frozen")
        if raw_frozen is None:
            continue
        metrics = as_json_mapping(raw_frozen, "frozen update metrics")
        if metrics.get("locked_observed") is not True:
            raise ValueError("update frozen metrics are not marked locked-observed")
        quality = metrics.get("quality")
        frozen_delta = metrics.get("frozen_delta")
        if (
            isinstance(quality, (int, float))
            and not isinstance(quality, bool)
            and isinstance(frozen_delta, (int, float))
            and not isinstance(frozen_delta, bool)
        ):
            champions.append(
                (float(quality), float(frozen_delta), metrics.get("final_safe") is True)
            )
        if metrics.get("qualified") is True and metrics.get("final_safe") is True:
            quality = metrics.get("quality")
            if isinstance(quality, bool) or not isinstance(quality, (int, float)):
                raise TypeError("qualified update requires numeric quality")
            key = _integer(cell[0]), _integer(cell[1])
            value = float(quality)
            cells[key] = max(cells.get(key, -1e9), value)
            best = max(best, value)
    if not champions:
        raise ValueError(f"update lineage contains no post-freeze candidate: {path}")
    champion = max(champions, key=lambda item: item[0])
    return _UpdateRun(
        _integer(config.get("seed")),
        SearchMethod(_string(config.get("method"))),
        sum(max(0.0, value) for value in cells.values()) / 64.0,
        len(cells) / 64.0,
        best,
        float(best >= 0.02),
        _string(payload.get("galaxy2_source_tree_sha256")),
        _string(payload.get("update_certification_sha256")),
        champion[1],
        float(champion[2]),
        (
            None
            if payload.get("campaign_config_sha256") is None
            else _string(payload.get("campaign_config_sha256"))
        ),
        status == "DISCOVERY_NOT_CONFIRMATORY",
    )


def _best(candidate: dict[str, JsonValue]) -> dict[str, JsonValue]:
    for rung in ("long", "medium", "short"):
        value = candidate.get(rung)
        if value is not None:
            return as_json_mapping(value, "update metrics")
    raise ValueError("update candidate has no metrics")


def _compare(
    target: list[_UpdateRun],
    control: list[_UpdateRun],
    replicates: int,
    seed: int,
) -> dict[str, JsonValue]:
    left = {item.seed: item for item in target}
    right = {item.seed: item for item in control}
    seeds = sorted(set(left) & set(right))
    if not seeds:
        raise ValueError("update comparison has no paired lineages")
    payload: dict[str, JsonValue] = {"paired_lineages": len(seeds)}
    for metric in ("qd_score", "coverage", "best_quality", "success"):
        values = np.asarray(
            [getattr(left[item], metric) - getattr(right[item], metric) for item in seeds],
            dtype=np.float64,
        )
        generator = np.random.default_rng(seed + len(payload))
        indices = generator.integers(0, len(values), size=(replicates, len(values)))
        means = values[indices].mean(axis=1)
        payload[metric] = {
            "values": [float(value) for value in values],
            "mean": float(values.mean()),
            "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
        }
    return payload


def _attribution_pass(comparisons: dict[str, JsonValue]) -> bool:
    for key in (
        "MAP_ELITES_minus_UNIFORM_RANDOM_P0",
        "MAP_ELITES_minus_AGING_EVOLUTION",
        "MAP_ELITES_minus_MAP_DESCRIPTOR_CONTROL",
    ):
        comparison = comparisons.get(key)
        if not isinstance(comparison, dict):
            return False
        metric = comparison.get("qd_score")
        if not isinstance(metric, dict):
            return False
        ci = metric.get("ci95")
        if not isinstance(ci, list) or not ci or not isinstance(ci[0], (int, float)):
            return False
        if float(ci[0]) <= 0.0:
            return False
        mean = metric.get("mean")
        if not isinstance(mean, (int, float)) or isinstance(mean, bool) or float(mean) < 0.005:
            return False
    return True


def _utility_analysis(
    runs: list[_UpdateRun], replicates: int, seed: int
) -> dict[str, JsonValue]:
    if not runs:
        return {"pass": False, "reason": "NO_MAP_ELITES_RUNS"}
    values = np.asarray([item.champion_frozen_delta for item in runs], dtype=np.float64)
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(values), size=(replicates, len(values)))
    means = values[indices].mean(axis=1)
    ci_lower = float(np.quantile(means, 0.025))
    ci_upper = float(np.quantile(means, 0.975))
    ci: list[JsonValue] = [ci_lower, ci_upper]
    mean = float(values.mean())
    catastrophic = bool((values <= -0.02).any())
    all_safe = all(item.champion_safe == 1.0 for item in runs)
    return {
        "values": [float(value) for value in values],
        "mean": mean,
        "ci95": ci,
        "minimum_practical_effect": 0.01,
        "catastrophic_lineage": catastrophic,
        "all_champions_safe": all_safe,
        "pass": bool(ci_lower > 0.0 and mean >= 0.01 and not catastrophic and all_safe),
    }


def _validate_canonical_config(config: dict[str, JsonValue], path: Path) -> None:
    expected: dict[str, int] = {
        "maximum_proposals": 4096,
        "short_unique": 512,
        "short_steps": 64,
        "medium_top": 64,
        "medium_audit": 32,
        "medium_steps": 256,
        "medium_seeds": 3,
        "long_top": 8,
        "long_audit": 8,
        "long_steps": 1024,
        "long_seeds": 5,
    }
    for field, value in expected.items():
        if config.get(field) != value:
            raise ValueError(f"non-canonical {field} in {path}")


def _write_exclusive(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _integer(value: JsonValue) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("expected integer")
    return value


def _string(value: JsonValue) -> str:
    if not isinstance(value, str):
        raise TypeError("expected string")
    return value
