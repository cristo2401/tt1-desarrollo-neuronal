"""Strict, lineage-level analysis for GALAXY.2 search campaigns."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .atlas import AtlasStore
from .contracts import JsonValue, SearchMethod, as_json_mapping, canonical_json, canonical_sha256
from .protocol import gate_s_jobs, load_protocol


class AnalysisError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class _RunScore:
    seed: int
    method: SearchMethod
    mechanism: str
    stratum: str
    qd_score: float
    coverage: float
    qualified_discovery: float
    best_quality: float
    champion_frozen_delta: float
    champion_safe: float
    champion_static_control_margin: float
    champion_resource_match: float
    dependency_lock_sha256: str
    source_tree_sha256: str
    campaign_config_sha256: str | None
    canonical: bool

    @property
    def pair_key(self) -> tuple[int, str, str]:
        return self.seed, self.mechanism, self.stratum


def analyze_search_root(
    root: Path,
    *,
    output_path: Path | None = None,
    bootstrap_replicates: int = 10_000,
    bootstrap_seed: int = 62_020_731,
    campaign_config_path: Path | None = None,
) -> dict[str, JsonValue]:
    if bootstrap_replicates < 100 or bootstrap_seed < 0:
        raise ValueError("bootstrap requires at least 100 replicates and a nonnegative seed")
    paths = sorted(root.rglob("run.json"))
    if not paths:
        raise AnalysisError("no GALAXY.2 search lineage artifacts found")
    runs = [_load_run(path) for path in paths]
    identities = [(item.method, item.pair_key) for item in runs]
    if len(identities) != len(set(identities)):
        raise AnalysisError("campaign contains duplicate search lineages")
    dependency_hashes = {item.dependency_lock_sha256 for item in runs}
    if len(dependency_hashes) != 1:
        raise AnalysisError("campaign mixes R2 dependency locks")
    source_hashes = {item.source_tree_sha256 for item in runs}
    if len(source_hashes) != 1:
        raise AnalysisError("campaign mixes GALAXY.2 source snapshots")
    canonical_runs = [item for item in runs if item.canonical]
    campaign_hash: str | None = None
    analysis_stage = "PILOT"
    sequential_revision = False
    if canonical_runs:
        if len(canonical_runs) != len(runs):
            raise AnalysisError("campaign mixes smoke and canonical lineages")
        if campaign_config_path is None:
            raise AnalysisError("canonical analysis requires the preregistered Gate-S config")
        protocol, campaign_hash = load_protocol(
            campaign_config_path,
            schema="phase5-galaxy2-gate-s-config-v2",
        )
        observed_hashes = {item.campaign_config_sha256 for item in runs}
        if observed_hashes != {campaign_hash}:
            raise AnalysisError("campaign is not linked to the supplied Gate-S preregistration")
        expected_full = {
            (item.seed, item.method, item.mechanism.value, item.stratum.value)
            for item in gate_s_jobs(protocol)
        }
        observed = {(item.seed, item.method, item.mechanism, item.stratum) for item in runs}
        sequential_revision = protocol.get("revision") == "GALAXY.2-R1.2-SEQUENTIAL"
        expected_interim = (
            {
                (item.seed, item.method, item.mechanism.value, item.stratum.value)
                for item in gate_s_jobs(protocol, stage="interim")
            }
            if sequential_revision
            else set()
        )
        if observed == expected_full:
            analysis_stage = "FULL"
        elif sequential_revision and observed == expected_interim:
            analysis_stage = "INTERIM"
        else:
            expected = expected_interim if len(observed) <= len(expected_interim) else expected_full
            missing = len(expected - observed)
            unexpected = len(observed - expected)
            raise AnalysisError(
                f"campaign matrix differs from preregistration: {missing=} {unexpected=}"
            )
    grouped: dict[SearchMethod, list[_RunScore]] = {}
    for item in runs:
        grouped.setdefault(item.method, []).append(item)
    paired_key_sets = {
        method: {item.pair_key for item in items} for method, items in grouped.items()
    }
    summaries: dict[str, JsonValue] = {
        method.value: _method_summary(items)
        for method, items in sorted(grouped.items(), key=lambda pair: pair[0].value)
    }
    comparisons: dict[str, JsonValue] = {}
    primary = SearchMethod.MAP_ELITES
    for control in (
        SearchMethod.UNIFORM_RANDOM_P0,
        SearchMethod.RANDOM_MUTATION_WALK,
        SearchMethod.AGING_EVOLUTION,
        SearchMethod.MAP_DESCRIPTOR_CONTROL,
    ):
        if primary in grouped and control in grouped:
            comparisons[f"{primary.value}_minus_{control.value}"] = _paired_comparison(
                grouped[primary],
                grouped[control],
                bootstrap_replicates,
                bootstrap_seed + len(comparisons),
            )
    complete_methods = {
        SearchMethod.UNIFORM_RANDOM_P0,
        SearchMethod.RANDOM_MUTATION_WALK,
        SearchMethod.AGING_EVOLUTION,
        SearchMethod.MAP_ELITES,
        SearchMethod.MAP_DESCRIPTOR_CONTROL,
    }
    required_key_sets = [paired_key_sets.get(method, set()) for method in complete_methods]
    if (
        canonical_runs
        and required_key_sets
        and any(item != required_key_sets[0] for item in required_key_sets[1:])
    ):
        raise AnalysisError("required methods do not contain the same preregistered lineage matrix")
    minimum_lineages = min((len(grouped.get(method, [])) for method in complete_methods), default=0)
    search_attribution_pass = (
        _search_attribution_pass(comparisons) if minimum_lineages >= 20 else False
    )
    primary_runs = grouped.get(SearchMethod.MAP_ELITES, [])
    utility = _utility_analysis(primary_runs, bootstrap_replicates, bootstrap_seed + 100)
    program_utility_pass = bool(utility["pass"])
    internal_pass = search_attribution_pass and program_utility_pass
    sequential_decision: str | None
    if sequential_revision and analysis_stage == "INTERIM":
        sequential_decision = (
            "STOP_EFFICACY_GATE_S_INTERNAL_PASS" if internal_pass else "EXPAND_TO_FULL_MATRIX"
        )
        status = (
            "GATE_S_SEQUENTIAL_STOP_EFFICACY_EXTERNAL_PENDING"
            if internal_pass
            else "GATE_S_SEQUENTIAL_EXPANSION_REQUIRED"
        )
    else:
        sequential_decision = "FULL_MATRIX_COMPLETE" if analysis_stage == "FULL" else None
        status = (
            "GATE_S_INTERNAL_PASS_EXTERNAL_PENDING"
            if internal_pass
            else "SEARCH_ATTRIBUTION_NOT_ESTABLISHED"
            if minimum_lineages >= 20
            else "PILOT_UNDERPOWERED"
        )
    payload: dict[str, JsonValue] = {
        "schema": "phase5-galaxy2-search-analysis-v1",
        "phase": "5-GALAXY.2",
        "status": status,
        "run_count": len(runs),
        "minimum_lineages_per_required_method": minimum_lineages,
        "dependency_lock_sha256": next(iter(dependency_hashes)),
        "galaxy2_source_tree_sha256": next(iter(source_hashes)),
        "campaign_config_sha256": campaign_hash,
        "analysis_stage": analysis_stage,
        "sequential_decision": sequential_decision,
        "method_summaries": summaries,
        "paired_comparisons": comparisons,
        "bootstrap": {"replicates": bootstrap_replicates, "seed": bootstrap_seed},
        "unit_of_analysis": "SEARCH_LINEAGE",
        "candidate_level_pseudoreplication_used": False,
        "null_imputed": False,
        "gate_s_search_attribution_pass": search_attribution_pass,
        "program_utility": utility,
        "gate_s_program_utility_pass": program_utility_pass,
        "gate_s_internal_pass": internal_pass,
        "gate_s_external_pass": False,
        "gate_u_pass": False,
        "galaxy2_advance_allowed": False,
        "confirmatory_claims_allowed": False,
        "superiority_claims_allowed": False,
    }
    payload["analysis_sha256"] = canonical_sha256(payload)
    if output_path is not None:
        _write_exclusive(output_path, canonical_json(payload) + "\n")
    return payload


def _load_run(path: Path) -> _RunScore:
    raw = json.loads(path.read_text(encoding="utf-8"))
    payload = as_json_mapping(raw, "search run")
    if payload.get("schema") != "phase5-galaxy2-search-lineage-v1":
        raise AnalysisError(f"unexpected run schema: {path}")
    observed_hash = _string(payload.get("run_sha256"), "run SHA")
    unsigned = dict(payload)
    del unsigned["run_sha256"]
    if canonical_sha256(unsigned) != observed_hash:
        raise AnalysisError(f"run hash mismatch: {path}")
    for field in (
        "neural_generator_used",
        "learned_compatibility_model_used",
        "sealed_human_programs_accessed",
        "confirmatory_claims_allowed",
        "superiority_claims_allowed",
    ):
        if payload.get(field) is not False:
            raise AnalysisError(f"forbidden campaign flag in {path}: {field}")
    status = payload.get("status")
    if status not in {"DISCOVERY_NOT_CONFIRMATORY", "TECHNICAL_SMOKE_ONLY"}:
        raise AnalysisError(f"incomplete lineage in {path}")
    if payload.get("lineage_complete") is not True:
        raise AnalysisError(f"incomplete lineage in {path}")
    if payload.get("frozen_champion_usable") is False:
        raise AnalysisError(
            f"frozen champion failed numerically; no replacement or success-only analysis: {path}"
        )
    if payload.get("common_random_panels") is not True:
        raise AnalysisError(f"lineage lacks common random panels in {path}")
    if payload.get("locked_outcomes_visible_to_search") is not False:
        raise AnalysisError(f"locked outcomes leaked into search in {path}")
    config = as_json_mapping(payload.get("config"), "run config")
    if canonical_sha256(config) != payload.get("config_sha256"):
        raise AnalysisError(f"config hash mismatch: {path}")
    if status == "DISCOVERY_NOT_CONFIRMATORY":
        _validate_canonical_config(config, path)
    snapshot = as_json_mapping(payload.get("atlas_snapshot"), "atlas snapshot")
    atlas = AtlasStore(path.parent / "atlas")
    observed_snapshot = atlas.snapshot(
        dependency_lock_sha256=_string(payload.get("dependency_lock_sha256"), "dependency lock")
    )
    if snapshot != observed_snapshot:
        raise AnalysisError(f"atlas snapshot mismatch: {path}")
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise AnalysisError(f"run has no candidates: {path}")
    best_by_cell: dict[tuple[int, int], float] = {}
    best_quality = -math.inf
    qualified = False
    champions: list[tuple[str, float, float, bool, float, bool]] = []
    for raw_candidate in candidates:
        candidate = as_json_mapping(raw_candidate, "candidate")
        descriptor = as_json_mapping(candidate.get("descriptor"), "candidate descriptor")
        cell = descriptor.get("cell")
        if (
            not isinstance(cell, list)
            or len(cell) != 2
            or not all(isinstance(value, int) and not isinstance(value, bool) for value in cell)
        ):
            raise AnalysisError("candidate cell must contain two integer indices")
        raw_frozen = candidate.get("frozen")
        if raw_frozen is None:
            continue
        metrics = as_json_mapping(raw_frozen, "candidate frozen metrics")
        if metrics.get("locked_observed") is not True:
            raise AnalysisError("frozen metrics are not marked locked-observed")
        is_qualified = metrics.get("qualified") is True and (
            payload.get("revision") == "GALAXY.2-R1.3" or metrics.get("final_safe") is True
        )
        raw_quality = metrics.get("quality")
        raw_frozen_delta = metrics.get("frozen_delta")
        if (
            isinstance(raw_quality, (int, float))
            and not isinstance(raw_quality, bool)
            and isinstance(raw_frozen_delta, (int, float))
            and not isinstance(raw_frozen_delta, bool)
        ):
            static_controls = as_json_mapping(
                candidate.get("static_controls"), "candidate static controls"
            )
            control_deltas: list[float] = []
            for control_name in ("parameter_matched", "compute_matched"):
                raw_control = static_controls.get(control_name)
                if raw_control is None:
                    continue
                control = as_json_mapping(raw_control, control_name)
                control_metrics = as_json_mapping(control.get("metrics"), f"{control_name} metrics")
                delta = control_metrics.get("frozen_delta")
                if isinstance(delta, bool) or not isinstance(delta, (int, float)):
                    raise AnalysisError("static control frozen delta is not numeric")
                control_deltas.append(float(delta))
            controls_matched = len(control_deltas) == 2
            control_margin = (
                float(raw_frozen_delta) - max(control_deltas) if controls_matched else -1e9
            )
            champions.append(
                (
                    _string(
                        candidate.get("canonical_program_sha256"),
                        "candidate canonical SHA",
                    ),
                    float(raw_quality),
                    float(raw_frozen_delta),
                    metrics.get("final_safe") is True,
                    control_margin,
                    controls_matched,
                )
            )
        if (
            is_qualified
            and isinstance(raw_quality, (int, float))
            and not isinstance(raw_quality, bool)
        ):
            quality = float(raw_quality)
            if not math.isfinite(quality):
                raise AnalysisError("candidate quality must be finite")
            key = _integer(cell[0], "cell x"), _integer(cell[1], "cell y")
            best_by_cell[key] = max(best_by_cell.get(key, -math.inf), quality)
            best_quality = max(best_quality, quality)
            qualified = True
    if not champions:
        raise AnalysisError(f"lineage contains no post-freeze candidate evaluation: {path}")
    champion = max(champions, key=lambda item: (item[1], item[0]))
    declared_champion = payload.get("static_control_champion_sha256")
    if payload.get("champion_selection_basis") == "LONG_SEARCH_INNER":
        eligible = [
            as_json_mapping(item)
            for item in candidates
            if isinstance(item, dict) and item.get("long") is not None
        ]
        expected = max(
            eligible,
            key=lambda item: (
                as_json_mapping(item["long"])["quality"],
                item["canonical_program_sha256"],
            ),
        )
        if declared_champion != expected["canonical_program_sha256"]:
            raise AnalysisError("champion was not selected on the discovery panel")
        champion = next(item for item in champions if item[0] == declared_champion)
    if declared_champion is not None and declared_champion != champion[0]:
        raise AnalysisError(f"static-control champion does not match frozen selection: {path}")
    qd_score = sum(max(0.0, value) for value in best_by_cell.values()) / 64.0
    coverage = len(best_by_cell) / 64.0
    return _RunScore(
        seed=_integer(config.get("seed"), "seed"),
        method=SearchMethod(_string(config.get("method"), "method")),
        mechanism=_string(config.get("mechanism"), "mechanism"),
        stratum=_string(config.get("stratum"), "stratum"),
        qd_score=qd_score,
        coverage=coverage,
        qualified_discovery=float(qualified),
        best_quality=best_quality if qualified else -1e9,
        champion_frozen_delta=champion[2],
        champion_safe=float(champion[3]),
        champion_static_control_margin=champion[4],
        champion_resource_match=float(champion[5]),
        dependency_lock_sha256=_string(payload.get("dependency_lock_sha256"), "dependency lock"),
        source_tree_sha256=_string(
            payload.get("galaxy2_source_tree_sha256"), "GALAXY.2 source tree"
        ),
        campaign_config_sha256=(
            None
            if payload.get("campaign_config_sha256") is None
            else _string(payload.get("campaign_config_sha256"), "campaign config SHA")
        ),
        canonical=status == "DISCOVERY_NOT_CONFIRMATORY",
    )


def _best_metrics(candidate: dict[str, JsonValue]) -> dict[str, JsonValue]:
    for rung in ("long", "medium", "short"):
        value = candidate.get(rung)
        if value is not None:
            return as_json_mapping(value, f"candidate {rung} metrics")
    raise AnalysisError("candidate has no observed rung")


def _method_summary(items: list[_RunScore]) -> dict[str, JsonValue]:
    return {
        "lineages": len(items),
        "qd_score": _descriptive([item.qd_score for item in items]),
        "coverage": _descriptive([item.coverage for item in items]),
        "qualified_discovery": _descriptive([item.qualified_discovery for item in items]),
        "best_quality": _descriptive([item.best_quality for item in items]),
        "champion_frozen_delta": _descriptive([item.champion_frozen_delta for item in items]),
        "champion_safe": _descriptive([item.champion_safe for item in items]),
        "champion_static_control_margin": _descriptive(
            [item.champion_static_control_margin for item in items]
        ),
        "champion_resource_match": _descriptive([item.champion_resource_match for item in items]),
    }


def _paired_comparison(
    target: list[_RunScore],
    control: list[_RunScore],
    replicates: int,
    seed: int,
) -> dict[str, JsonValue]:
    target_by_key = {item.pair_key: item for item in target}
    control_by_key = {item.pair_key: item for item in control}
    keys = sorted(set(target_by_key) & set(control_by_key))
    if not keys:
        raise AnalysisError("paired comparison has no common lineage keys")
    result: dict[str, JsonValue] = {"paired_lineages": len(keys)}
    for metric in ("qd_score", "coverage", "qualified_discovery", "best_quality"):
        deltas = [
            float(getattr(target_by_key[key], metric) - getattr(control_by_key[key], metric))
            for key in keys
        ]
        mechanisms = [key[1] for key in keys]
        result[metric] = _hierarchical_paired_bootstrap(
            deltas, mechanisms, replicates, seed + len(result)
        )
    return result


def _paired_bootstrap(values: list[float], replicates: int, seed: int) -> dict[str, JsonValue]:
    array = np.asarray(values, dtype=np.float64)
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(array), size=(replicates, len(array)))
    means = array[indices].mean(axis=1)
    return {
        "values": [float(value) for value in array],
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "sample_sd": None if len(array) < 2 else float(array.std(ddof=1)),
        "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
        "positive_fraction": float((array > 0).mean()),
    }


def _descriptive(values: list[float]) -> dict[str, JsonValue]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "values": [float(value) for value in array],
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "sample_sd": None if len(array) < 2 else float(array.std(ddof=1)),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
    }


def _search_attribution_pass(comparisons: dict[str, JsonValue]) -> bool:
    required = (
        "MAP_ELITES_minus_UNIFORM_RANDOM_P0",
        "MAP_ELITES_minus_AGING_EVOLUTION",
        "MAP_ELITES_minus_MAP_DESCRIPTOR_CONTROL",
    )
    for key in required:
        raw = comparisons.get(key)
        if not isinstance(raw, dict):
            return False
        qd = raw.get("qd_score")
        if not isinstance(qd, dict):
            return False
        ci = qd.get("ci95")
        if not isinstance(ci, list) or len(ci) != 2 or not isinstance(ci[0], (int, float)):
            return False
        if float(ci[0]) <= 0.0:
            return False
        mean = qd.get("mean")
        if not isinstance(mean, (int, float)) or isinstance(mean, bool) or float(mean) < 0.005:
            return False
    return True


def _hierarchical_paired_bootstrap(
    values: list[float],
    mechanisms: list[str],
    replicates: int,
    seed: int,
) -> dict[str, JsonValue]:
    if len(values) != len(mechanisms):
        raise AnalysisError("hierarchical bootstrap inputs are misaligned")
    groups: dict[str, list[float]] = {}
    for value, mechanism in zip(values, mechanisms, strict=True):
        groups.setdefault(mechanism, []).append(value)
    names = sorted(groups)
    generator = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(replicates):
        sampled_names = generator.choice(names, size=len(names), replace=True)
        group_means: list[float] = []
        for name in sampled_names:
            group = np.asarray(groups[str(name)], dtype=np.float64)
            selected = generator.choice(group, size=len(group), replace=True)
            group_means.append(float(selected.mean()))
        samples.append(float(np.mean(group_means)))
    array = np.asarray(values, dtype=np.float64)
    bootstrap = np.asarray(samples, dtype=np.float64)
    return {
        "values": [float(value) for value in array],
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "sample_sd": None if len(array) < 2 else float(array.std(ddof=1)),
        "ci95": [float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))],
        "positive_fraction": float((array > 0).mean()),
        "cluster": "MECHANISM_THEN_REPLICATE",
        "mechanism_clusters": len(names),
    }


def _utility_analysis(runs: list[_RunScore], replicates: int, seed: int) -> dict[str, JsonValue]:
    if not runs:
        return {"pass": False, "reason": "NO_MAP_ELITES_RUNS"}
    result = _hierarchical_paired_bootstrap(
        [item.champion_frozen_delta for item in runs],
        [item.mechanism for item in runs],
        replicates,
        seed,
    )
    ci = result["ci95"]
    if not isinstance(ci, list) or not isinstance(ci[0], (int, float)):
        raise AnalysisError("utility bootstrap produced an invalid confidence interval")
    mean = result["mean"]
    if not isinstance(mean, (int, float)):
        raise AnalysisError("utility bootstrap produced an invalid mean")
    catastrophic = any(item.champion_frozen_delta <= -0.02 for item in runs)
    all_safe = all(item.champion_safe == 1.0 for item in runs)
    all_resource_matched = all(item.champion_resource_match == 1.0 for item in runs)
    control_result = _hierarchical_paired_bootstrap(
        [item.champion_static_control_margin for item in runs],
        [item.mechanism for item in runs],
        replicates,
        seed + 1,
    )
    control_ci = control_result["ci95"]
    control_mean = control_result["mean"]
    if (
        not isinstance(control_ci, list)
        or not isinstance(control_ci[0], (int, float))
        or not isinstance(control_mean, (int, float))
    ):
        raise AnalysisError("static-control bootstrap produced invalid statistics")
    controls_pass = bool(
        all_resource_matched and float(control_ci[0]) > 0.0 and float(control_mean) >= 0.005
    )
    result["minimum_practical_effect"] = 0.01
    result["catastrophic_lineage"] = catastrophic
    result["all_champions_safe"] = all_safe
    result["static_control_superiority"] = control_result
    result["all_resource_controls_matched"] = all_resource_matched
    result["static_control_superiority_pass"] = controls_pass
    result["pass"] = bool(
        float(ci[0]) > 0.0
        and float(mean) >= 0.01
        and not catastrophic
        and all_safe
        and controls_pass
    )
    return result


def _validate_canonical_config(config: dict[str, JsonValue], path: Path) -> None:
    expected: dict[str, int] = {
        "maximum_proposals": 4096,
        "short_unique": 512,
        "short_updates": 32,
        "medium_global_top": 32,
        "medium_niche_top": 32,
        "medium_audit": 32,
        "medium_updates": 128,
        "medium_seeds": 3,
        "long_top": 8,
        "long_audit": 8,
        "long_updates": 512,
        "long_seeds": 8,
        "dataset_examples": 256,
        "batch_size": 32,
    }
    for field, value in expected.items():
        if config.get(field) != value:
            raise AnalysisError(f"non-canonical {field} in {path}")
    scope = config.get("static_control_scope", "ALL_FROZEN_CANDIDATES")
    if scope not in {"ALL_FROZEN_CANDIDATES", "FROZEN_CHAMPION_ONLY"}:
        raise AnalysisError(f"non-canonical static-control scope in {path}")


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


def _string(value: JsonValue, label: str) -> str:
    if not isinstance(value, str):
        raise AnalysisError(f"{label} must be a string")
    return value


def _integer(value: JsonValue, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise AnalysisError(f"{label} must be an integer")
    return value
