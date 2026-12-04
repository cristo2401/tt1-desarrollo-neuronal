"""Single-source preregistration loading and exact campaign manifests."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .arena import Mechanism
from .contracts import JsonValue, SearchMethod, SearchStratum, as_json_mapping, canonical_sha256


@dataclass(frozen=True, slots=True)
class GateSJob:
    seed: int
    method: SearchMethod
    mechanism: Mechanism
    stratum: SearchStratum

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "seed": self.seed,
            "method": self.method.value,
            "mechanism": self.mechanism.value,
            "stratum": self.stratum.value,
        }


@dataclass(frozen=True, slots=True)
class GateUJob:
    seed: int
    method: SearchMethod

    def to_dict(self) -> dict[str, JsonValue]:
        return {"seed": self.seed, "method": self.method.value}


def load_protocol(path: Path, *, schema: str) -> tuple[dict[str, JsonValue], str]:
    payload = as_json_mapping(json.loads(path.read_text(encoding="utf-8")), str(path))
    if payload.get("schema") != schema:
        raise ValueError(f"unexpected campaign schema in {path}")
    allowed_revisions = {
        "phase5-galaxy2-gate-s-config-v2": {
            "GALAXY.2-R1.1",
            "GALAXY.2-R1.2-SEQUENTIAL",
        },
        "phase5-galaxy2-gate-u-config-v2": {"GALAXY.2-R1.1"},
    }
    if payload.get("revision") not in allowed_revisions.get(schema, set()):
        raise ValueError(f"campaign revision is not valid for {schema}: {path}")
    if payload.get("results_observed") is not False:
        raise ValueError("campaign protocol is no longer a clean pre-result preregistration")
    return payload, canonical_sha256(payload)


def gate_s_jobs(
    payload: dict[str, JsonValue], *, stage: str = "full"
) -> tuple[GateSJob, ...]:
    raw_methods = payload.get("methods")
    raw_mechanisms = payload.get("mechanisms")
    raw_seeds = payload.get("seeds")
    if not isinstance(raw_methods, list) or not isinstance(raw_mechanisms, list):
        raise TypeError("Gate-S methods and mechanisms must be lists")
    seeds = as_json_mapping(raw_seeds, "Gate-S seeds")
    plan = as_json_mapping(seeds.get("discovery_plan"), "Gate-S discovery seed plan")
    namespace = _integer(plan.get("namespace"), "Gate-S seed namespace")
    full_replicates = _integer(plan.get("replicates_per_mechanism"), "Gate-S replicates")
    if stage not in {"interim", "full"}:
        raise ValueError("Gate-S stage must be interim or full")
    replicates = full_replicates
    if stage == "interim":
        sequential = as_json_mapping(payload.get("sequential"), "Gate-S sequential plan")
        replicates = _integer(
            sequential.get("interim_replicates_per_mechanism"),
            "Gate-S interim replicates",
        )
        if replicates < 1 or replicates >= full_replicates:
            raise ValueError("Gate-S interim replicate count must be inside the full design")
    stride = _integer(plan.get("mechanism_stride"), "Gate-S mechanism stride")
    origin = _integer(plan.get("replicate_origin"), "Gate-S replicate origin")
    if replicates < 1 or stride <= replicates:
        raise ValueError("Gate-S seed plan is not collision-safe")
    methods = tuple(SearchMethod(_string(item, "Gate-S method")) for item in raw_methods)
    mechanisms: list[tuple[Mechanism, SearchStratum]] = []
    for raw in raw_mechanisms:
        entry = as_json_mapping(raw, "Gate-S mechanism")
        if set(entry) != {"name", "stratum"}:
            raise ValueError("Gate-S mechanism entries must contain name and stratum")
        mechanism = Mechanism(_string(entry["name"], "mechanism name"))
        stratum = SearchStratum(_string(entry["stratum"], "mechanism stratum"))
        if mechanism.episodic != (stratum is SearchStratum.CROSS_CALL_STATE):
            raise ValueError("Gate-S mechanism/stratum contract is inconsistent")
        mechanisms.append((mechanism, stratum))
    jobs: list[GateSJob] = []
    replicate_first = payload.get("revision") == "GALAXY.2-R1.2-SEQUENTIAL"
    if replicate_first:
        ordering = (
            (mechanism_index, replicate, mechanism, stratum)
            for replicate in range(origin, origin + replicates)
            for mechanism_index, (mechanism, stratum) in enumerate(mechanisms)
        )
    else:
        ordering = (
            (mechanism_index, replicate, mechanism, stratum)
            for mechanism_index, (mechanism, stratum) in enumerate(mechanisms)
            for replicate in range(origin, origin + replicates)
        )
    for mechanism_index, replicate, mechanism, stratum in ordering:
        seed = namespace + mechanism_index * stride + replicate
        for method in methods:
            jobs.append(GateSJob(seed, method, mechanism, stratum))
    if len({(item.seed, item.method, item.mechanism) for item in jobs}) != len(jobs):
        raise ValueError("Gate-S campaign manifest contains duplicate jobs")
    return tuple(jobs)


def gate_u_jobs(payload: dict[str, JsonValue]) -> tuple[GateUJob, ...]:
    raw_methods = payload.get("methods")
    if not isinstance(raw_methods, list):
        raise TypeError("Gate-U methods must be a list")
    methods = tuple(SearchMethod(_string(item, "Gate-U method")) for item in raw_methods)
    seeds = as_json_mapping(payload.get("seeds"), "Gate-U seeds").get("discovery")
    if not isinstance(seeds, list):
        raise TypeError("Gate-U discovery seeds must be a list")
    parsed_seeds = tuple(_integer(item, "Gate-U seed") for item in seeds)
    jobs = tuple(GateUJob(seed, method) for seed in parsed_seeds for method in methods)
    if len({(item.seed, item.method) for item in jobs}) != len(jobs):
        raise ValueError("Gate-U campaign manifest contains duplicate jobs")
    return jobs


def funnel(payload: dict[str, JsonValue]) -> dict[str, int]:
    raw = as_json_mapping(payload.get("funnel"), "campaign funnel")
    return {key: _integer(value, f"funnel {key}") for key, value in raw.items()}


def static_control_scope(payload: dict[str, JsonValue]) -> str:
    raw = as_json_mapping(payload.get("static_controls"), "Gate-S static controls")
    scope = _string(raw.get("evaluation_scope", "ALL_FROZEN_CANDIDATES"), "control scope")
    if scope not in {"ALL_FROZEN_CANDIDATES", "FROZEN_CHAMPION_ONLY"}:
        raise ValueError("unsupported Gate-S static-control evaluation scope")
    return scope


def assert_gate_s_job(payload: dict[str, JsonValue], job: GateSJob) -> None:
    if job not in gate_s_jobs(payload):
        raise ValueError("requested Gate-S lineage is absent from the preregistered manifest")


def assert_gate_u_job(payload: dict[str, JsonValue], job: GateUJob) -> None:
    if job not in gate_u_jobs(payload):
        raise ValueError("requested Gate-U lineage is absent from the preregistered manifest")


def _integer(value: JsonValue, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    return value


def _string(value: JsonValue, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string")
    return value
