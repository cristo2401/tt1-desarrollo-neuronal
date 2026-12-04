"""Outcome-blind sampling, provenance and conservative family separation."""

from __future__ import annotations

from collections import Counter

from neurodev_galaxy2.arena import Mechanism
from neurodev_galaxy2.atlas import AtlasStore
from neurodev_galaxy2.durability import derived_seed, load_json
from neurodev_galaxy2.provenance import file_sha256
from neurodev_galaxy2.revision13 import validate_run

from .common import ART, OLD, SOURCE, put, verify_predecessors


class Union:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def structural_signature(genome):
    # A conservative shape family ignores hidden widths and shift magnitudes.
    return genome["layout"] + ":" + ",".join(g["kind"] for g in genome["genes"])


def prepare():
    verify_predecessors()
    if (ART / "catalog.json").exists():
        return load_json(ART / "catalog.json")
    history = load_json(OLD / "catalog.json")["programs"]
    candidates, genealogy, sources = [], Union(), {}
    shapes = {}
    for path in sorted((SOURCE / "runs").glob("*/run.json")):
        run = validate_run(path)
        lineage = path.parent.name
        sources[lineage] = {"path": str(path), "sha256": file_sha256(path)}
        champion = run["static_control_champion_sha256"]
        promoted = {p["canonical_sha256"] for p in run["medium_promotions"]}
        # AtlasStore verifies the entire event hash chain before any sampling.
        for event in AtlasStore(path.parent / "atlas").read_events():
            p = event.payload
            sha = p.get("canonical_program_sha256")
            if event.kind != "PROPOSAL" or not sha:
                continue
            genealogy.find(sha)
            if p.get("parent_sha256"):
                genealogy.join(sha, p["parent_sha256"])
            if p.get("semantic_program_sha256"):
                genealogy.join(sha, "semantic:" + p["semantic_program_sha256"])
            if not p.get("accepted"):
                continue
            signature = structural_signature(p["genome"])
            if signature in shapes:
                genealogy.join(sha, shapes[signature])
            shapes[signature] = sha
            category = (
                "CHAMPION"
                if sha == champion
                else ("PROMOTED_NONCHAMPION" if sha in promoted else "SHORT_NONPROMOTED")
            )
            candidates.append(
                {
                    "program_sha256": sha,
                    "genome": p["genome"],
                    "source_lineage": lineage,
                    "source_method": run["config"]["method"],
                    "category": category,
                    "parent_sha256": p.get("parent_sha256"),
                    "trace": p.get("trace"),
                    "semantic_sha256": p.get("semantic_program_sha256"),
                    "event_sha256": event.event_sha256,
                }
            )
    for row in candidates:
        row["family"] = genealogy.find(row["program_sha256"])
    by_sha = {c["program_sha256"]: c for c in candidates}
    historical_families = {genealogy.find(r["program_sha256"]) for r in history}
    historical_sources = {r["lineage"] for r in history}
    chosen, used, source_counts = {}, set(), Counter()
    categories = ["CHAMPION", "PROMOTED_NONCHAMPION", "SHORT_NONPROMOTED", "VALID_UNSELECTED"]
    for cohort, per_category in (("development", 1), ("reserved", 2)):
        rows = []
        for layout in ("SET", "SEQUENCE", "GRID"):
            for category in categories:
                for replica in range(per_category):
                    pool = [
                        c
                        for c in candidates
                        if c["genome"]["layout"] == layout
                        and (category == "VALID_UNSELECTED" or c["category"] == category)
                        and c["program_sha256"] not in used
                    ]
                    if cohort == "reserved":
                        pool = [
                            c
                            for c in pool
                            if c["family"] not in historical_families
                            and c["source_lineage"] not in historical_sources
                        ]
                    # Balance source methods and state coverage before deterministic sampling.
                    desired_state = (
                        "CROSS_CALL_STATE"
                        if (categories.index(category) + replica) % 2
                        else "STATELESS"
                    )
                    state_pool = [c for c in pool if c["genome"]["stratum"] == desired_state]
                    if state_pool:
                        pool = state_pool
                    if not pool:
                        raise ValueError(
                            f"no clean {cohort}/{layout}/{category}; amend before training"
                        )
                    minimum = min(source_counts[c["source_method"]] for c in pool)
                    pool = [c for c in pool if source_counts[c["source_method"]] == minimum]
                    # Deduplicate canonical genomes within the conditional sampling pool.
                    pool = list({c["program_sha256"]: c for c in pool}.values())
                    pool.sort(key=lambda c: c["program_sha256"])
                    selected = pool[
                        derived_seed("G3_CATALOG", cohort, layout, category, replica) % len(pool)
                    ]
                    selected = {
                        **selected,
                        "selection_stratum": category,
                        "sampling_propensity_conditional": 1 / len(pool),
                        "pool_size": len(pool),
                    }
                    rows.append(selected)
                    used.add(selected["program_sha256"])
                    source_counts[selected["source_method"]] += 1
                    if cohort == "development":
                        historical_families.add(selected["family"])
                        historical_sources.add(selected["source_lineage"])
        chosen[cohort] = rows
    assert len(chosen["development"]) == 12 and len(chosen["reserved"]) == 24
    groups = Union()
    for row in history:
        sha = row["program_sha256"]
        groups.join("seed:" + str(row["source_seed"]), genealogy.find(sha))
        groups.join("lineage:" + row["lineage"], genealogy.find(sha))
    payload = {
        "schema": "galaxy3-catalog-v1",
        "selected": chosen,
        "historical_programs": {r["program_sha256"]: by_sha[r["program_sha256"]] for r in history},
        "historical_groups": {
            r["lineage"]: groups.find("lineage:" + r["lineage"]) for r in history
        },
        "source_runs": sources,
        "genealogy_nodes": len(genealogy.parent),
        "historical_group_count": len({groups.find("lineage:" + r["lineage"]) for r in history}),
        "new_outcomes_used": False,
        "historical_gate_passed": False,
    }
    return put(ART / "catalog.json", payload)


def queries(catalog, cohort):
    if cohort == "noise":
        rows = []
        development = queries(catalog, "development")
        for p in catalog["selected"]["development"]:
            base = min(
                [q for q in development if q["program_sha256"] == p["program_sha256"]],
                key=lambda q: (q["replica"], q["width"], q["insertion"], q["mechanism"]),
            )
            rows.extend({**base, "cohort": "noise", "repeat": r} for r in (1, 2))
        return rows
    if cohort == "ambiguity":
        # Four SET pieces fixed during development, not selected after reserved outcomes.
        programs = [p for p in catalog["selected"]["development"] if p["genome"]["layout"] == "SET"]
        return [
            {
                **p,
                "cohort": cohort,
                "mechanism": f"CONFLICT_{level}_{cue}",
                "replica": seed,
                "width": 32,
                "insertion": "POST_BODY",
            }
            for level in ("SAME", "PARTIAL", "INDEPENDENT")
            for cue in ("CUE", "NO_CUE")
            for seed in range(4)
            for p in programs
        ]
    receivers = [(16, "PRE_BODY"), (32, "POST_BODY")]
    if cohort == "development":
        receivers.insert(1, (16, "POST_BODY"))
    count = 2 if cohort == "development" else 4
    return [
        {
            **p,
            "cohort": cohort,
            "mechanism": mechanism.value,
            "replica": seed,
            "width": width,
            "insertion": insertion,
        }
        for p in catalog["selected"][cohort]
        for mechanism in Mechanism
        if mechanism.layout.value == p["genome"]["layout"]
        for seed in range(count)
        for width, insertion in receivers
    ]
