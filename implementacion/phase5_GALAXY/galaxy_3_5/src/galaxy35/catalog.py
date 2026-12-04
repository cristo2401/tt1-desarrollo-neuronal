from __future__ import annotations

from collections import Counter

import torch
from galaxy3.catalog import structural_signature
from neurodev_galaxy2.arena import Mechanism
from neurodev_galaxy2.contracts import SearchStratum, canonical_sha256
from neurodev_galaxy2.durability import derived_seed, load_json, save_json
from neurodev_galaxy2.generation import (
    GeneKind,
    random_genome,
    random_genome_probability,
)
from neurodev_galaxy2.provenance import file_sha256
from neurodev_galaxy2.r2_api import Layout, verify_program
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter

from .common import ART, ROOT, put, settings
from .graph import encode


def history():
    paths = [
        ROOT.parent / "galaxy_3/artifacts/v1/catalog.json",
        ROOT.parent / "galaxy_3/revisions/r1/artifacts/catalog.json",
        ROOT.parent / "galaxy_3/revisions/r2/artifacts/catalog.json",
    ]
    paths += sorted(ART.glob("*/catalog.json"))
    hashes, shapes = set(), set()

    def visit(value):
        if isinstance(value, dict):
            for key in ("program_sha256", "canonical_program_sha256", "root_sha256"):
                if isinstance(value.get(key), str):
                    hashes.add(value[key])
            if isinstance(value.get("genome"), dict):
                shapes.add(structural_signature(value["genome"]))
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    for path in paths:
        visit(load_json(path))
    return hashes, shapes, {str(p): file_sha256(p) for p in paths}


@torch.inference_mode()
def universal_probe(v, seed=350017):
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(16, 8, 48, generator=rng)
    block = BatchedCheckInterpreter(v, initialization_seed=seed)
    first = block(x, {})
    random_state = {
        k: torch.randn(t.shape, generator=rng) for k, t in first.next_state.items()
    }
    second = block(x, random_state)
    return float((second.output - first.output).square().mean().sqrt())


def prepare(cohort, output):
    path = output / "catalog.json"
    if path.exists():
        existing = load_json(path)
        changed = False
        for block in existing["blocks"]:
            for row in block["members"]:
                graph = encode(row)
                if row["graph"] != graph:
                    row["graph"], changed = graph, True
        if changed:
            if (output / "freeze.json").exists():
                raise ValueError("cannot change frozen graph representation")
            backup = output / "catalog_before_graph_revision.json"
            if backup.exists():
                raise ValueError(
                    "graph revision already recorded; inspect before another revision"
                )
            path.rename(backup)
            save_json(path, existing, exclusive=True)
        return existing
    cfg = settings()
    if cohort not in cfg["blocks_per_layout"]:
        raise ValueError("unknown cohort")
    hashes, shapes, inputs = history()
    blocks, rejected = [], Counter()
    for layout in Layout:
        for bi in range(cfg["blocks_per_layout"][cohort]):
            block_id = f"{cohort}_{layout.value}_{bi:02d}"
            rng = torch.Generator().manual_seed(
                derived_seed(cfg["namespace"], "catalog", block_id)
            )
            p_stratum = bi % 4
            q_strata = torch.randperm(4, generator=rng).tolist()
            members = []
            for member, stratum_id in enumerate([p_stratum, *q_strata]):
                stateful, linear = stratum_id >= 2, stratum_id % 2 == 1
                stratum = (
                    SearchStratum.CROSS_CALL_STATE
                    if stateful
                    else SearchStratum.STATELESS
                )
                for attempt in range(50000):
                    genome = random_genome(rng, layout=layout, stratum=stratum)
                    if (
                        len(genome.genes) < 4
                        or any(g.kind is GeneKind.LINEAR for g in genome.genes)
                        != linear
                    ):
                        rejected["length_or_parameter_stratum"] += 1
                        continue
                    try:
                        v = verify_program(genome.to_program())
                        shape = structural_signature(genome.to_dict())
                        if v.program_sha256 in hashes or shape in shapes:
                            rejected["known_hash_or_shape"] += 1
                            continue
                        response = universal_probe(v)
                        if stateful and (
                            v.cost.persistent_state_bytes_per_example == 0
                            or response < 1e-4
                        ):
                            rejected["declared_state_without_observable_response"] += 1
                            continue
                    except (ValueError, TypeError, FloatingPointError):
                        rejected["invalid_or_nonfinite"] += 1
                        continue
                    row = {
                        "genome": genome.to_dict(),
                        "program_sha256": v.program_sha256,
                        "lineage": "independent_root_" + v.program_sha256,
                        "block": block_id,
                        "role": "P" if member == 0 else f"Q{member - 1}",
                        "proposal_index": attempt,
                        "stratum": stratum_id,
                        "universal_state_response": response,
                        "proposal_mass_before_filters": random_genome_probability(
                            genome
                        ),
                        "conditional_propensity_after_filters": None,
                    }
                    row["graph"] = encode(row)
                    members.append(row)
                    hashes.add(v.program_sha256)
                    shapes.add(shape)
                    break
                else:
                    raise RuntimeError("outcome-blind catalog sampling exhausted")
            blocks.append(
                {
                    "id": block_id,
                    "layout": layout.value,
                    "index": bi,
                    "members": members,
                }
            )
    result = {
        "cohort": cohort,
        "blocks": blocks,
        "rejections": dict(rejected),
        "source_manifests": inputs,
        "outcomes_used": False,
        "distribution": "independent_typed_roots_length4to8_stratified_state_and_LINEAR",
        "settings_hash": canonical_sha256(cfg),
    }
    audit(result)
    return put(path, result)


def audit(catalog):
    rows = [p for block in catalog["blocks"] for p in block["members"]]
    for field in ("program_sha256", "lineage"):
        if len({p[field] for p in rows}) != len(rows):
            raise ValueError("shared lineage or program across blocks")
    for block in catalog["blocks"]:
        if len(block["members"]) != 5 or {x["role"] for x in block["members"]} != {
            "P",
            "Q0",
            "Q1",
            "Q2",
            "Q3",
        }:
            raise ValueError("bad block")
    return len(rows)


def queries(catalog):
    result = []
    cohort = catalog["cohort"]
    for block in catalog["blocks"]:
        mechanisms = (
            settings()["pilot_mechanisms"][block["layout"]]
            if cohort == "pilot"
            else [m.value for m in Mechanism if m.layout.value == block["layout"]]
        )
        for mechanism in mechanisms:
            for data_replica in range(2):
                for init in range(2):
                    for insertion in ("PRE_BODY", "POST_BODY"):
                        result.append(
                            {
                                "cohort": cohort,
                                "block": block["id"],
                                "layout": block["layout"],
                                "mechanism": mechanism,
                                "data_replica": data_replica,
                                "init": init,
                                "insertion": insertion,
                                "regime": "F",
                            }
                        )
    return result


def seeds(q):
    base = (settings()["namespace"], q["cohort"], q["mechanism"], q["data_replica"])
    return {
        "data": derived_seed(*base, "data"),
        "host": derived_seed(*base, q["init"], "host"),
        "schedule": derived_seed(*base, q["init"], "schedule"),
    }


def piece_seed(q, row):
    return derived_seed(
        settings()["namespace"], q["cohort"], row["program_sha256"], q["init"], "piece"
    )


def context_key(q):
    return "__".join(
        str(q[k])
        for k in ("block", "mechanism", "data_replica", "init", "insertion", "regime")
    )


def parent_key(q):
    return "__".join(
        str(q[k]) for k in ("cohort", "mechanism", "data_replica", "init", "insertion")
    )
