from __future__ import annotations

from collections import Counter
from itertools import product

import torch
from galaxy3.catalog import structural_signature
from galaxy35.catalog import history
from galaxy35.graph import encode
from galaxy35r1.catalog import temporal_probe
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.durability import derived_seed, load_json
from neurodev_galaxy2.generation import (
    GeneKind,
    random_genome,
    random_genome_probability,
)
from neurodev_galaxy2.provenance import file_sha256
from neurodev_galaxy2.r2_api import Layout, verify_program

from .common import ART, ROOT, put, settings

CATEGORIES = ("stateless", "read_only", "temporal")
LAYOUTS = ("SET", "SEQUENCE", "GRID")


def design():
    rows = []
    for fold, li, category, pool in product(range(3), range(3), range(3), range(2)):
        rows.append(
            {
                "id": f"r2_{fold}_{LAYOUTS[li]}_{category}_{pool}",
                "layout": LAYOUTS[li],
                "fold": fold,
                "p_category": CATEGORIES[category],
                "pool_type": ("mixed", "matched")[pool],
                "p_parameters": (0, 768, 1536)[(li + pool + fold) % 3],
                "matched_parameters": (768, 1536)[(li + category + fold) % 2],
            }
        )
    return rows


def prepare():
    path = ART / "catalog.json"
    if path.exists():
        result = load_json(path)
        audit(result)
        return result
    hashes, shapes, sources = history()
    previous = ROOT.parent / "r1/artifacts/catalog.json"
    for b in load_json(previous)["blocks"]:
        for r in b["members"]:
            hashes.add(r["program_sha256"])
            shapes.add(structural_signature(r["genome"]))
    sources[str(previous)] = file_sha256(previous)
    rejected, blocks = Counter(), []
    for bi, entry in enumerate(design()):
        rng = torch.Generator().manual_seed(
            derived_seed(settings()["namespace"], entry["id"])
        )
        q_cats = ["stateless", "read_only", "temporal", "temporal"]
        # Independent pre-outcome rotations distribute capacities across categories and roles.
        targets = [0, 768, 1536, 3072]
        rotation = (
            LAYOUTS.index(entry["layout"]) * 3
            + CATEGORIES.index(entry["p_category"])
            + entry["fold"]
        ) % 4
        targets = targets[rotation:] + targets[:rotation]
        order = torch.randperm(4, generator=rng).tolist()
        assignments = [(entry["p_category"], entry["p_parameters"])] + [
            (
                q_cats[i],
                entry["matched_parameters"]
                if entry["pool_type"] == "matched"
                else targets[i],
            )
            for i in order
        ]
        members = []
        for mi, (category, target) in enumerate(assignments):
            stratum = (
                SearchStratum.STATELESS
                if category == "stateless"
                else SearchStratum.CROSS_CALL_STATE
            )
            for attempt in range(50000):
                genome = random_genome(
                    rng, layout=Layout(entry["layout"]), stratum=stratum
                )
                writes = any(g.kind is GeneKind.WRITE_STATE for g in genome.genes)
                nominal = sum(
                    96 * int(g.value) for g in genome.genes if g.kind is GeneKind.LINEAR
                )
                if len(genome.genes) < 4 or nominal != target:
                    rejected["length_or_parameter_target"] += 1
                    continue
                if (category == "read_only" and writes) or (
                    category == "temporal" and not writes
                ):
                    rejected["state_category"] += 1
                    continue
                try:
                    v = verify_program(genome.to_program())
                    sig = structural_signature(genome.to_dict())
                    if v.program_sha256 in hashes or sig in shapes:
                        rejected["known_hash_or_shape"] += 1
                        continue
                    if v.cost.resident_parameters != target:
                        rejected["physical_parameters"] += 1
                        continue
                    probe = temporal_probe(v)
                    if category == "temporal" and not probe["temporal_transport"]:
                        rejected["no_transport"] += 1
                        continue
                    if (
                        category == "read_only"
                        and min(m["injected_reset_rms"] for m in probe["measurements"])
                        < 1e-4
                    ):
                        rejected["no_read_sensitivity"] += 1
                        continue
                except (ValueError, TypeError, FloatingPointError):
                    rejected["invalid"] += 1
                    continue
                row = {
                    "genome": genome.to_dict(),
                    "program_sha256": v.program_sha256,
                    "lineage": "independent_root_" + v.program_sha256,
                    "block": entry["id"],
                    "role": "P" if mi == 0 else f"Q{mi - 1}",
                    "category": category,
                    "target_parameters": target,
                    "proposal_index": attempt,
                    "temporal_probe": probe,
                    "proposal_mass_before_filters": random_genome_probability(genome),
                    "conditional_propensity_after_filters": None,
                }
                row["graph"] = encode(row)
                members.append(row)
                hashes.add(v.program_sha256)
                shapes.add(sig)
                break
            else:
                raise RuntimeError(
                    f"outcome-blind factory exhausted: {entry['id']}/{mi}/{target}"
                )
        blocks.append({**entry, "members": members})
        print(f"catalog {len(blocks)}/54", flush=True)
    result = {
        "cohort": settings()["namespace"],
        "blocks": blocks,
        "rejections": dict(rejected),
        "source_manifests": sources,
        "outcomes_used": False,
        "calibration_generated": False,
        "reserve_generated": False,
    }
    audit(result)
    return put(path, result)


def audit(catalog):
    blocks = catalog["blocks"]
    if len(blocks) != 54:
        raise ValueError("development requires 54 blocks")
    entries = [r for b in blocks for r in b["members"]]
    if len(entries) != 270 or len({r["program_sha256"] for r in entries}) != 270:
        raise ValueError("nonindependent catalog")
    expected = set(product(LAYOUTS, CATEGORIES, ("mixed", "matched")))
    for fold in range(3):
        subset = [b for b in blocks if b["fold"] == fold]
        if {
            (b["layout"], b["p_category"], b["pool_type"]) for b in subset
        } != expected or len(subset) != 18:
            raise ValueError("fold confounded with category or capacity")
    for b in blocks:
        for r in b["members"]:
            if r["graph"]["costs"]["resident_parameters"] != r["target_parameters"]:
                raise ValueError("parameter mismatch")
    for category in ("stateless", "read_only", "temporal"):
        counts = Counter(
            r["target_parameters"]
            for b in blocks
            if b["pool_type"] == "mixed"
            for r in b["members"][1:]
            if r["category"] == category
        )
        if set(counts) != {0, 768, 1536, 3072} or max(counts.values()) - min(
            counts.values()
        ) > (2 if category == "temporal" else 1):
            raise ValueError("Q category is confounded with capacity")
    return {"blocks": 54, "roots": 270, "balanced_folds": True}


def queries(catalog, *, pilot=True, frozen=False):
    if frozen and not pilot:
        raise ValueError("frozen P is pilot diagnostic only")
    out = []
    for b in catalog["blocks"]:
        if pilot and b["fold"] != 0:
            continue
        for mechanism, stream, init, site in product(
            settings()["pilot_mechanisms"][b["layout"]],
            range(2 if pilot else 4),
            range(2),
            ("PRE_BODY", "POST_BODY"),
        ):
            out.append(
                {
                    "cohort": settings()["namespace"],
                    "block": b["id"],
                    "layout": b["layout"],
                    "mechanism": mechanism,
                    "data_replica": stream,
                    "init": init,
                    "insertion": site,
                    "regime": "E_FROZEN" if frozen else "E_PLASTIC",
                    "policy": "private",
                    "fold": b["fold"],
                    "pool_type": b["pool_type"],
                }
            )
    return out


def key(q, *, parent=False):
    names = ["block", "mechanism", "data_replica", "init", "insertion"]
    if not parent:
        names.append("regime")
    return "__".join(str(q[n]) for n in names)


def seeds(q):
    base = (settings()["namespace"], q["mechanism"], q["data_replica"])
    return {
        "data": derived_seed(*base, "data"),
        "host": derived_seed(*base, q["init"], "host"),
        "schedule_A": derived_seed(*base, q["init"], "A"),
        "schedule_B": derived_seed(*base, q["init"], "B"),
    }


def piece_seed(q, row):
    return derived_seed(
        settings()["namespace"], row["program_sha256"], q["init"], "piece"
    )
