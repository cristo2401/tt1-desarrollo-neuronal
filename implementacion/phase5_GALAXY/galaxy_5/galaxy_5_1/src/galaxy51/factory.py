"""Frozen construction and diversity heuristics, fresh streams; no learned generator."""

import torch
from collections import Counter
from galaxy4r1.programs import Genome, root, row_for, check, mutate
from galaxy46r2.behavior import descriptor, functional_indices
from galaxy46r2.spatial import (
    descriptor as spatial_descriptor,
    indices as spatial_indices,
)
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.durability import load_json
from .common import ART, seed, settings, put, digest
from galaxy4r1.programs import verified
from .data import fresh_root


def structural_group(row):
    p = verified(row).physical_program.to_dict()
    return digest(
        dict(
            layout=p["layout"],
            nodes=[(n["op"], n["inputs"]) for n in p["nodes"]],
            output=p["output"],
        )
    )


def partition(row):
    b = int(digest(["G51_STRUCTURE_SPLIT_V1", structural_group(row)])[:16], 16) % 10
    return "TRAIN" if b < 6 else "CAL" if b < 8 else "EVAL"


def pool(q, task):
    path = ART / "pools" / q["id"] / (task + ".json")
    if path.exists():
        return load_json(path)
    source = fresh_root(q, "source_" + task)
    bank = {}
    rejected = Counter()
    traces = []
    for attempt in range(settings()["bank_attempts"]):
        if attempt % 64 == 0:
            from .training import session_guard

            session_guard()
        rng = torch.Generator().manual_seed(seed(q["id"], task, "bank", attempt))
        depth = (1, 2, 4, 8)[int(torch.randint(4, (), generator=rng))]
        try:
            g = (
                root(rng, q["layout"], SearchStratum.CROSS_CALL_STATE, 768, "G1")
                if attempt % 4 == 0
                else Genome.from_dict(source["builder"])
            )
            edits = []
            for _ in range(depth):
                g, tr = mutate(g, rng, "G1", "M1")
                edits.append(tr)
            row = row_for(
                g, lineage=q["id"], origin=dict(task=task, attempt=attempt, depth=depth)
            )
            check(row)
            if partition(row) != q["split"]:
                rejected["structural_partition"] += 1
                continue
            h = row["program_sha256"]
            if h in bank:
                rejected["duplicate"] += 1
                continue
            bank[h] = dict(
                id=h,
                program=row,
                behavior=descriptor(row),
                spatial=spatial_descriptor(row),
                trace=dict(attempt=attempt, depth=depth, edits=edits),
            )
        except (ValueError, TypeError, FloatingPointError) as e:
            rejected[type(e).__name__ + ":" + str(e)] += 1
        if len(bank) == settings()["bank_size"]:
            break
    ordered = [bank[h] for h in sorted(bank)]
    if len(ordered) != settings()["bank_size"]:
        raise RuntimeError("bank exhausted; no smaller silent bank")
    ids = (
        functional_indices(ordered)
        if q["layout"] == "SET"
        else spatial_indices(ordered, "SPATIAL")
    )
    rng = torch.Generator().manual_seed(seed(q["id"], task, "menu"))
    chosen = [ids[i] for i in torch.randperm(len(ids), generator=rng)[:2].tolist()]
    rest = [i for i in range(len(ordered)) if i not in ids]
    chosen += [rest[i] for i in torch.randperm(len(rest), generator=rng)[:2].tolist()]
    return put(
        path,
        dict(
            query=q,
            task=task,
            bank=ordered,
            menu=[dict(id="NOOP", program=None)] + [ordered[i] for i in chosen],
            rejections=dict(rejected),
            attempts=attempt + 1,
            source=source,
            shortlist_indices=ids,
            chosen_indices=chosen,
            inclusion_probabilities={
                ordered[i]["id"]: 2 / (8 if i in ids else 504) for i in chosen
            },
            selection="FUNCTIONAL" if q["layout"] == "SET" else "SPATIAL",
        ),
    )
