import torch
from galaxy2_r14.core import LinearAnchor
from galaxy4r1.programs import root, row_for, check
from neurodev_galaxy2.arena import Mechanism, MechanisticDataset, ArenaSplit
from neurodev_galaxy2.contracts import SearchStratum
from .common import seed


def mechanisms(q):
    items = (
        ["SET_EPISODIC", "SET_COMPOSITION"]
        if q["layout"] == "SET"
        else ["GRID_MULTISCALE", "GRID_EPISODIC"]
    )
    if q["order"]:
        items.reverse()
    return dict(zip(("B", "C"), items))


def panel(q, task, role):
    # Worker API deliberately excludes external panels.
    if role not in ("train", "inner", "recovery"):
        raise ValueError("worker panel role")
    if task == "A":
        return LinearAnchor(
            seed(q["id"], "A_data"),
            "g51_" + role,
            2048 if role in ("train", "recovery") else 1024,
            q["layout"],
        )
    split = {
        "train": ArenaSplit.SEARCH_TRAIN,
        "inner": ArenaSplit.SEARCH_INNER,
        "recovery": ArenaSplit.FRESH_RECOVERY,
    }[role]
    return MechanisticDataset(
        Mechanism(mechanisms(q)[task]),
        split,
        seed=seed(q["id"], task, "data"),
        examples=4096 if role in ("train", "recovery") else 1024,
    )


def fresh_root(q, role):
    rng = torch.Generator().manual_seed(seed(q["id"], role))
    for attempt in range(2000):
        try:
            row = row_for(
                root(rng, q["layout"], SearchStratum.CROSS_CALL_STATE, 768, "G0"),
                lineage=q["id"],
                origin=dict(role=role, attempt=attempt),
            )
            check(row, 768)
            return row
        except (ValueError, TypeError):
            pass
    raise RuntimeError("root exhausted")
