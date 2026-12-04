"""Explicit trainability actions and label-safe short-response observations."""

import numpy as np
from galaxy46.construction import encode
from galaxy4r1.programs import verified
from .common import REGIMES


def configure(m, task, regime, new_slot=None):
    if regime not in REGIMES:
        raise ValueError("unknown plasticity regime")
    m.configure("isolate" if regime == "ISOLATE" else "replay", task, new_slot)
    if regime == "BODY8":
        for s, module in m.slots.items():
            module.requires_grad_(s == new_slot)
    return {"ISOLATE": 0, "BODY8": 8, "REPLAY8": 8, "REPLAY16": 16}[regime]


def vector(metrics, task):
    past = [v["accuracy"] for t, v in metrics.items() if t != task]
    return [metrics[task]["accuracy"], float(np.mean(past)), min(past)]


def utility(v, count, added):
    a = np.asarray(v)
    return (a[..., 0] + (count - 1) * a[..., 1]) / count - 0.002 * np.asarray(
        added
    ) / 3072


def features(q, task, action, before, short, m):
    row = action["program"]
    v = verified(row).cost if row else None
    extra = [
        float(q["layout"] == "GRID"),
        float(task == "C"),
        float(q["order"]),
        len(m.slots) / 3,
        m.parameters_count() / 9200,
        (v.resident_parameters / 3072 if v else 0),
        (v.forward_macs_per_example / 100000 if v else 0),
        (v.persistent_state_bytes_per_example / 10000 if v else 0),
    ]
    regime = [float(action["regime"] == r) for r in REGIMES]
    return (
        encode(row)
        + (action["behavior"]["vector"] if row else [0.0] * 10)
        + (action["spatial"]["mean"] if row else [0.0] * 6)
        + extra
        + regime
        + vector(before, task)
        + vector(short, task)
    )


def choose(rows, scores, allowed=None):
    ids = [i for i, r in enumerate(rows) if allowed is None or r["regime"] == allowed]
    if not ids:
        raise ValueError("empty allowed action set")
    best = max(ids, key=lambda i: (float(scores[i]), -i))
    noops = [i for i in ids if rows[i]["program_id"] == "NOOP"]
    noop = max(noops, key=lambda i: (float(scores[i]), -i))
    if rows[best]["program_id"] != "NOOP" and scores[best] - scores[noop] < 0.005:
        best = noop
    return best
