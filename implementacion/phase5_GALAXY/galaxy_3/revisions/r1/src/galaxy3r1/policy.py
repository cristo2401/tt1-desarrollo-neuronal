import numpy as np
from neurodev_galaxy2.durability import derived_seed

from .data import groups


def baseline_scores(name, rows, means, scores):
    if name in ("uniform", "small", "large", "noop"):
        scores = np.zeros(len(rows))
        for i, r in enumerate(rows):
            if r["noop"]:
                continue
            if name == "uniform":
                scores[i] = derived_seed("R1_UNIFORM", r["group"], r["key"]) / 2**32
            else:
                size = r["features"]["p_resident_parameters"]
                scores[i] = -size if name == "small" else size
    return scores


def decide(rows, means, scores, *, balanced=None, eligible=None, noop_only=False):
    """Only scores, predecision validity and inner outcomes may influence a choice."""
    decisions = []
    for group, indices in sorted(groups(rows).items()):
        noop = next(i for i in indices if rows[i]["noop"])
        pool = [
            i
            for i in indices
            if not rows[i]["noop"]
            and rows[i]["failure"] is None
            and (eligible is None or eligible[i])
        ]
        values = (
            scores
            if balanced is None
            else means[:, 0] - balanced * np.maximum(0, -means[:, 1] - 0.01)
        )
        ranked = [] if noop_only else sorted(pool, key=lambda i: (-values[i], rows[i]["key"]))[:2]
        chosen, best = noop, 0.005 if balanced is not None else 0.0
        for i in ranked:
            inner = rows[i]["inner"]
            if inner is None or (balanced is not None and inner["A"] < -0.01):
                continue
            if inner["B"] > best:
                chosen, best = i, inner["B"]
        direct = ranked[0] if ranked and values[ranked[0]] > values[noop] else noop
        decisions.append({"group": group, "chosen": chosen, "revealed": ranked, "direct": direct})
    return decisions


def utility(rows, decisions):
    selected = [rows[d["chosen"]] for d in decisions]
    if any(r["labels"][0] is None for r in selected):
        raise ValueError("selected acquisition lacks an exterior outcome")
    return {
        "B": float(np.mean([r["labels"][0] for r in selected])),
        "A": float(np.mean([r["labels"][1] for r in selected if r["labels"][1] is not None])),
        "accepted": sum(not r["noop"] for r in selected),
        "decisions": len(selected),
        "direct_B": float(
            np.mean(
                [
                    rows[d["direct"]]["labels"][0]
                    if rows[d["direct"]]["labels"][0] is not None
                    else 0.0
                    for d in decisions
                ]
            )
        ),
        "direct_failures": sum(rows[d["direct"]]["labels"][0] is None for d in decisions),
    }
