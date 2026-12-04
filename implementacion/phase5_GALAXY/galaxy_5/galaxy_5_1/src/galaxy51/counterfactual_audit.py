"""Post-seal, finite-menu long-outcome diagnosis. Never visible in worker sandbox."""

import concurrent.futures as cf
import numpy as np
from neurodev_galaxy2.durability import load_json
from galaxy50.runtime import restore
from .common import (
    ART,
    OUT,
    design,
    POLICIES,
    initialize_worker,
    put,
    verify,
    file_sha256,
)
from .data import panel
from .experiment import actions, trial
from .training import measure_task
from .control import utility, vector
from .audit import outer


def diagnose(q):
    initialize_worker("cpu")
    path = OUT / "counterfactual" / q["id"] / "result.json"
    if path.exists():
        return load_json(path)
    pre, _ = restore(ART / "runs" / q["id"] / "LEARNED" / "B" / "receiver.json")
    trains = {t: panel(q, t, "train") for t in ("A", "B")}
    inners = {t: panel(q, t, "inner") for t in ("A", "B")}
    ext = {t: outer(q, t) for t in ("A", "B")}
    rows = []
    for a in actions(q, "B"):
        m, r, _ = trial(pre, q, "B", a, trains, inners, path.parent / a["id"], True)
        metrics = {t: measure_task(m, t, p) for t, p in ext.items()}
        added = m.parameters_count() - pre.parameters_count()
        rows.append(
            dict(
                id=a["id"],
                regime=a["regime"],
                program_id=a["program_id"],
                metrics=metrics,
                utility=float(utility(vector(metrics, "B"), 2, added)),
                fit=r,
                added_parameters=added,
            )
        )
    decisions = {}
    for policy in POLICIES:
        if policy == "FIXED_REPLAY":
            continue
        d = load_json(ART / "runs" / q["id"] / policy / "B" / "decision.json")
        actual = next(r for r in rows if r["id"] == d["chosen"])
        decisions[policy] = dict(
            chosen=d["chosen"],
            actual=actual["utility"],
            regret=max(r["utility"] for r in rows) - actual["utility"],
        )
    return put(
        path,
        dict(
            query=q,
            rows=rows,
            decisions=decisions,
            finite_menu_oracle=max(r["utility"] for r in rows),
            outer_fed_back=False,
        ),
    )


def main():
    verify()
    from pathlib import Path

    for p, h in load_json(OUT / "decision_seal.json")["files"].items():
        if file_sha256(Path(p)) != h:
            raise AssertionError("post-seal modification")
    qs = [
        q
        for q in design()
        if q["replica"] < 4
        and load_json(ART / "parents" / q["id"] / "result.json")["qualified"]
    ]
    with cf.ProcessPoolExecutor(max_workers=12) as ex:
        records = list(ex.map(diagnose, qs))
    stats = {
        p: dict(
            mean_regret_pp=float(
                np.mean([r["decisions"][p]["regret"] for r in records]) * 100
            ),
            n=len(records),
        )
        for p in POLICIES
        if p != "FIXED_REPLAY"
    }
    print(
        put(
            OUT / "counterfactual_summary.json",
            dict(
                statistics=stats,
                contexts=len(records),
                actions=sum(len(r["rows"]) for r in records),
                finite_menu_only=True,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
