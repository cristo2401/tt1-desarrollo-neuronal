"""Descriptive addendum, not part of selection or the preregistered primary test.

Written while the frozen run was in progress, before accessing its external results.
Requires the completed independent audit. Adds final pass-three retention, mechanism
breakdowns, physical cost summaries and descriptive figures. Never changes a model.
"""

from pathlib import Path
import concurrent.futures as cf
import numpy as np
from galaxy51.common import ART, OUT, POLICIES, put, initialize_worker, verify
from galaxy51.data import mechanisms
from galaxy51.audit import outer
from galaxy50.runtime import restore, fingerprint
from galaxy51.training import measure_task
from neurodev_galaxy2.durability import load_json


def final_third(r):
    initialize_worker("cpu")
    q, policy = r["query"], r["policy"]
    m, _ = restore(ART / "runs" / q["id"] / policy / "pass3_final.json")
    before = fingerprint(m)
    results = {t: measure_task(m, t, outer(q, t)) for t in ("A", "B", "C")}
    assert fingerprint(m) == before
    static_horizons = {}
    if policy == "FIXED_REPLAY":
        for task in ("B", "C"):
            net, _ = restore(
                ART / "runs" / q["id"] / policy / task / "commit" / "horizon_1024.json"
            )
            static_horizons[task] = {
                t: measure_task(net, t, outer(q, t)) for t in net.heads
            }
    return dict(
        query=q,
        policy=policy,
        metrics=results,
        immutable=True,
        static_horizons=static_horizons,
    )


def main():
    verify()
    summary = load_json(OUT / "summary.json")
    records = [load_json(p) for p in sorted((OUT / "runs").glob("G51_*/*.json"))]
    assert len(records) == summary["runs"]
    with cf.ProcessPoolExecutor(max_workers=12) as ex:
        third = list(ex.map(final_third, records))
    details = {}
    for policy in POLICIES:
        rr = [r for r in records if r["policy"] == policy]
        mechanisms_table = {}
        for mechanism in (
            "SET_EPISODIC",
            "SET_COMPOSITION",
            "GRID_MULTISCALE",
            "GRID_EPISODIC",
        ):
            cases = [
                (r, t)
                for r in rr
                for t, m in mechanisms(r["query"]).items()
                if m == mechanism
            ]
            row = dict(
                n=len(cases),
                acquisition=100
                * np.mean([r["acquisition"][t]["accuracy"] for r, t in cases]),
                inference=100 * np.mean([r["final"][t]["accuracy"] for r, t in cases]),
            )
            if mechanism.endswith("EPISODIC"):
                row["second_call_accuracy"] = 100 * np.mean(
                    [r["memory"][t]["second_natural"]["accuracy"] for r, t in cases]
                )
                row["reset_drop_pp"] = 100 * np.mean(
                    [
                        r["memory"][t]["second_natural"]["accuracy"]
                        - r["memory"][t]["second_reset"]["accuracy"]
                        for r, t in cases
                    ]
                )
                row["permutation_drop_pp"] = 100 * np.mean(
                    [
                        r["memory"][t]["second_natural"]["accuracy"]
                        - np.mean(
                            [x["accuracy"] for x in r["memory"][t]["second_permuted"]]
                        )
                        for r, t in cases
                    ]
                )
            mechanisms_table[mechanism] = row
        tr = [r for r in third if r["policy"] == policy]
        actual = [
            load_json(ART / "runs" / r["query"]["id"] / policy / "result.json")
            for r in rr
        ]
        all_fits = [
            f
            for r in actual
            for c in r["recoveries"]
            for f in (c["recovery"], c["scratch"])
        ]
        details[policy] = dict(
            mechanisms=mechanisms_table,
            static_intermediate_1024={
                task: {
                    t: 100
                    * np.mean([r["static_horizons"][task][t]["accuracy"] for r in tr])
                    for t in (("A", "B") if task == "B" else ("A", "B", "C"))
                }
                for task in ("B", "C")
            }
            if policy == "FIXED_REPLAY"
            else None,
            regime_counts={
                regime: sum(s["regime"] == regime for r in actual for s in r["stages"])
                for regime in ("ISOLATE", "BODY8", "REPLAY8", "REPLAY16")
            },
            final_third_by_task={
                t: 100 * np.mean([r["metrics"][t]["accuracy"] for r in tr])
                for t in ("A", "B", "C")
            },
            final_third_mean=100
            * np.mean([v["accuracy"] for r in tr for v in r["metrics"].values()]),
            max_parameters=max(r["cost"]["peak_parameters"] for r in rr),
            mean_final_parameters=np.mean([r["cost"]["final_parameters"] for r in rr]),
            forward_macs=np.mean(
                [r["cost"]["final_forward_macs_per_example"] for r in rr]
            ),
            mean_state_bytes_per_example=np.mean(
                [r["cost"]["final_state_bytes_per_example"] for r in rr]
            ),
            max_buffer_bytes=max(r["cost"]["buffer_bytes"] for r in rr),
            acquired_branch_count=sum(r["cost"]["added"] for r in rr),
            pruned_branch_count=sum(r["cost"]["pruned"] for r in rr),
            search_commit_updates=sum(r["cost"]["updates"] for r in rr),
            recovery_scratch_updates=sum(f["updates"] for f in all_fits),
            examples=sum(r["cost"]["examples"] for r in rr)
            + sum(f["examples"] for f in all_fits),
            cpu_seconds=sum(r["cost"]["seconds"] for r in rr)
            + sum(f["seconds"] for f in all_fits),
        )
    banks = [load_json(p) for p in sorted((ART / "pools").glob("G51_*/*.json"))]
    result = dict(
        scope="secondary descriptive, not confirmatory",
        details=details,
        third=third,
        bank_entries=sum(len(b["bank"]) for b in banks),
        unique_physical_programs=len({a["id"] for b in banks for a in b["bank"]}),
        selectors_frozen_before_outer=True,
    )
    put(OUT / "exploratory.json", result)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["Aislamiento", "Replay 8", "SHORT", "Ridge", "Aprendido", "Fijo grande"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    x = np.arange(len(POLICIES))
    for offset, key, label, color in (
        (-0.18, "acquisition_mean", "Al adquirir", "#577590"),
        (0.18, "final_mean", "Después de C", "#43aa8b"),
    ):
        axes[0].bar(
            x + offset,
            [summary["statistics"][p]["ALL"][key] for p in POLICIES],
            0.34,
            label=label,
            color=color,
        )
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Accuracy media A/B/C (%)")
    axes[0].legend()
    axes[0].set_title("Adquirir y conservar son preguntas distintas")
    axes[1].bar(
        x,
        [summary["statistics"][p]["ALL"]["retained_mean"] for p in POLICIES],
        color="#577590",
    )
    axes[1].set_xticks(x, labels)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Accuracy de A/B después de C (%)")
    axes[1].set_title("Retención de las dos tareas anteriores")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
    fig.suptitle(
        "GALAXY.5.1 · 32 contextos pareados · medias descriptivas sin IC\nTarea conocida; fábrica fija; control contextual no RL",
        fontsize=12,
    )
    fig.savefig(OUT / "overview.png", dpi=160)
    plt.close(fig)
    print(
        {
            p: {k: v for k, v in d.items() if k not in ("mechanisms",)}
            for p, d in details.items()
        }
    )


if __name__ == "__main__":
    main()
