"""Descriptive paired comparisons and figure computed after the campaign closed."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts" / "v2"


def read(path):
    return json.loads(path.read_bytes())


def estimate(rows, column):
    rng = np.random.default_rng(114129)
    strata = sorted(set((r["rep"], r["family"]) for r in rows))
    boot = []
    for rep, family in strata:
        v = [r[column] for r in rows if r["rep"] == rep and r["family"] == family]
        boot.append(rng.choice(v, (20000, len(v)), replace=True).mean(axis=1))
    return dict(mean=np.mean([r[column] for r in rows]),
                ci=np.quantile(np.mean(boot, axis=0), [.025, .975]).tolist())


def run():
    rows = []
    for p in sorted((ART / "audit").glob("*.json")):
        a = read(p)
        q = a["query"]
        results = a["results"]
        scores = {}
        for policy, index in a["long"].items():
            arm = results[str(index)]
            scores[policy] = np.mean([arm["B"][d]["intact"]["final_accuracy"] for d in ("1", "2")])
        rows.append(dict(rep=q["rep"], family=q["layout"], **scores,
                         vs_base=scores["CONTEXT"]-scores["BASE"], vs_direct=scores["CONTEXT"]-scores["DIRECT"]))
    labels = ("SET", "GRID", "Conjunto")
    groups = [[r for r in rows if r["family"] == k] for k in labels[:2]] + [rows]
    stats = {key: {name: estimate(group, name) for name in ("vs_base", "vs_direct")}
             for key, group in zip(labels, groups)}
    costs = {}
    for folder in ("screen", "external_screen"):
        values = [read(p)["seconds"] for p in (ART/folder).glob("*.json")]
        costs[folder] = dict(contexts=len(values), seconds=sum(values))
    for stage in ("A","B","C","O","GRU"):
        paths = (ART/"gru_fits").glob("*/done.json") if stage == "GRU" else (ART/"fits").rglob(f"{stage}/done.json")
        done = [read(p) for p in paths]
        costs[stage] = dict(fits=len(done), seconds=sum(d["seconds"] for d in done), updates=sum(d["updates"] for d in done))
    (ROOT/"technical"/"paired_results.json").write_text(json.dumps(dict(contrasts=stats, costs=costs), indent=2)+"\n")

    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.6), layout="constrained")
    pos = np.arange(len(labels))
    for method, shift, color, name in (("BASE", -.18, "#8195a8", "Biblioteca simple"),
                                      ("CONTEXT", .18, "#126f69", "Selector contextual")):
        values = [100 * np.mean([r[method] for r in group]) for group in groups]
        bars = axs[0].bar(pos+shift, values, width=.35, color=color, label=name)
        axs[0].bar_label(bars, fmt="%.1f", padding=2, fontsize=9)
    axs[0].axhline(50, color="#616973", ls=":", lw=1)
    axs[0].set(xticks=pos, xticklabels=labels, ylim=(0,108), ylabel="Exactitud en B (%)", title="Memoria tras 1.024 actualizaciones")
    axs[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.09), ncol=2, fontsize=9)
    point = [stats[k]["vs_base"] for k in labels]
    main = read(ART/"summary.json")["primary"]
    point[-1] = main
    for i, stat in enumerate(point):
        lo, hi = np.array(stat["ci"])*100
        y = stat["mean"]*100
        axs[1].errorbar(i, y, yerr=[[y-lo],[hi-y]], fmt="o", capsize=5, color="#126f69")
        axs[1].annotate(f"{y:+.2f}", (i, hi), xytext=(0,5), textcoords="offset points", ha="center", fontsize=9)
    axs[1].axhline(0, color="#616973", ls=":", lw=1)
    axs[1].set(xticks=pos, xticklabels=labels, xlim=(-.5,2.5), ylabel="Diferencia e IC 95% (pp)", title="Ventaja sobre la biblioteca simple")
    axs[1].set_ylim(top=max(q["ci"][1] for q in point)*100+3)
    for ax in axs:
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(ROOT/"technical"/"comparacion.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run()
