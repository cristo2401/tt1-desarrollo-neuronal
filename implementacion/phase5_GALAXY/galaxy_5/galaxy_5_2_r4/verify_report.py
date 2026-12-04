"""Independently check counts from per-recipient records and draw the report figure."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def verify_files(directory):
    paths = read(directory/"complete.json")["files"]
    for name, h in paths.items():
        assert sha256(Path(name).read_bytes()).hexdigest()==h, name
    assert (directory/"decisions.json").stat().st_mtime_ns < min(p.stat().st_mtime_ns for p in (directory/"test").glob("*.json"))
    return len(paths)


def plot(stages, bank, destination):
    fig, (left,right) = plt.subplots(1,2,figsize=(10,4.15),layout="constrained",gridspec_kw={"width_ratios":[1.3,1]})
    fields=["input","write","hold","tokens","mean"]
    for group, label, color in (("SET","SET · 24","#767c90"),("GRID_installed","GRID con rama · 10","#d38528"),
                                ("GRID","GRID completo · 24","#146c6a")):
        v=stages[group]["CONTEXT"]["natural"]["2"]
        left.plot(range(5),[v[k]*100 for k in fields],marker="o",color=color,label=label,linewidth=2)
    left.set(xticks=range(5),xticklabels=["Entrada","Estado\nescrito","Tras el\ndistractor","Tokens\nfinales","Tras el\npromedio"],
             ylabel="Exactitud de lectura diagnóstica (%)", title="Recorrido de la señal en el organismo")
    left.legend(frameon=False, loc="lower left", bbox_to_anchor=(0,1.08), ncol=3, fontsize=8)
    colors=["#647a88","#267c70","#a6aebb"]
    for i,(key,color) in enumerate(zip(("natural","aligned","orthogonal"),colors)):
        est=bank[key]["mean"]["estimate"]
        center=100*est["mean"]
        low,high=[100*x for x in est["ci"]]
        right.errorbar(i,center,yerr=[[center-low],[high-center]],fmt="o",color=color,capsize=5,ms=8)
        right.annotate(f"{center:.1f} %",(i,high+2),ha="center",fontsize=10)
    right.set(xticks=[0,1,2],xticklabels=["Natural","Alineada","Ortogonal"],xlim=(-.5,2.5),
              ylabel="Exactitud externa (%)",title="Intervención en escritura · banco GRID")
    for ax in (left,right):
        ax.set_ylim(46,103)
        ax.axhline(50,ls=":",lw=1,color="#444d57")
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(destination,dpi=170)
    plt.close(fig)


def run():
    main, supplement = ROOT/"artifacts", ROOT/"write_artifacts"
    counts = {p.name:verify_files(p) for p in (main,supplement)}
    rows = [read(p) for p in sorted((main/"test").glob("*GRID*.json"))]
    summary = read(main/"summary.json")
    assert len(rows)==24
    hashes=set()
    losses=[]
    retention=Counter()
    selections=Counter()
    for r in rows:
        cal=read(main/"cal"/(r["query"]["id"]+".json"))
        pairsets = [*cal["panels"].values(),*r["panels"].values()]
        tap = read(supplement/"test"/(r["query"]["id"]+".json"))
        tap_cal = read(supplement/"cal"/(r["query"]["id"]+".json"))
        pairsets.extend([*tap["panels"].values(),*tap_cal["panels"].values()])
        assert len(set(pairsets))==12 and hashes.isdisjoint(pairsets)
        hashes.update(pairsets)
        v=r["values"][r["policies"]["CONTEXT"]+"/natural/2"]
        losses.append((v["input"]-v["write"])/v["n"])
        if r["policies"]["CONTEXT"]!="-1":
            retention["installed"]+=1
            retention["all_twins_distinct_at_write"]+=v["write_pairs_distinct"]==512
            retention["all_twins_equal_after_distractor"]+=v["hold_pairs_distinct"]==0
            retention["all_twins_distinct_after_distractor"]+=v["hold_pairs_distinct"]==512
        for name,choice in r["bank_choice"].items():
            mode,reading=name.split("/")
            get_score=lambda sid: cal["values"][f"{sid}/{mode}/2"][reading] if sid!="-1" else 128
            ids=["-1"]+[f"bank_{i:02d}" for i in range(12)]
            assert choice==max(ids,key=get_score)
            selections[name]+=int(choice!="-1")
    assert abs(mean(losses)-summary["primary"]["input-write"]["mean"])<1e-12
    out=ROOT/"analysis"
    out.mkdir(exist_ok=True)
    (out/"verification.json").write_text(json.dumps(dict(files=counts, grid_panel_hashes=len(hashes),
        retention=dict(retention),bank_admissions=dict(selections)),indent=2)+"\n")
    plot(summary["stages"],summary["bank"],out/"diagnostico.png")
    print(counts, retention, selections,flush=True)


if __name__=="__main__":
    run()
