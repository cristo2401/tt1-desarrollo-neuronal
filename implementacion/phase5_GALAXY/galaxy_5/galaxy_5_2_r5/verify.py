"""Re-run the primary experiment from single-organism checkpoints and render its results."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from arena import ARMS, OUT, ROOT, episodes, recipients
from experiment import ancestry, get_group, groups, verify
from neurodev_galaxy2.durability import load_json, save_json
from stats import interval


def draw(table,controls,where):
    fig,(ax,probe)=plt.subplots(1,2,figsize=(11,4.3),layout="constrained",gridspec_kw={"width_ratios":[1.65,1]})
    labels=["Conocidos","Geometría\nnueva","Canal\nnuevo","Ambos\nnuevos"]
    ticks=np.arange(4)
    colors=["#7d8690","#298476","#c78239","#254c75"]
    for j,(arm,label,color) in enumerate(zip(ARMS,["Original","Escritura","Compuerta","Ambas"],colors)):
        vals=[100*table[d+"_2"][arm] for d in ("known","geometry","channel","joint")]
        ax.bar(ticks+(.18*(j-1.5)),vals,width=.165,label=label,color=color)
    ax.set(xticks=ticks,xticklabels=labels,title="Respuesta del organismo tras un distractor",ylabel="Exactitud (%)")
    ax.legend(ncol=4,frameon=False,loc="lower center",bbox_to_anchor=(.5,1.10),fontsize=9)
    vals=[100*controls["both"]["write"],100*controls["both"]["hold"],100*table["joint_2"]["both"]]
    bars=probe.bar([0,1,2],vals,width=.65,color=["#97acbf","#7795b0",colors[-1]])
    probe.bar_label(bars,fmt="%.1f",padding=3)
    probe.set(xticks=[0,1,2],xticklabels=["Sonda al\nescribir","Sonda tras\ndistractor","Respuesta\nnativa"],title="Geometría y canal nuevos · ambas")
    for a in (ax,probe):
        a.axhline(50,ls=":",lw=1,color="#404b55")
        a.set_ylim(0,100)
        a.spines[["top","right"]].set_visible(False)
    fig.savefig(where,dpi=170)
    plt.close(fig)


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device=load_json(OUT/"protocol.json")["device"]
    main=load_json(OUT/"complete.json")["files"]
    extra=load_json(ROOT/"mechanism_artifacts/complete.json")["files"]
    verify(main)
    verify(extra)
    ancestry()
    dev=set(recipients("dev"))
    assert dev.isdisjoint(recipients("eval"))
    lock=OUT/"fit_seal.json"
    assert lock.stat().st_mtime_ns<min(p.stat().st_mtime_ns for p in (OUT/"test").glob("*.json"))
    library=load_json(OUT/"library.json")["candidates"]
    scores=load_json(OUT/"choice.json")
    assert scores["index"]==np.argmax([sum(v) for v in scores["correct"]])
    assert all(len(v)==len(dev)*4 for v in scores["correct"])
    comparisons=[]
    primary=[]
    checks=0
    max_deviation=0
    for g in range(len(groups("eval"))):
        ids,_,_,models,_=get_group(g,library)
        raw=load_json(OUT/"test"/f"group_{g}.json")["rows"]
        for i,rid in enumerate(ids):
            assert raw[i]["id"]==rid
            measured=[]
            for j,arm in enumerate(ARMS):
                m=models[4*i+j].to(device)
                x,y=episodes(rid,"test","joint",2,512)
                pred=torch.cat([m(sub.to(device))[0].cpu() for sub in x.split(128)]).argmax(-1)
                n=int((pred==y).sum())
                discrepancy=abs(n-raw[i]["cells"]["joint_2"][arm]["correct"])
                assert discrepancy<=1
                max_deviation=max(max_deviation,discrepancy)
                checks+=1
                measured.append(n/len(y))
            primary.append(measured[3]-measured[0])
            comparisons.append([raw[i]["cells"]["geometry_2"][a]["correct"]/1024 for a in ARMS])
    summary=load_json(OUT/"summary.json")
    assert abs(np.mean(primary)-summary["primary"]["mean"])<=1/1024
    x=np.array(comparisons)
    supplemental={"writer_minus_original":interval(x[:,1]-x[:,0]),"both_minus_writer":interval(x[:,3]-x[:,1]),
                  "both_minus_original":interval(x[:,3]-x[:,0]),"both_above_original":int((x[:,3]>x[:,0]).sum())}
    rows=load_json(ROOT/"mechanism_artifacts/results.json")["rows"]
    positional=np.array([r["spatial_weights"] for r in rows])
    first=int((np.abs(positional).argmax(1)==0).sum())
    output=ROOT/"analysis"
    output.mkdir(exist_ok=True)
    save_json(output/"verification.json",dict(verified_primary_runs=checks,max_count_delta=max_deviation,
        remeasured_effect=float(np.mean(primary)),main_files=len(main),extra_files=len(extra),
        geometry=supplemental,largest_spatial_weight_at_reference=first))
    draw(summary["means"],summary["controls"],output/"resultados.png")
    print(load_json(output/"verification.json"))


if __name__=="__main__":
    run()
