"""Independent replay of single-model inference and the saved lightweight adapters."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from channels import ARMS, OUT, ROOT, SHOTS, adjusted, episodes
from experiment import verify
from fit import stored
from native import Route
from neurodev_galaxy2.durability import load_checkpoint, load_json, save_json
from run_r6 import family, restored, source
from stats import interval


def figure(summary,path):
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.3),layout="constrained")
    ax,curve=axes
    x=np.arange(4)
    arms=("native","late","uniform","shared")
    labels=("Ruta R5","Lectura final","Media de entrada","Entrada aprendida")
    colors=("#6c7788","#a26982","#c58d42","#11786e")
    for j,(arm,label,color) in enumerate(zip(arms,labels,colors)):
        vals=[100*summary["means"][d+"_2"][arm] for d in ("known","geometry","channel","joint")]
        ax.bar(x+.18*(j-1.5),vals,width=.175,color=color,label=label)
        curve.plot(range(len(SHOTS)),[100*summary["shots"][arm]["joint_2"][str(n)] for n in SHOTS],
                   "o-",color=color,ms=4,label=label)
    ax.set(xticks=x,xticklabels=["Conocidos","Geometría\nnueva","Canal\nnuevo","Ambos\nnuevos"],
           ylabel="Exactitud (%)",title="Sin etiquetas del nuevo dominio")
    curve.set(xticks=range(len(SHOTS)),xticklabels=list(map(str,SHOTS)),xlabel="Pares etiquetados de soporte",
              title="Adaptación con geometría y canal nuevos")
    handles,legend=ax.get_legend_handles_labels()
    fig.legend(handles,legend,ncol=4,loc="outside upper center",frameon=False,fontsize=9)
    for a in axes:
        a.axhline(50,ls=":",lw=1,color="#61676c")
        a.set_ylim(0,105)
        a.spines[["right","top"]].set_visible(False)
    fig.savefig(path,dpi=170)
    plt.close(fig)


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    main=load_json(OUT/"complete.json")["files"]
    extra=load_json(ROOT/"sensor_artifacts/complete.json")["files"]
    verify(main)
    verify(extra)
    lib,sel=source()
    seal=OUT/"adapt_seal.json"
    assert (OUT/"fit_seal.json").stat().st_mtime_ns < seal.stat().st_mtime_ns < min(p.stat().st_mtime_ns for p in (OUT/"test").glob("*.json"))
    device=load_json(OUT/"protocol.json")["device"]
    summary=load_json(OUT/"summary.json")
    max_delta=0
    n=0
    costs=[]
    for path in sorted((OUT/"fits").glob("*/model.json")):
        state=stored(path.parent.name)
        costs.append((len(state["ids"]),state["steps"]))
    per_cohort={}
    for name in ("fresh","inherited"):
        deltas=[]
        counts=[]
        all_rows=[]
        for g in range(6):
            ids,_,_,base=family(name,g,lib,sel,device)
            records=load_json(OUT/"test"/f"{name}_{g}.json")["rows"]
            all_rows+=records
            coeffs=load_checkpoint(OUT/"adapt"/f"{name}_{g}.json",device=torch.device(device))["weights"]
            for i,rid in enumerate(ids):
                x,y,_=episodes(rid,"test","joint",2,512)
                sx,_,_=episodes(rid,"support","joint",2,256)
                assert not torch.equal(x[:len(sx)],sx)
                vals={}
                for arm in ("native","shared"):
                    model=restored(ids,base,name,g,arm)[i].to(device)
                    parts=[model(v.to(device)) for v in x.split(128)]
                    z=torch.cat([v[0] for v in parts])
                    h=torch.cat([v[2] for v in parts])
                    truth=y.to(device)
                    vals[arm]=int((z.argmax(1)==truth).sum())
                    original=records[i]["arms"][arm]
                    max_delta=max(max_delta,abs(vals[arm]-original["zero"]["joint_2"]))
                    for k in (4,256):
                        prediction=adjusted(z,h,coeffs[arm][str(k)][i])
                        count=int((prediction==truth).sum())
                        max_delta=max(max_delta,abs(count-original["shots"]["joint_2"][str(k)]))
                    n+=3
                deltas.append((vals["shared"]-vals["native"])/1024)
                counts.append(vals["shared"]/1024)
        assert abs(np.mean(deltas)-summary[name]["primary"]["mean"])<=1/1024
        per_cohort[name]=dict(replayed=interval(deltas),accuracy_range=[min(counts),max(counts)],
            first_average_at_75={arm:next((k for k in SHOTS if summary[name]["shots"][arm]["joint_2"][str(k)]>=.75),None) for arm in ARMS},
            native_adapt_gain=interval([(r["arms"]["native"]["shots"]["joint_2"]["256"]-r["arms"]["native"]["zero"]["joint_2"])/1024 for r in all_rows]))
    assert max_delta<=1
    output=ROOT/"analysis"
    output.mkdir(exist_ok=True)
    figure(summary["fresh"],output/"transferencia.png")
    result=dict(main_files=len(main),extra_files=len(extra),count_comparisons=n,largest_count_difference=max_delta,
                fits=sum(a for a,b in costs),updates=sum(a*b for a,b in costs),cohorts=per_cohort)
    save_json(output/"verification.json",result)
    print(result,flush=True)


if __name__=="__main__":
    run()
