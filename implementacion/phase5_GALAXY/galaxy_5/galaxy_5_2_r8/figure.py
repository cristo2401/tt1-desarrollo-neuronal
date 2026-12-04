import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from neurodev_galaxy2.durability import load_json
from streams import ART,ROOT


def draw():
    data=load_json(ART/"summary.json")["budgets"]
    fig,(left,right)=plt.subplots(1,2,figsize=(11.7,4.45),gridspec_kw={"width_ratios":[1.05,1.15]},layout="constrained")
    def values(records):
        avg=np.array([100*r["mean"] for r in records])
        lim=np.array([[100*v for v in r["ci"]] for r in records]).T
        return avg,np.abs(lim-avg)
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False)
        ax.set_axisbelow(True)
    caps=np.array([1,2,4])
    for name,title,col,m,offset in (("dynamic","Dinámica aprendida","#007461","o",-.055),
            ("fixed","Banco fijo aprendido","#3a5a93","s",.04),("no_archive","Dinámica sin archivo","#ac5a20","^",.11)):
        avg,err=values([data[str(k)]["table"][name]["retention"] for k in caps])
        left.errorbar(caps+offset,avg,yerr=err,fmt=m+"-",markersize=5,lw=1.5,capsize=3,color=col,label=title)
    left.set_xticks(caps)
    left.set_xlim(.72,4.28)
    left.set_ylim(64,101.5)
    left.set_xlabel("Máximo de ramas residentes")
    left.set_ylabel("Exactitud final en contextos anteriores (%)")
    left.grid(axis="y",alpha=.20)
    left.set_title("Retención por presupuesto",loc="left",weight="bold",pad=12)
    left.legend(loc="lower right",frameon=False,fontsize=9)
    labels=("Retención","Adquisición","Transferencia inicial","Retención, cuatro ensayos")
    comparisons=(("dynamic-fixed","retention"),("dynamic-fixed","acquire"),("dynamic-fixed","transfer"),
                 ("dynamic_four-fixed_four","retention"))
    x,err=values([data["tight"]["contrasts"][name][metric] for name,metric in comparisons])
    y=np.arange(len(x))
    right.axvline(0,color="#666",lw=1)
    for j in y:
        right.errorbar(x[j],j,xerr=err[:,j:j+1],fmt="o",capsize=4,color="#225568",lw=2,ms=6)
    right.set_yticks(y,labels)
    right.set_ylim(3.55,-.55)
    right.set_xlim(-6.8,3.1)
    right.xaxis.set_major_formatter(FuncFormatter(lambda val,pos:f"{val:+.0f}" if val else "0"))
    right.set_xlabel("Dinámica menos banco fijo (puntos porcentuales)")
    right.set_title("Presupuestos de una y dos ramas",loc="left",weight="bold",pad=12)
    right.grid(axis="x",alpha=.18)
    fig.savefig(ROOT/"analysis"/"presupuesto.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    draw()
