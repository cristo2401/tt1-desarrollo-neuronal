import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from neurodev_galaxy2.durability import load_json
from scenes import OUT,ROOT


def plot():
    data=load_json(OUT/"summary.json")
    audit=load_json(ROOT/"analysis"/"verification.json")
    arms=("blind","late","fixed","learned")
    labels=("Ciega","Tardía","Fija","Aprendida")
    pos=np.arange(len(arms))
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.6,3.8),layout="constrained",gridspec_kw={"width_ratios":[1.3,1]})
    def points(ax,x,values,style,col,label):
        means=np.array([v["mean"] for v in values])
        intervals=np.array([v["ci"] for v in values]).T
        ax.errorbar(x,100*means,yerr=100*np.maximum(np.abs(intervals-means),0),fmt=style,color=col,
                    ms=7,capsize=3.5,elinewidth=1.7,label=label)
    for ax_ in (ax,bx):
        ax_.spines[["right","top"]].set_visible(False)
        ax_.set_ylim(-4,104)
        ax_.set_yticks(range(0,101,20))
        ax_.grid(axis="y",alpha=.22)
        ax_.set_axisbelow(True)
    for name,offset,style,col,lab in (("fresh",-.08,"o","#196696","Principal (24)"),("inherited",.08,"s","#ad581b","Réplica (12)")):
        points(ax,pos+offset,[data[name]["arms"][arm]["cells"]["joint_2"]["both_correct"] for arm in arms],style,col,lab)
        cells=audit["cohorts"][name]["conditions"]
        points(bx,np.arange(3)+offset,[cells[k]["follows_other"] for k in ("native","sham","swap")],style,col,lab)
    ax.axhline(80,color="#666",ls=":",lw=1.2)
    ax.set_xticks(pos,labels)
    ax.set_ylabel("Pares con ambas respuestas correctas (%)")
    ax.set_title("Cambio de instrucción",loc="left",fontweight="bold")
    bx.set_xticks(range(3),("Nativa","Intercambio\nde ruido","Intercambio\nportadores"))
    bx.set_ylabel("Respuestas que siguen a la otra señal (%)")
    bx.set_title("Intervención durante la escritura",loc="left",fontweight="bold")
    ax.legend(loc="center left",fontsize=9,frameon=False)
    fig.savefig(ROOT/"analysis"/"instruccion.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    plot()
