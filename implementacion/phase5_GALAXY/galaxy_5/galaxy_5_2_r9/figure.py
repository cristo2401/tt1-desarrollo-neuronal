import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from arena_r9 import ART,ROOT
from neurodev_galaxy2.durability import load_json


def draw():
    data=load_json(ART/"summary.json")["results"]["iid"]["arms"]
    replica=load_json(ROOT/"analysis/replication/summary.json")["results"]["balanced"]["table"]
    fig,(left,right)=plt.subplots(1,2,figsize=(11.1,4.55),layout="constrained",sharey=True)
    def draw_ax(ax,table,arms,names):
        pos=np.arange(len(arms))
        for metric,offset,fmt,color,title in (("transfer",-.09,"o","#006d70","Transferencia al llegar"),
                                   ("retention",.09,"s","#984a21","Retención final")):
            means=np.array([100*table[k][metric]["mean"] for k in arms])
            interval=np.array([100*np.array(table[k][metric]["ci"]) for k in arms]).T
            ax.errorbar(pos+offset,means,yerr=np.abs(interval-means),fmt=fmt,color=color,ms=5.5,capsize=3,lw=1.4,label=title)
        ax.set_xticks(pos,names,rotation=27,ha="right")
        ax.grid(axis="y",alpha=.20)
        ax.set_axisbelow(True)
        ax.spines[["right","top"]].set_visible(False)
        ax.set_ylim(75,100)
        ax.set_yticks(np.arange(75,101,5))
        ax.margins(x=.12)
    draw_ax(left,data,("r8_menu","direct","proto","margin","contrast","joint"),("R8","Directo","Prototipos","Margen","Contraste","Conjunto"))
    draw_ax(right,replica,("r8_menu","direct","proto","guarded"),("R8","Directo","Prototipos","Combinación\nconservadora"))
    left.set_title("Evaluación principal",weight="bold",loc="left")
    right.set_title("Réplica con otros recorridos",weight="bold",loc="left")
    left.set_ylabel("Exactitud (%)")
    right.legend(loc="upper left",frameon=False,fontsize=9)
    fig.savefig(ROOT/"analysis"/"reconocimiento.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    draw()
