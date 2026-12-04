import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from arena_r10 import ART, ROOT
from neurodev_galaxy2.durability import load_json


def main():
    pairs = load_json(ART/"summary.json")["two_branches"]["results"]["1_uniform"]["table"]
    trios = load_json(ROOT/"analysis/three_branches/summary.json")["results"]["uniform"]["table"]
    curves = (("uniform","Aleatorio","#575c66","--","o"),("coverage","Cobertura","#a25713","-","s"),
              ("prototype","Desacuerdo por prototipos","#754596",":","^"),
              ("learned","Valor aprendido","#006c70","-","D"))
    fig,axes = plt.subplots(1,2,figsize=(10.5,4.45),sharey=True)
    for ax,table,metric,title in zip(axes,(pairs,trios),("both","all_four"),
            ("Identificar dos reglas cercanas","Identificar tres reglas y detectar una nueva"),strict=True):
        for m,txt,col,style,marker in curves:
            budgets = [4,8,12,16]
            vals = [table[str(n)][m][metric] for n in budgets]
            mu = np.array([v["mean"]*100 for v in vals])
            lo,hi = np.array([v["ci"] for v in vals]).T*100
            ax.fill_between(budgets,lo,hi,color=col,alpha=.10,lw=0)
            ax.plot(budgets,mu,style,color=col,label=txt,marker=marker,markersize=5,lw=1.8)
        ax.set_title(title,loc="left",fontweight="bold",fontsize=12)
        ax.set_xlabel("Etiquetas pedidas por tarea")
        ax.set_xticks([4,8,12,16])
        ax.set_yticks([0,25,50,75,100])
        ax.set_ylim(0,104)
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Conjuntos resueltos por completo (%)")
    handles,names = axes[0].get_legend_handles_labels()
    fig.legend(handles,names,loc="lower center",bbox_to_anchor=(.5,.015),ncol=4,frameon=False)
    fig.subplots_adjust(bottom=.25,top=.88,wspace=.18,left=.075,right=.985)
    fig.savefig(ROOT/"analysis"/"etiquetas_y_reconocimiento.png",dpi=185,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
