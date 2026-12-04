"""Figures for Phase 6.1, drawn solely from sealed summaries."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    out = Path(__file__).resolve().parent/"artifacts"
    primary = json.loads((out/"summary.json").read_text())["panels"]
    refined = json.loads((out/"refinement/summary.json").read_text())["panels"]
    colors = ("#205B78","#A7502E")
    fig,axes = plt.subplots(1,2,figsize=(12,4.45),layout="constrained")
    methods = [("replay_0","dictionary_8","direct_8","direct_32"),("dictionary","direct","fixed1","product")]
    names = [("Sólo replay","Diccionario global · 8 B","Pesos directos · 8 B","Pesos directos · 32 B"),
             ("Diccionario global","Pesos directos","Rejilla uniforme","Diccionario de pares")]
    for col,ax in enumerate(axes):
        yt = np.arange(4)[::-1]
        for g,(panel,label) in enumerate((("principal","Principal"),("replica","Réplica"))):
            arms = primary[panel]["return"]["arms"] if col==0 else refined[panel]["arms"]
            for i,key in enumerate(methods[col]):
                estimate = arms[key]["cost"]
                mean = estimate["mean"]
                lo,hi = estimate["ci"]
                ax.errorbar(mean,yt[i]+(.12 if g==0 else -.12),xerr=[[max(0,mean-lo)],[max(0,hi-mean)]],
                            fmt="o" if g==0 else "s",ms=5.5,capsize=3,color=colors[g],label=label if i==0 else None)
        ax.set(yticks=yt,yticklabels=names[col],xlabel="Ejemplos nuevos hasta recuperar A",ylim=(-.5,3.55))
        ax.set_xlim((-.9,59) if col==0 else (0,18))
        ax.tick_params(axis="y",length=0,pad=6)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.grid(axis="x",color="#DDE3E7",lw=.7)
        ax.set_axisbelow(True)
        ax.set_title(("Ensayo principal","Refinamiento a 8 B de carga")[col],loc="left",fontsize=13,fontweight="bold")
        ax.legend(frameon=False,loc="upper left",bbox_to_anchor=(0,-.19),ncol=2,fontsize=9)
    fig.savefig(out/"recuperacion.png",dpi=165,facecolor="white")
    plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(10.7,6.6),layout="constrained",sharex=True,sharey=True)
    steps=np.arange(13)*16
    for ax,(d,label) in zip(axes.flat,(("text20","20 Newsgroups · texto"),("har","UCI HAR · actividad humana"),
                                         ("k49lt","K49 · caracteres"),("cifar100","CIFAR-100 · imágenes")),strict=True):
        for field,color,name in (("replay_curve","#646F76","Sólo replay"),("mean_curve","#205B78","Diccionario global"),
                                 ("conventional_curve","#A7502E","Pesos directos")):
            for panel,style in (("principal","-"),("replica","--")):
                curve=primary[panel]["return"]["domains"][d][field]
                ax.plot(steps,np.array(curve)*100,ls=style,color=color,lw=1.9,label=name if panel=="principal" else None)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#DDE3E7",lw=.7)
        ax.set(xticks=[0,48,96,144,192],ylim=(18,101))
        ax.set_title(label,loc="left",fontsize=11,fontweight="bold")
    for ax in axes[-1]: ax.set_xlabel("Ejemplos posteriores al borrado")
    for ax in axes[:,0]: ax.set_ylabel("Exactitud balanceada (%)")
    fig.suptitle("Recuperación de A por dominio · ensayo principal\nLínea continua: principal. Línea discontinua: réplica.",
                 fontsize=13)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=3,frameon=False)
    fig.savefig(out/"curvas_dominios.png",dpi=150,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
