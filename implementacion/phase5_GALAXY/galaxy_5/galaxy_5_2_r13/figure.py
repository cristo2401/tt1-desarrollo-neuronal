"""Scientific figure for the two independently generated panels in the prospective confirmation."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from arena_r13 import ROOT
from neurodev_galaxy2.durability import load_json


def draw():
    panels = load_json(ROOT/"analysis"/"confirmacion"/"summary.json")["panels"]
    fig,(a,b) = plt.subplots(1,2,figsize=(12.9,5.6),gridspec_kw={"width_ratios":(1.32,1)})
    fig.subplots_adjust(left=.176,right=.978,top=.77,bottom=.23,wspace=.35)
    fig.suptitle("Qué aporta comparar una rama consigo misma",x=.057,y=.975,ha="left",fontsize=21,
                 fontweight="bold",color="#1d303b")
    fig.text(.057,.87,"Confirmación de R13 con escenas nuevas, 24 linajes y ocho etiquetas por decisión.",
             fontsize=11,color="#405966")
    for ax in (a,b):
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["left","bottom"]].set_color("#8da0aa")
        ax.tick_params(axis="both",labelsize=10,colors="#213845")
        ax.set_axisbelow(True)
    colors = ("#147679","#A04C26")
    names = ("Principal","Réplica")
    methods = ("j_enriched","r11","r12")
    for i,(key,marker) in enumerate((("main","o"),("replica","s"))):
        for j,m in enumerate(methods):
            value = panels[key]["matched"]["paired_minus"][m]["J"]
            mean = 100*value["mean"]
            lo,hi = np.asarray(value["ci"])*100
            a.errorbar(mean,2-j+(.11 if i==0 else -.11),xerr=[[mean-lo],[hi-mean]],fmt=marker,ms=7,
                       capsize=4,color=colors[i],lw=1.8,zorder=3)
    a.axvline(0.,color="#4b616d",lw=1.1)
    a.grid(axis="x",alpha=.17)
    a.set(ylim=(-.45,2.47),xlim=(-.25,1.18),yticks=(2,1,0),
          yticklabels=("Frente a la directa","Frente a R11","Frente a R12"),xlabel="Diferencia de utilidad J (puntos sobre 100)")
    a.set_title("Utilidad de la lectura emparejada",loc="left",fontweight="bold",fontsize=13,pad=12)
    a.legend([Line2D([0],[0],linestyle="",marker=m,color=c) for m,c in zip(("o","s"),colors)],names,
             loc="upper left",bbox_to_anchor=(0,-.18),frameon=False,ncol=2,handletextpad=.5)
    bars = ("#71868e","#165f7a")
    for i,(m,color) in enumerate(zip(("j_enriched","other_form"),bars,strict=True)):
        for j,p in enumerate(("main","replica")):
            d = panels[p]["diagnostic"]
            z = d["arms"][m]
            x = j+(i-.5)*.34
            v = z["sensitivity"]
            mean = v["mean"]*100
            lo,hi = np.asarray(v["ci"])*100
            b.bar(x,mean,width=.29,color=color,zorder=2)
            b.errorbar(x,mean,yerr=[[mean-lo],[hi-mean]],color="#253b43",fmt="none",lw=1.3,capsize=3,zorder=3)
            b.text(x,hi+1.7,f'{z["true"]}/{d["counts"]["positive"]}',ha="center",va="bottom",fontsize=10)
    b.grid(axis="y",alpha=.17)
    b.set(ylim=(0,60),xlim=(-.51,1.51),xticks=(0,1),xticklabels=names,ylabel="Oportunidades reconocidas (%)")
    b.set_title("Cuándo sí convenía proteger",loc="left",fontweight="bold",fontsize=13,pad=12)
    b.legend([Patch(facecolor=c) for c in bars],("Directa","Emparejada"),loc="upper left",bbox_to_anchor=(0,-.18),
             frameon=False,ncol=2,handlelength=1.25)
    fig.text(.057,.039,"Intervalos del 95 % por linaje. Una oportunidad exige que proteger supere a las alternativas en ambos futuros.",
             fontsize=9.5,color="#405966")
    path = ROOT/"analysis"/"confirmacion_r13.png"
    fig.savefig(path,dpi=175,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    draw()
