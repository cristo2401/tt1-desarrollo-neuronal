"""Standalone thesis figure from the sealed longitudinal results."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from common53 import ART,ROOT,PANELS
from neurodev_galaxy2.durability import load_json


def draw():
    s=load_json(ART/"summary.json")["panels"]
    fig,(a,b)=plt.subplots(1,2,figsize=(12.5,5.6),gridspec_kw={"width_ratios":(1,1.1)})
    fig.subplots_adjust(left=.148,right=.975,top=.76,bottom=.26,wspace=.37)
    fig.suptitle("Qué conserva el organismo y cuánto tarda en recuperarlo",x=.056,y=.965,ha="left",
                 fontsize=18,fontweight="bold",color="#1c3541")
    fig.text(.056,.855,"GALAXY.5.3  ·  Cuatro dominios reales, ocho contextos y enrutamiento inferido",
             fontsize=11,color="#425d69")
    colors=("#126d73","#a34e29");markers=("o","s")
    for ax in (a,b):
        ax.spines[["top","right"]].set_visible(False);ax.spines[["left","bottom"]].set_color("#869ca5")
        ax.tick_params(colors="#213944",labelsize=10);ax.set_axisbelow(True)
    a.axvline(0,color="#435b65",lw=1)
    a.grid(axis="x",alpha=.16)
    for pi,p in enumerate(PANELS):
        out=s[p]["modes"]["inferred"]
        for j,m in enumerate(("fixed","fixed_trial","no_replay")):
            v=out["contrasts"][m]["retention"];lo,hi=np.asarray(v["ci"])*100;z=v["mean"]*100
            a.errorbar(z,2-j+(.10 if pi==0 else -.10),xerr=[[z-lo],[hi-z]],fmt=markers[pi],
                       color=colors[pi],capsize=3.5,ms=6,lw=1.7)
        for j,m in enumerate(("continued","scratch","zeroed")):
            v=out["recovery"]["paired"][m]["restricted_examples"];z=v["mean"];lo,hi=v["ci"]
            x=j+(pi-.5)*.32
            b.bar(x,z,width=.27,color=colors[pi],zorder=2)
            b.errorbar(x,z,yerr=[[z-lo],[hi-z]],fmt="none",color="#233f4c",lw=1.1,capsize=3,zorder=3)
            b.text(x,hi+3,f"{z:.0f}",ha="center",fontsize=9,color="#18353f")
    a.set_title("Retención del dinámico frente a cada control",fontsize=12,loc="left",pad=12,fontweight="bold")
    a.set(yticks=[2,1,0],yticklabels=["Banco fijo, mismo ADN","Banco fijo por ensayo","Dinámico sin replay"],
          ylim=(-.45,2.45),xlim=(-1.8,5.3),xlabel="Diferencia de exactitud balanceada (pp)")
    b.set_title("Ejemplos para recuperar el nivel anterior",fontsize=12,loc="left",pad=12,fontweight="bold")
    b.grid(axis="y",alpha=.16)
    b.set(xticks=[0,1,2],xticklabels=["Continuación","Desde cero","Pesos a cero"],ylim=(0,165),ylabel="Media restringida a 192 ejemplos")
    fig.legend([Line2D([0],[0],color=c,marker=m,lw=0) for c,m in zip(colors,markers,strict=True)],["Principal","Réplica"],
               bbox_to_anchor=(.5,.15),loc="center",frameon=False,ncol=2)
    fig.text(.056,.038,"IC 95 % por vida. Los casos que no recuperaron la meta cuentan como 192 ejemplos. Pesos a cero conserva anatomía, router y replay.",
             color="#425d69",fontsize=9)
    fig.savefig(ROOT/"analysis"/"phase5_3.png",dpi=165,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    draw()
