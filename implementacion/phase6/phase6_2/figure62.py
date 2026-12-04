"""Show learning speed and the effect measured without a mentor, with actual life-paired intervals."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from base62 import OUT, PANELS
from common53 import check
from neurodev_galaxy2.durability import load_json,save_json
from stats62 import life_data,summarize

def main():
    check(OUT/"results_seal.json")
    check(OUT/"r1/results_seal.json")
    main=load_json(OUT/"results.json")["panels"]
    short=load_json(OUT/"r1/results.json")["panels"]
    budgets=np.array([0,1,2,4,8,12])
    labels=["Principal","Réplica"]
    colors=["#126959","#974414"]
    fig,axes=plt.subplots(1,2,figsize=(11.3,4.2),gridspec_kw={"width_ratios":[1.22,1]})
    fig.subplots_adjust(top=.84,bottom=.22,left=.085,right=.97,wspace=.52)
    all_points={}
    for g,p in enumerate(PANELS):
        cases=[]
        for i in range(load_json(OUT/"choice.json")["n"]):cases+=life_data(p,i)[1]
        points=[summarize(cases,lambda c,t=t:c["curve"][3,t]-c["curve"][0,t],True) for t in budgets]
        all_points[p]=points
        y=np.asarray([a["mean"] for a in points])*100
        e=np.array([a["ci"] for a in points]).T*100
        axes[0].fill_between(budgets*16,*e,color=colors[g],alpha=.12)
        axes[0].plot(budgets*16,y,marker=("o","s")[g],lw=2,color=colors[g],ms=4,label=labels[g])
        rows=[short["r1_"+p]["conjunto"]["A"][1],short["r1_"+p]["conjunto"]["A"][-1],
              main[p]["conjunto"]["A"][1],main[p]["conjunto"]["A"][-1]]
        for j,row in enumerate(rows):
            m=row["mean"]*100
            lo,hi=np.asarray(row["ci"])*100
            axes[1].errorbar(m,3-j+(.10 if g==0 else -.10),xerr=[[m-lo],[hi-m]],fmt=("o","s")[g],color=colors[g],capsize=3,ms=5)
    axes[0].set(title="Durante la lección de 192 ejemplos",xlabel="Ejemplos recibidos por el alumno",ylabel="Ventaja sobre práctica uniforme (pp)")
    axes[0].set_xticks([0,32,64,128,192]);axes[0].axhline(0,c="#697071",lw=.8)
    axes[0].grid(axis="y",lw=.5,color="#d8dedc")
    axes[1].set(title="Al evaluar al alumno por su cuenta",xlabel="Ventaja sobre práctica uniforme (pp)")
    axes[1].set_yticks([3,2,1,0],["32 · inmediato","32 · diferido","192 · inmediato","192 · diferido"])
    axes[1].axvline(0,c="#697071",lw=.8);axes[1].axvline(2,ls="--",lw=1,color="#6d7681")
    axes[1].set_ylim(-.48,3.48);axes[1].grid(axis="x",lw=.5,color="#d8dedc")
    for ax in axes:
        ax.title.set(fontsize=13,fontweight="bold")
        ax.spines[["top","right"]].set_visible(False);ax.set_axisbelow(True)
    handles=[Line2D([],[],marker=s,color=c,lw=1.8,label=l) for s,c,l in zip(("o","s"),colors,labels)]
    handles.append(Line2D([],[],ls="--",color="#6d7681",lw=1,label="Umbral diferido de 2 pp"))
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.51,.006),ncol=3,frameon=False,fontsize=9)
    fig.savefig(OUT/"ensenanza.png",dpi=165,facecolor="white")
    plt.close(fig)
    save_json(OUT/"curva_aprendizaje.json",dict(steps=budgets.tolist(),panels=all_points))

if __name__=="__main__":main()
