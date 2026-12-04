"""Paired performance intervals and interpretation of the very same labels in the novelty assay."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from arena_r11 import ART, ROOT
from neurodev_galaxy2.durability import load_json


def main():
    campaign = load_json(ART / "summary.json")["campaign"]
    diagnostic = load_json(ROOT / "analysis" / "novelty.json")["triads"]["uniform"]
    colors = ("#146567","#ad4d21")
    fig, (left, right) = plt.subplots(1,2,figsize=(10.6,4.65), gridspec_kw={"width_ratios":[1.16,1]})
    fig.subplots_adjust(left=.105,right=.985,top=.83,bottom=.25,wspace=.26)
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["bottom","left"]].set_color("#a1a5a9")
        ax.tick_params(colors="#263138", labelsize=10)
        ax.set_axisbelow(True)
    for i,(panel,label,marker) in enumerate((("main","Principal","o"),("replica","Réplica","s"))):
        paired = campaign["panels"][panel]["contrasts"][campaign["candidate"]+"-fixed16"]
        for j,key in enumerate(("transfer","retention","acquire")):
            z = paired[key]
            center = 100 * z["mean"]
            lo,hi = np.array(z["ci"]) * 100
            left.errorbar(center, 2-j + (.105 if i==0 else -.105), xerr=[[max(0,center-lo)],[max(0,hi-center)]],
                          fmt=marker, color=colors[i], capsize=3.5, ms=5.5, lw=1.8, label=label if not j else None)
    left.axvline(-2, color="#875464", ls="--", lw=1.15, label="Margen de −2 pp")
    left.axvline(0, color="#53606a", lw=1)
    left.grid(axis="x", alpha=.16)
    left.set(yticks=[2,1,0], yticklabels=["Transferencia","Retención","Adquisición"],ylim=(-.5,2.55),
             xlim=(-2.35,2.16), xticks=[-2,-1,0,1,2],
             xlabel="Diferencia frente a pedir siempre 16 (pp)")
    left.set_title("Rendimiento en los recorridos",loc="left",pad=17,fontweight="bold",fontsize=13)
    left.legend(loc="upper center",bbox_to_anchor=(.5,-.23), ncol=3,frameon=False,fontsize=8.2,columnspacing=.9)
    x = np.arange(2)
    for i,(key,label) in enumerate((("recognized_novel","Evidencia de novedad"),("native_novel","Decisión de crecer"))):
        percentages = [100*diagnostic[n][key]/768 for n in ("8","16")]
        bars = right.bar(x+(i-.5)*.35, percentages, .32, color=colors[i], label=label)
        right.bar_label(bars,labels=[f"{v:.1f}".replace(".",",")+" %" for v in percentages],padding=3,fontsize=9)
    right.grid(axis="y", alpha=.16)
    right.set(ylim=(0,112), yticks=[0,25,50,75,100], xticks=x, xticklabels=["8 etiquetas","16 etiquetas"])
    right.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{v:.0f} %"))
    right.set_title("Ante una regla nueva",loc="left",pad=17,fontweight="bold",fontsize=13)
    right.legend(loc="upper center",bbox_to_anchor=(.5,-.23), ncol=2,frameon=False,fontsize=8.2,columnspacing=1)
    fig.text(.105,.035,"Intervalos del 95 % por linaje en los recorridos. Diagnóstico con los mismos 768 tríos y un banco uniforme.",fontsize=9,color="#364149")
    fig.savefig(ROOT / "analysis" / "parada_adaptativa.png",dpi=170,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
