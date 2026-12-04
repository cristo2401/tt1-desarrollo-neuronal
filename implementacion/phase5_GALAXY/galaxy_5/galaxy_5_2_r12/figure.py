"""Export the primary paired contrasts and the crossed capacity/similarity test."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from neurodev_galaxy2.durability import load_json
from world_r12 import ART, ROOT


def number(v):
    return f"{v:.1f}".replace(".",",")


def main():
    main = load_json(ART/"summary.json")["panels"]
    factorial = load_json(ROOT/"analysis"/"capacity_similarity"/"summary.json")["table"]
    fig,(left,right) = plt.subplots(1,2,figsize=(11.1,4.85),gridspec_kw=dict(width_ratios=(1.05,1)))
    fig.subplots_adjust(left=.105,right=.98,top=.82,bottom=.26,wspace=.24)
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["left","bottom"]].set_color("#99a4a7")
        ax.set_axisbelow(True)
        ax.tick_params(colors="#26373d")
    palette = ("#146165","#ab5026")
    keys = ("J","transfer","retention","acquire")
    for i,(p,name,marker) in enumerate((("main","Principal","o"),("replica","Réplica","s"))):
        vals = main[p]["contrasts"]["r11"]
        for j,key in enumerate(keys):
            z = vals[key]
            a = 100*z["mean"]
            lo,hi = np.asarray(z["ci"])*100
            left.errorbar(a,3-j+(.1 if not i else -.1),xerr=[[a-lo],[hi-a]],
                color=palette[i],capsize=3,fmt=marker,ms=5.5,lw=1.7,label=name if not j else None)
    left.axvline(0,color="#53606a",lw=1.)
    left.grid(axis="x",alpha=.18)
    left.set(yticks=np.arange(4),yticklabels=["Adquisición","Retención","Transferencia","Utilidad J"],
             ylim=(-.5,3.5), xlim=(-2.65,2.65),xticks=np.arange(-2,3),xlabel="Diferencia frente a R11 (puntos porcentuales)")
    left.set_title("Qué cambió en doce encuentros",loc="left",fontsize=13,fontweight="bold",pad=15)
    left.legend(loc="upper center",bbox_to_anchor=(.50,-.25),ncol=2,frameon=False,fontsize=9)
    for i,(similarity,label) in enumerate((("base","Mejor rama ≈ 75 %"),("near","Mejor rama ≈ 87,5 %"))):
        vals = [factorial[f"{similarity}_{c}"]["grow"] for c in (1,2)]
        centers = np.asarray([z["mean"] for z in vals])*100
        err = np.asarray([z["ci"] for z in vals]).T*100
        x=np.arange(2)+(i-.5)*.31
        bars=right.bar(x,centers,.29,color=palette[i],label=label)
        right.errorbar(x,centers,yerr=np.maximum(0,np.vstack((centers-err[0],err[1]-centers))),fmt="none",
                       ecolor="#25353a",capsize=3,lw=1)
        for pos,z in zip(x,vals,strict=True):
            right.text(pos,z["ci"][1]*100+2,number(z["mean"]*100)+" %",ha="center",fontsize=9)
    right.grid(axis="y",alpha=.18)
    right.set(ylim=(0,50),yticks=(0,10,20,30,40,50),yticklabels=["0 %","10 %","20 %","30 %","40 %","50 %"],
              xticks=(0,1),xticklabels=("Almacén lleno","Una plaza libre"),xlabel="Dos ramas ya entrenadas en ambos casos")
    right.set_title("Cuándo decidió construir",loc="left",fontsize=13,fontweight="bold",pad=15)
    right.legend(loc="upper center",bbox_to_anchor=(.5,-.25),ncol=2,frameon=False,fontsize=9,columnspacing=.9)
    fig.text(.105,.033,"Intervalos del 95 % por linaje. Cada celda del ensayo de capacidad contiene 384 situaciones emparejadas.",fontsize=9,color="#38464d")
    fig.savefig(ROOT/"analysis"/"decisiones_r12.png",dpi=175,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
