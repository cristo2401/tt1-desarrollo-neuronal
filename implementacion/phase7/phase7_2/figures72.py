"""Publication figures for league endpoints and cross-play. Two independent panels on common axes."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from base72 import OUT,PANELS,ARMS,CUTS
from judge72 import NODES

LABELS={"din_reciente":"Dinámico · reciente","din_archivo":"Dinámico · archivo",
        "fija_reciente":"Anatomía fija · reciente","fija_archivo":"Anatomía fija · archivo",
        "recolector":"Recolector"}
COLORS={"din_reciente":"#006a98","din_archivo":"#006a98","fija_reciente":"#a74615",
        "fija_archivo":"#a74615","recolector":"#48525e"}
MATRIX_LABELS=["Din. rec. 96","Din. arch. 96","Fija rec. 96","Fija arch. 96","Din. rec. 32","Din. arch. 64","Recolector"]


def draw(result,sec):
    fig,axes=plt.subplots(1,2,figsize=(11.2,4.6),sharey=True,layout="constrained")
    for p,ax in zip(PANELS,axes,strict=True):
        es=result[p]["estimates"]
        for arm in ARMS:
            v=[es[f"normal/{arm}/nuevos{t}"] for t in CUTS]
            x=np.array(CUTS)*8
            color=COLORS[arm]
            ax.fill_between(x,[e["lo"] for e in v],[e["hi"] for e in v],color=color,alpha=.075)
            ax.plot(x,[e["mean"] for e in v],marker="s" if arm.endswith("archivo") else "o",
                    ls="--" if arm.endswith("archivo") else "-",lw=1.9,c=color,label=LABELS[arm],ms=4.7)
        ref=es["normal/recolector/media"]
        ax.axhspan(ref["lo"],ref["hi"],color=COLORS["recolector"],alpha=.07)
        ax.axhline(ref["mean"],c=COLORS["recolector"],ls=":",lw=1.8,label="Recolector")
        ax.set_xticks(x)
        ax.set_ylim(0,56)
        ax.set_xlabel("Partidas de liga por jugador")
        ax.set_title("Principal" if p=="principal" else "Réplica",loc="left",fontweight="bold")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
    axes[0].set_ylabel("Puntos ante cuatro familias nuevas (0–100)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncols=3,frameon=False,fontsize=9)
    fig.suptitle("Generalización a rivales reservados durante la liga",fontsize=15)
    fig.savefig(OUT/"curvas.png",dpi=170)
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,6.2),sharey=True,layout="constrained")
    for p,ax in zip(PANELS,axes,strict=True):
        raw=result[p]["matrix"]["cells"]
        mat=np.zeros((len(NODES),)*2)
        for i,left in enumerate(NODES):
            for j,right in enumerate(NODES):
                mat[i,j]=raw[left+"|"+right]["mean"] if i<=j else 100-raw[right+"|"+left]["mean"]
        im=ax.imshow(mat,vmin=20,vmax=80,cmap="RdBu")
        for (i,j),v in np.ndenumerate(mat):
            ax.text(j,i,f"{v:.1f}".replace(".",","),ha="center",va="center",fontsize=8.6,
                    color="white" if v<31 or v>69 else "#17222d")
        ax.set_xticks(range(len(NODES)),MATRIX_LABELS,rotation=45,ha="right",fontsize=8.2)
        ax.set_yticks(range(len(NODES)),MATRIX_LABELS,fontsize=8.5)
        ax.set_title("Principal" if p=="principal" else "Réplica",fontweight="bold")
        ax.tick_params(length=0,pad=5)
        ax.spines[:].set_visible(False)
    bar=fig.colorbar(im,ax=axes,shrink=.76,pad=.02)
    bar.set_label("Puntuación de la fila frente a la columna")
    fig.suptitle("Matriz de encuentros entre políticas congeladas",fontsize=15)
    fig.savefig(OUT/"matriz.png",dpi=170)
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10.5,4.1),sharex=True,sharey=True,layout="constrained")
    groups=("todas","reusar","crecer","reactivar","podar","archivar")
    labels=("Todas","Reusar","Crecer","Reactivar","Podar","Archivar")
    for p,ax in zip(PANELS,axes,strict=True):
        for y,k in enumerate(groups):
            d=sec[p]["groups"][k]["four"]
            ax.errorbar(d["mean"],y,xerr=[[d["mean"]-d["lo"]],[d["hi"]-d["mean"]]],
                        marker="o",color="#12698a" if k=="todas" else "#565a73",capsize=3,lw=1.6)
        ax.axvline(0,ls="--",lw=1,color="#855530")
        ax.set_yticks(range(len(groups)),labels)
        ax.set_xlabel("Ejecutar menos omitir la transacción (puntos)")
        ax.set_title("Principal" if p=="principal" else "Réplica",fontweight="bold")
        ax.grid(axis="x",alpha=.20)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle("Efecto de una decisión estructural tras cuatro partidas posteriores",fontsize=14)
    fig.savefig(OUT/"transacciones.png",dpi=170)
    plt.close(fig)
