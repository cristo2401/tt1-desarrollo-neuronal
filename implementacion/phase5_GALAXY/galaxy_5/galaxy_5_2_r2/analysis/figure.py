import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from galaxy52r2.common import OUT
from neurodev_galaxy2.durability import load_json

def main():
    s=load_json(OUT/'summary.json')
    policies=['RAW_BASE','RAW_DIRECT','RAW_SPARSE','RAW_RIDGE','LIBRARY_BASE','LIBRARY_SPARSE','SHUFFLED_BASE']
    names=['Base','Similitud','Disperso','Regresión','Biblioteca','Ambos','Bloques barajados']
    fig,axs=plt.subplots(2,2,figsize=(14,10),layout='constrained')
    colors={'SET':'#1976b5','GRID':'#d36d1d'}
    for ax,metric,title in [(axs[0,0],'primary','Exactitud de consulta · demoras entrenadas 1 y 2'),
                            (axs[0,1],'4','Transferencia temporal · demora 4 no entrenada')]:
        for j,layout in enumerate(('SET','GRID')):
            rows=[s['families'][layout][p][metric] for p in policies]
            y=np.array([r['mean'] for r in rows])*100
            err=np.array([[r['mean']-r['ci'][0],r['ci'][1]-r['mean']] for r in rows]).T*100
            ax.errorbar(np.arange(len(policies))+(j-.5)*.16,y,yerr=err,fmt='o',capsize=3,color=colors[layout],label=layout)
        ax.set_xticks(range(len(policies)),names,rotation=28,ha='right');ax.set_ylim(44,103)
        ax.axhline(50,color='gray',ls=':',lw=1);ax.set_ylabel('Exactitud (%)');ax.set_title(title)
        ax.grid(axis='y',alpha=.2);ax.legend(frameon=False)
    ax=axs[1,0];rows=[s['primary_contrasts'][k] for k in ('dictionary','library_order','combined')]
    labels=['Diccionario − similitud','Biblioteca − barajado','Ambos − base']
    vals=np.array([r['mean'] for r in rows])*100
    err=np.array([[r['mean']-r['ci'][0],r['ci'][1]-r['mean']] for r in rows]).T*100
    ax.errorbar(vals,range(3),xerr=err,fmt='o',color='#624099',capsize=5)
    ax.set_yticks(range(3),labels);ax.axvline(0,color='gray',ls=':');ax.invert_yaxis()
    ax.set_xlabel('Diferencia (puntos porcentuales)');ax.set_title('Contrastes principales · IC 98,33%');ax.grid(axis='x',alpha=.2)
    ax=axs[1,1]
    for j,layout in enumerate(('SET','GRID')):
        rows=[s['families'][layout][p]['reset_drop'] for p in policies]
        vals=np.array([r['mean'] for r in rows])*100
        err=np.array([[r['mean']-r['ci'][0],r['ci'][1]-r['mean']] for r in rows]).T*100
        ax.errorbar(np.arange(len(policies))+(j-.5)*.16,vals,yerr=err,fmt='o',capsize=3,color=colors[layout],label=layout)
    ax.set_xticks(range(len(policies)),names,rotation=28,ha='right');ax.set_ylim(-4,54)
    ax.axhline(0,color='gray',ls=':');ax.set_ylabel('Caída por borrar estado (pp)')
    ax.set_title('Uso causal de memoria · demoras 1 y 2');ax.grid(axis='y',alpha=.2)
    fig.suptitle('GALAXY.5.2 R2 · 32 contextos externos · diccionario y biblioteca congelados',fontsize=15)
    fig.savefig(OUT/'overview.png',dpi=160);plt.close(fig)

if __name__=='__main__':main()
