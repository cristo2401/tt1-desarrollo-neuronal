"""Descriptive figures only; never used by search, fitting, or decision rules."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from neurodev_galaxy2.durability import load_json
from galaxy46.common import ROOT,OUT

plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'figure.dpi':150,'savefig.dpi':170})
dest=OUT/'figures';dest.mkdir(parents=True,exist_ok=True)
rows=load_json(OUT/'diagnostics.json')['rows']
fig,axs=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
kinds=('MEAN','ORDERED','RECURRENT','DSL_WITNESS')
for ax,task,title in zip(axs,('GRID_MULTISCALE','SET_EPISODIC'),('Estructura espacial','Memoria episódica de conjuntos')):
    for j,n in enumerate((512,4096)):
        values=[[100*r['measurements']['1024']['outer']['accuracy'] for r in rows
                 if r['query']['mechanism']==task and r['kind']==k and r['train_n']==n] for k in kinds]
        x=np.arange(4)+(j-.5)*.36
        ax.bar(x,[np.mean(v) for v in values],.34,label=f'{n:,} ejemplos',color=('#6599d0','#164777')[j])
        for xx,vs in zip(x,values):ax.scatter(np.repeat(xx,len(vs)),vs,color='black',s=10,zorder=4)
    ax.set_xticks(range(4),['Promedio','Posición','GRU','Testigo DSL']);ax.set_ylim(0,100)
    ax.set_title(title);ax.set_ylabel('Exactitud exterior (%)');ax.axhline(50,color='gray',lw=.8,ls=':');ax.grid(axis='y',alpha=.2)
axs[0].legend(frameon=False,loc='upper left')
fig.suptitle('Diagnóstico sellado: 1.024 pasos, tres bloques por tarea\nControles de distinto tamaño; puntos = bloques independientes',fontsize=12)
fig.savefig(dest/'diagnostic.png');plt.close(fig)

analysis=load_json(OUT/'analysis.json')
pairs=[('DIVERSE/FUNCTIONAL minus DIVERSE/SNAPSHOT','Funcional − instantánea (primario)'),
       ('DIVERSE/FUNCTIONAL minus DIVERSE/BEST256','Funcional − mejor ensayo'),
       ('DIVERSE/BEST256 minus LOCAL/BEST256','Fábrica diversa − local (mejor ensayo)'),
       ('DIVERSE/FUNCTIONAL minus NOOP','Funcional − NOOP'),
       ('REPLICATION/FULL minus REPLICATION/INDEPENDENT','Réplica: FULL − independiente'),
       ('REPLICATION/FULL minus REPLICATION/BLIND','Réplica: FULL − BLIND')]
fig,ax=plt.subplots(figsize=(10,4.3),layout='constrained')
for i,(key,label) in enumerate(pairs):
    v=analysis['comparisons'][key]['B'];lo,hi=v['ci95_pp'];m=v['mean_pp']
    ax.errorbar(m,i,xerr=[[max(0,m-lo)],[max(0,hi-m)]],fmt='o',capsize=4,color='#164777' if i==0 else '#617b8f')
ax.set_yticks(range(len(pairs)),[label for _,label in pairs]);ax.invert_yaxis();ax.axvline(0,color='black',lw=.8)
ax.set_xlabel('Diferencia de exactitud B exterior (puntos porcentuales)');ax.grid(axis='x',alpha=.2)
ax.set_title('GALAXY.4.6: contrastes emparejados\nIC 95%; N=48 (réplica N=24); secundarios exploratorios',fontsize=12)
fig.savefig(dest/'paired_effects.png');plt.close(fig)
print(dest)
