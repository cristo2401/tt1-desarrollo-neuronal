from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from neurodev_galaxy2.durability import load_json
from galaxy52.common import OUT

s=load_json(OUT/'summary.json')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
colors={'SET':'#2463a6','GRID':'#c5622f'}
ax=axs[0,0]
x=np.arange(2)
for j,(mode,label,color) in enumerate([('intact','Estado intacto','#2463a6'),('reset','Estado borrado','#999999'),('permute','Estado permutado','#c5622f')]):
    vals=[100*s['families'][f]['policies']['LONG'][mode]['mean'] for f in ('SET','GRID')]
    ax.bar(x+(j-1)*.23,vals,.22,label=label,color=color)
    for xx,v in zip(x+(j-1)*.23,vals):ax.text(xx,v+1,f'{v:.1f}',ha='center',fontsize=9)
ax.set(xticks=x,xticklabels=['SET','GRID'],ylim=(0,110),ylabel='Precisión de consulta (%)',title='A. El estado transporta información útil')
ax.legend(loc='lower right',fontsize=9)
ax=axs[0,1]
for f in ('SET','GRID'):
    for variant,style in [('LONG','-'),('CURRICULUM','--')]:
        y=[100*s['families'][f]['delays'][variant][str(d)]['mean'] for d in (1,2,4)]
        ax.plot([1,2,4],y,marker='o',ls=style,color=colors[f],label=f+(' · currículo' if variant=='CURRICULUM' else ' · demora 1'))
ax.axhline(50,color='#999999',ls=':',lw=1)
ax.set(xticks=[1,2,4],ylim=(40,104),xlabel='Llamadas entre escritura y respuesta',ylabel='Precisión (%)',title='B. Recordar una llamada no basta para demoras largas')
ax.legend(fontsize=8)
ax=axs[1,0]
for j,(name,label,color) in enumerate([('ORIGINAL_NOOP','Sin pieza','#999999'),('ORIGINAL','Pieza seleccionada','#2463a6')]):
    y=[100*s['families'][f]['variants'][name]['intact']['mean'] for f in ('SET','GRID')]
    ci=[s['families'][f]['variants'][name]['intact']['ci95'] for f in ('SET','GRID')]
    err=np.array([[v-100*c[0] for v,c in zip(y,ci)],[100*c[1]-v for v,c in zip(y,ci)]])
    ax.bar(x+(j-.5)*.3,y,.28,label=label,color=color,yerr=err,capsize=3)
    for xx,v in zip(x+(j-.5)*.3,y):ax.text(xx,v+4,f'{v:.1f}',ha='center',fontsize=9)
ax.set(xticks=x,xticklabels=['SET original','GRID original'],ylim=(0,100),ylabel='Precisión de segunda llamada (%)',title='C. Puente a las tareas originales · IC95 por contexto')
ax.legend(loc='upper right',fontsize=9)
ax=axs[1,1]
policies=['NOOP','SIZE','UNIFORM','SHORT','LONG']
for f in ('SET','GRID'):
    vals=[100*s['families'][f]['policies'][p]['intact']['mean'] for p in policies]
    ax.plot(range(5),vals,marker='o',label=f,color=colors[f])
ax.set(xticks=range(5),xticklabels=['NOOP','Tamaño','Aleatoria','Corta','Larga'],ylim=(45,104),ylabel='Precisión de consulta (%)',title='D. Comparación de selección · mismo menú')
ax.legend()
fig.suptitle('GALAXY.5.2 · Memoria causal demostrada en SET; cobertura espacial y duración aún limitadas',fontsize=14)
fig.savefig(OUT/'overview.png',dpi=160)
print(OUT/'overview.png')
