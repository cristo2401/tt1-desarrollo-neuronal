"""Static report figure; consumes only the completed auditor artifact."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from neurodev_galaxy2.durability import load_json
from galaxy46r3.common import OUT

def main():
    a=load_json(OUT/'analysis.json')
    names=['SHORT','OLD_RANK','MSE','RANK','RESIDUAL','RIDGE','ADAPTIVE','ORACLE_OUTER']
    labels=['Ensayo corto','Ranking antiguo','MSE nuevo','Ranking nuevo','Residual','Ridge','Adaptativo','Oráculo*']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(13,5.5),gridspec_kw={'width_ratios':[1.25,1]})
    x=np.arange(len(names));w=.37
    for off,f,c,label in [(-w/2,'SET','#3b82f6','Memoria SET'),(w/2,'GRID','#f59e0b','Espacio GRID')]:
        y=[100*a['means'][n]['by_family'][f]['B'] for n in names]
        bars=ax.bar(x+off,y,w,label=label,color=c)
        for bar,v in zip(bars,y):ax.text(bar.get_x()+w/2,v+.7,f'{v:.1f}',ha='center',fontsize=7)
    counts={f:sum(r['method']=='SHORT' and r['family']==f for r in a['rows']) for f in ('SET','GRID')}
    ax.set(ylim=(0,100),ylabel='Precisión B externa (%)',
           title=f"Contextos cualificados: {counts['SET']} memoria / {counts['GRID']} espacio")
    ax.set_xticks(x,labels,rotation=38,ha='right');ax.legend(loc='upper right',frameon=False)
    ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)
    compare=names[1:-1]
    for j,n in enumerate(compare):
        r=a['comparisons']['ALL/'+n+' minus SHORT']['B'];m=r['mean_pp'];lo,hi=r['ci95_pp']
        bx.errorbar(m,j,xerr=[[m-lo],[hi-m]],fmt='o',color='#0f766e' if n=='ADAPTIVE' else '#475569',capsize=4)
        bx.text(hi+.2,j,f'{m:+.2f}',va='center',fontsize=9)
    bx.axvline(0,color='black',lw=1,ls='--');bx.set_yticks(range(len(compare)),labels[1:-1]);bx.invert_yaxis()
    bx.set(xlabel='Diferencia frente a ensayo corto (pp), IC95%',title='Comparaciones emparejadas; familias igualadas')
    bx.grid(axis='x',alpha=.16)
    fig.suptitle('GALAXY.4.6-R3 · Selector adaptado a la fábrica enriquecida',fontsize=15,fontweight='bold')
    fig.text(.5,.015,'* Oráculo retrospectivo optimista; no desplegable. IC individuales, no simultáneos. Primaria: ADAPTIVE − SHORT.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.07,1,.93]);fig.savefig(OUT/'summary.png',dpi=180);plt.close(fig)

if __name__=='__main__':main()
