"""Static scientific figure, generated from the immutable outer audit."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from neurodev_galaxy2.durability import load_json
from .common import OUT


def run():
    r = load_json(OUT/'analysis.json'); fig, axes = plt.subplots(2, 2, figsize=(14, 10), layout='constrained')
    fig.suptitle('GALAXY.4.6-R2 — réplica independiente y descubrimiento espacial', fontsize=16)
    names = ['NOOP', 'FUNCTIONAL/BEST256', 'FUNCTIONAL/MSE', 'FUNCTIONAL/RANK', 'STATIC_RANK']
    labels = ['NOOP', 'BEST256', 'MSE congelado', 'RANK congelado', 'Estático igualado']
    x = np.arange(len(names))
    for j, (f, color) in enumerate([('SET_EPISODIC', '#377eb8'), ('GRID_MULTISCALE', '#e78a32')]):
        axes[0, 0].bar(x+(j-.5)*.36, [100*r['means']['replication'][n]['by_family'][f]['B'] for n in names], .36, label=f, color=color)
    axes[0, 0].set(xticks=x, xticklabels=labels, ylabel='Precisión B (%)', ylim=(40, 100), title='Réplica: 32 bloques por familia')
    axes[0, 0].tick_params(axis='x', labelrotation=18); axes[0, 0].legend(fontsize=8)
    checks = [('replication/ALL/FUNCTIONAL/RANK minus FUNCTIONAL/BEST256', 'RANK − BEST256'),
              ('spatial/GRID_MULTISCALE/SPATIAL/SHORT minus UNIFORM/SHORT', 'SPATIAL − UNIFORM'),
              ('spatial/GRID_MULTISCALE/SPATIAL/SHORT minus CONTEXT/SHORT', 'SPATIAL − CONTEXT')]
    if r['horizon_choice'] != 'SHORT':
        checks.append(('spatial/GRID_MULTISCALE/SPATIAL/'+r['horizon_choice']+' minus SPATIAL/SHORT', r['horizon_choice']+' − SHORT'))
    for i, (k, label) in enumerate(checks):
        c = r['comparisons'][k]['B']; lo, hi = c['ci95_pp']; v = c['mean_pp']
        axes[0, 1].errorbar(v, i, xerr=[[v-lo], [hi-v]], fmt='o', capsize=4, color='#377eb8')
    axes[0, 1].axvline(0, color='gray', lw=1)
    axes[0, 1].set(yticks=range(len(checks)), yticklabels=[v for _, v in checks], xlabel='Diferencia B (pp), IC95% emparejado', title='Contrastes prerregistrados')
    names = ['NOOP', 'UNIFORM/SHORT', 'FUNCTIONAL/SHORT', 'CONTEXT/SHORT', 'SPATIAL/SHORT', 'DSL_WITNESS', 'ORDERED_MLP', 'TINY_CNN']
    labels = ['NOOP', 'Uniforme', 'Archivo R1', 'Contexto', 'Espacial', 'DSL humano', 'MLP ordenada', 'CNN pequeña']
    axes[1, 0].barh(labels, [100*r['means']['spatial'][n]['by_family']['GRID_MULTISCALE']['B'] for n in names],
                   color=['#377eb8']*5+['#888888']*3)
    axes[1, 0].set(xlim=(40, 100), xlabel='Precisión B (%)', title='Espacial: controles humanos fuera del buscador')
    axes[1, 0].invert_yaxis()
    for n, label in [('NOOP', 'NOOP'), ('FUNCTIONAL/RANK', 'RANK')]:
        before = 100*r['means']['replication']['PARENT']['A']; after = 100*r['means']['replication'][n]['A']
        axes[1, 1].plot([0, 1], [before, after], 'o-', label=label)
    axes[1, 1].set(xticks=[0, 1], xticklabels=['Antes de B', 'Después de B'], ylabel='Precisión A (%)', ylim=(40, 100), title='Retención A: objetivo todavía no protegido')
    axes[1, 1].legend()
    for ax in axes.flat:
        ax.grid(axis='y', alpha=.15); ax.spines[['top', 'right']].set_visible(False)
    out = OUT/'summary.png'; fig.savefig(out, dpi=150); plt.close(fig)
    print(out)


if __name__ == '__main__':
    run()
