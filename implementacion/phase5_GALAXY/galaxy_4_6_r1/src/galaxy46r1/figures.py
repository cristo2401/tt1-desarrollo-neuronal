"""Descriptive figures from already sealed outcomes; no fitting or selection."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from neurodev_galaxy2.durability import load_json
from .common import OUT


def main():
    r = load_json(OUT/'analysis.json')
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={'width_ratios': [1.35, 1]})
    comparisons = [
        ('Ranking − mejor prueba corta', 'FUNCTIONAL/RANK minus FUNCTIONAL/BEST256'),
        ('Ranking − regresión', 'FUNCTIONAL/RANK minus FUNCTIONAL/MSE'),
        ('Fábrica funcional − genética\n(ambas con mejor prueba)', 'FUNCTIONAL/BEST256 minus GENETIC/BEST256'),
        ('Fábrica funcional − uniforme\n(ambas con mejor prueba)', 'FUNCTIONAL/BEST256 minus UNIFORM/BEST256')]
    for i, (label, key) in enumerate(comparisons):
        v = r['comparisons'][key]['B']; mean = v['mean_pp']; lo, hi = v['ci95_pp']
        axes[0].errorbar(mean, i, xerr=[[mean-lo], [hi-mean]], fmt='o',
                         color='#087f8c' if i == 0 else '#596678', capsize=4, markersize=7)
        axes[0].text(hi+.08, i, f'{mean:+.2f}', va='center', fontsize=10)
    axes[0].set_yticks(range(4), [x[0] for x in comparisons]); axes[0].invert_yaxis()
    axes[0].axvline(0, color='#a8b0ba', lw=1); axes[0].set_xlim(-1.1, 3.95)
    axes[0].set_title('Selección: ventaja local confirmada', loc='left', fontweight='bold', pad=15)
    axes[0].set_xlabel('Diferencia en B (puntos porcentuales), IC95%; N=32')
    methods = [('NOOP', 'NOOP'), ('Genética\nmejor prueba', 'GENETIC/BEST256'),
               ('Funcional\nmejor prueba', 'FUNCTIONAL/BEST256'), ('Funcional\nregresión', 'FUNCTIONAL/MSE'),
               ('Funcional\nranking', 'FUNCTIONAL/RANK')]
    heights = [r['memories'][m]['memory_Q']['reset_effect_pp'] for _, m in methods]
    axes[1].bar(range(5), heights, color=['#adb5bd', '#adb5bd', '#596678', '#619ea4', '#087f8c'], width=.65)
    for i, h in enumerate(heights):
        axes[1].text(i, h+.2, f'{h:.2f}', ha='center', fontsize=10)
    axes[1].set_xticks(range(5), [l for l, _ in methods], fontsize=9)
    axes[1].set_ylim(0, 9.3)
    axes[1].set_ylabel('Pérdida de precisión al borrar Q (pp)')
    axes[1].set_title('Memoria: el estado ya influye de forma útil', loc='left', fontweight='bold', pad=15)
    axes[1].text(.02, .92, 'Segunda llamada · SET_EPISODIC · N=16\nMedias descriptivas, sin intervalos en este panel',
                 transform=axes[1].transAxes, fontsize=9, color='#596678')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='x' if ax is axes[0] else 'y', alpha=.15); ax.set_axisbelow(True)
    fig.suptitle('GALAXY.4.6-R1 — Evaluación independiente', x=.04, ha='left', fontsize=17, fontweight='bold')
    fig.text(.04, .015, 'No prueba superioridad del ranking sobre regresión ni de la fábrica sobre uniforme. '
             'La conservación de A sigue pendiente.', fontsize=10, color='#596678')
    fig.tight_layout(rect=(0, .06, 1, .93), w_pad=2.5)
    directory = OUT/'figures'; directory.mkdir(exist_ok=True)
    fig.savefig(directory/'outcomes.png', dpi=180, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
