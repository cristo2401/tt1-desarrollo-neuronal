"""Publication figure from the sealed Phase 6.0 summary."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parent
    summary = json.loads((root / "artifacts/summary.json").read_text())["moments"]
    returned = summary["return"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 4.0), layout="constrained")
    for ax in (left, right):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.grid(axis="x", color="#DFE4E8", linewidth=.7)
        ax.set_axisbelow(True)
    panel_y = np.array([1., 0.])
    for arm, shift, color, label in (("cut", .13, "#167D73", "Cortar la ruta"), ("delete", -.13, "#963F31", "Borrar la rama")):
        for i, panel in enumerate(("principal", "replica")):
            e = returned[panel]["effects"][arm]["free_target"]
            x = 100 * e["mean"]
            lo, hi = np.array(e["ci"]) * 100
            pos = panel_y[i] + shift
            left.errorbar(x, pos, xerr=[[x - lo], [hi - x]], fmt="o", capsize=3, markersize=6,
                          color=color, lw=1.6, label=label if i == 0 else None)
            left.text(hi + .8, pos, f"{x:.1f}".replace(".", ","), ha="left", va="center", fontsize=9, color=color)
    left.set(yticks=panel_y, yticklabels=["Principal", "Réplica"], xlim=(-1.2, 39), ylim=(-.53, 1.55),
             xlabel="Descenso de exactitud balanceada en A (pp)")
    left.set_title("Daño tras el regreso a A\ncon búsqueda en el replay", loc="left", fontweight="bold", fontsize=12)
    left.legend(loc="upper left", bbox_to_anchor=(0, -.20), ncol=2, frameon=False, fontsize=9, handlelength=1.3)

    names = ["text20", "har", "k49lt", "cifar100"]
    y = np.arange(3, -1, -1)
    for moment, shift, color, label in (("return", .17, "#304E76", "Al regresar a A"),
                                        ("retained", -.17, "#AD8952", "Checkpoint histórico")):
        values = [sum(v["by_domain"][d]["counts"]["confirmed"] for v in summary[moment].values()) for d in names]
        right.barh(y + shift, values, height=.28, color=color, label=label)
        for pos, value in zip(y + shift, values, strict=True):
            right.text(value + 2.5, pos, str(value), va="center", fontsize=9, color=color)
    right.set(yticks=y, yticklabels=["20 Newsgroups", "UCI HAR", "K49", "CIFAR-100"], xlim=(0, 196),
              xticks=[0, 48, 96, 144, 192], xlabel="Casos confirmados de 192 oportunidades por dominio")
    right.set_title("Lesiones detectadas en soporte\ny confirmadas en el juez", loc="left", fontweight="bold", fontsize=12)
    right.legend(loc="upper left", bbox_to_anchor=(0, -.20), ncol=2, frameon=False, fontsize=9, handlelength=1.3)
    fig.savefig(root / "artifacts/lesiones.png", dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
