"""Regenera las tres figuras del informe a partir de los registros publicados."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUT = Path(__file__).resolve().parent
DATA = OUTPUT.parents[2] / "experimentos"
TEAL = "#006e70"
BLUE = "#38557d"
ORANGE = "#a65313"
GRAY = "#61717b"
STYLES = [(TEAL, "o", "-"), (BLUE, "s", "--"), (ORANGE, "^", "-.")]


def read_json(folder, filename):
    return json.loads((DATA / folder / filename).read_text(encoding="utf-8"))


def panels():
    fig, axes = plt.subplots(1, 2, figsize=(6.45, 2.43), layout="constrained")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", lw=0.45, color="#d8e1e4")
        ax.set_axisbelow(True)
    return fig, axes


def save(fig, name):
    fig.savefig(OUTPUT / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def growth():
    folder = "crecimiento_cifar100"
    validation = defaultdict(list)
    with (DATA / folder / "validacion_por_paso.csv").open(encoding="utf-8") as source:
        for row in csv.DictReader(source):
            validation[row["condicion"], int(row["paso"])].append(float(row["acierto_balanceado_validacion_pct"]))
    fig, (left, right) = panels()
    conditions = [("ADAPTIVE", "Adaptativa"), ("STATIC_FINAL", "Fija, tamaño final"), ("STATIC_COMPUTE", "Fija, igual cómputo")]
    for (condition, label), (color, _, line) in zip(conditions, STYLES):
        steps = sorted(step for group, step in validation if group == condition)
        left.plot([step / 1000 for step in steps], [mean(validation[condition, step]) for step in steps],
                  color=color, linestyle=line, label=label)
    left.set(xlabel="Miles de pasos", ylabel="Acierto en validación (%)", xticks=[0, 3, 6, 9, 12], ylim=(0, 31))
    left.legend(loc="lower right")
    trials = read_json(folder, "registros.json")
    scores = {(r["seed"], r["condition"]): 100 * r["sealed_test_balanced_accuracy"] for r in trials["rows"]}
    controls = [("STATIC_SMALL", "Fija pequeña"), ("STATIC_FINAL", "Igual tamaño"), ("STATIC_COMPUTE", "Igual cómputo"), ("YOKED_COMPUTE", "Otro calendario")]
    for index, (control, _) in enumerate(controls):
        deltas = [scores[seed, "ADAPTIVE"] - scores[seed, control] for seed in trials["seeds"]]
        offsets = [(i - 2) * .078 for i in range(len(deltas))]
        right.scatter(deltas, [index + offset for offset in offsets], s=13, color=TEAL, zorder=3)
    right.axvline(0, color=GRAY, lw=.8, ls=":")
    right.set(yticks=range(4), yticklabels=[label for _, label in controls], xlabel="Ventaja adaptativa en el examen (pp)",
              xticks=[0, 3, 6, 9, 12], xlim=(-1, 13.1), ylim=(3.45, -.45))
    save(fig, "crecimiento")


def pruning():
    folder = "poda_por_dano"
    networks = read_json(folder, "examen_fashion.json")["rows"]
    worlds = read_json(folder, "arena_balizas.json")["frozen"]
    fig, (left, right) = panels()
    for method, (color, marker, line) in zip(["daño", "azar", "magnitud"], STYLES):
        doses = sorted({row["dose"] for row in networks if row["method"] == method})
        scores = [mean(r["accuracy"] for r in networks if r["method"] == method and r["dose"] == d) for d in doses]
        left.plot([100 * d for d in doses], scores, color=color, ls=line, marker=marker, ms=3, label=method.capitalize())
        rows = sorted((r for r in worlds if r["method"] == method), key=lambda r: r["dose"])
        if rows:
            right.plot([100 * r["dose"] for r in rows], [-r["worst"] for r in rows],
                       color=color, ls=line, marker=marker, ms=3, label=method.capitalize())
    left.set(xlabel="Unidades retiradas por capa (%)", ylabel="Acierto en Fashion-MNIST (%)",
             xticks=[0, 25, 50, 75, 87.5], xticklabels=["0", "25", "50", "75", "87,5"], ylim=(20, 93))
    right.set(xlabel="Patrones elegibles retirados (%)", ylabel="Pérdida en la peor habilidad (pp)",
              xticks=[0, 25, 50, 75, 100], ylim=(-2, 51))
    left.legend(loc="lower left")
    right.legend(loc="upper left")
    save(fig, "poda")


def retention():
    records = read_json("herencia_y_memoria", "aprendizaje_continuo.json")["panels"]
    fig, (left, right) = panels()
    for name, label, offset, (color, marker, line) in zip(
            ["principal", "replica"], ["Principal", "Réplica"], [-.065, .065], STYLES):
        data = records[name]["modes"]["inferred"]
        stages = [data["table"]["paired"][k] for k in ["last", "retention", "continued_post", "after_third"]]
        recovery = [data["recovery"]["paired"][k]["restricted_examples"] for k in ["continued", "scratch", "zeroed"]]
        for ax, rows, scale in [(left, stages, 100), (right, recovery, 1)]:
            means = [r["mean"] * scale for r in rows]
            errors = [[(r["mean"] - r["ci"][0]) * scale for r in rows],
                      [(r["ci"][1] - r["mean"]) * scale for r in rows]]
            ax.errorbar([i + offset for i in range(len(rows))], means, yerr=errors, color=color,
                        marker=marker, ms=3.5, capsize=2, label=label, ls=line if ax is left else "none")
    left.set(xticks=range(4), xticklabels=["Última\npráctica", "Examen\ncongelado", "Ajuste\nindividual", "Examen\nconjunto"],
             ylabel="Acierto (%)", ylim=(51, 79))
    right.set(xticks=range(3), xticklabels=["Conservar\npesos", "Empezar\nde cero", "Mismas ramas,\npesos a cero"],
              ylabel="Ejemplos hasta recuperar", ylim=(70, 160), xlim=(-.5, 2.5))
    right.legend(loc="upper left")
    save(fig, "retencion")


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "legend.frameon": False, "axes.spines.right": False,
                         "lines.linewidth": 1.65, "axes.edgecolor": GRAY, "pdf.fonttype": 42})
    growth()
    pruning()
    retention()
