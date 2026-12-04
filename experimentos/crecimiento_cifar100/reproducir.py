"""Recalcula la tabla y el gráfico desde las observaciones emparejadas."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "registros.json"
OUTPUT = HERE.parents[1] / "salidas/crecimiento_cifar100/publicado"
SEEDS = (4101, 4102, 4103, 4104, 4105)
NAMES = {
    "ADAPTIVE": "Crecimiento adaptativo",
    "STATIC_SMALL": "Fija pequeña",
    "STATIC_FINAL": "Fija de igual tamaño final",
    "STATIC_COMPUTE": "Fija de cómputo comparable",
    "YOKED_COMPUTE": "Mismos aumentos, otro calendario",
}


def read_scores(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["scenario"] != "cifar100" or sorted(data["seeds"]) != list(SEEDS):
        raise ValueError("Se esperaba el protocolo de cinco semillas de CIFAR-100.")
    scores = {}
    for row in data["rows"]:
        key = row["seed"], row["condition"]
        accuracy = row["sealed_test_balanced_accuracy"]
        if key in scores or not 0 <= accuracy <= 1:
            raise ValueError(f"Registro repetido o inválido: {key}")
        scores[key] = accuracy * 100
    if set(scores) != {(seed, condition) for seed in SEEDS for condition in NAMES}:
        raise ValueError("Se requieren las 25 observaciones, una por semilla y condición.")
    return scores


def verificar_replica(trayectorias, carpeta=None):
    """Contrasta con los originales las métricas y los eventos de una repetición."""
    result_dir = HERE.parents[1] / "resultados/crecimiento_cifar100"
    replica = result_dir / "replica_5090.json" if carpeta is None else carpeta / "evaluacion.json"
    keys = read_scores(REFERENCE).keys()
    if read_scores(replica).keys() != keys:
        raise ValueError("Las campañas tienen parejas diferentes.")
    first, second = (json.loads(p.read_text()) for p in (REFERENCE, replica))
    if first["test_identity_sha256"] != second["test_identity_sha256"]:
        raise ValueError("El examen de la réplica es diferente.")
    tables = [{(r["seed"], r["condition"]): r for r in record["rows"]} for record in (first, second)]
    metrics = ("sealed_test_accuracy", "sealed_test_balanced_accuracy", "sealed_test_macro_f1")
    for k in keys:
        for metric in metrics:
            if tables[0][k][metric] != tables[1][k][metric]:
                raise ValueError(f"Discrepancia en {k}, {metric}.")
    if carpeta is None:
        observadas = json.loads((result_dir / "ejecucion.json").read_text())["trayectorias"]
    else:
        observadas = json.loads((carpeta / "trayectorias.json").read_text())
    if observadas != trayectorias:
        raise ValueError("Los pasos de crecimiento difieren entre las dos campañas.")
    origen = "Réplica publicada" if carpeta is None else "Entrenamiento local"
    print(f"{origen} · coinciden los 25 aciertos, los 25 aciertos balanceados, "
          "los 25 F1 macro y las cinco trayectorias.")


def summarize(scores):
    stats = {}
    for condition in NAMES:
        values = [scores[seed, condition] for seed in SEEDS]
        paired = [scores[seed, "ADAPTIVE"] - scores[seed, condition] for seed in SEEDS]
        delta = statistics.mean(paired)
        # t bilateral, 4 grados de libertad, redondeada como en el análisis original.
        half = 2.776 * statistics.stdev(paired) / math.sqrt(len(paired))
        stats[condition] = (statistics.mean(values), delta, delta - half, delta + half)
    return stats


def generate(path, output, *, compare=False, trajectories=None):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    scores = read_scores(path)
    stats = summarize(scores)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "comparacion.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("condicion", "n_semillas", "acierto_balanceado_pct",
                         "ventaja_adaptativa_pp", "ic95_inferior_pp", "ic95_superior_pp"))
        for condition, (mean, delta, low, high) in stats.items():
            writer.writerow([condition, len(SEEDS), *(f"{n:.6f}" for n in (mean, delta, low, high))])
            print(f"{NAMES[condition]:35} {mean:5.2f} %   Δ {delta:+6.2f} pp  [{low:+.2f}, {high:+.2f}]")
    with (output / "por_semilla.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("semilla", "condicion", "acierto_balanceado_pct"))
        writer.writerows((s, c, f"{scores[s,c]:.6f}") for s in SEEDS for c in NAMES)

    fig, axes = plt.subplots(1, 2 if trajectories else 1, squeeze=False,
                             figsize=(12 if trajectories else 8, 4.7), layout="constrained")
    ax = axes[0, -1]
    controls = list(NAMES)[1:]
    for index, key in enumerate(controls):
        _, d, low, high = stats[key]
        ax.errorbar(d, index, xerr=[[d-low], [high-d]], fmt="o", color="#08746d", capsize=5)
    ax.set_yticks(range(len(controls)), [NAMES[c] for c in controls])
    ax.invert_yaxis()
    ax.axvline(0, color="#506277", ls="--", lw=1)
    ax.grid(axis="x", alpha=.20)
    ax.set_title("Ventaja final de la red que crece", loc="left")
    ax.set_xlabel("Diferencia pareada de acierto (pp) con IC del 95 %")
    if trajectories:
        ax = axes[0, 0]
        for seed in SEEDS:
            trial = trajectories[str(seed)]
            steps = [0] + [e["paso"] for e in trial["cambios"]] + [trial["pasos"]]
            widths = [trial["ancho_inicial"]] + [e["ancho"] for e in trial["cambios"]]
            ax.step(steps, [*widths, widths[-1]], where="post", lw=1.6, label=str(seed))
        ax.set_yscale("log", base=2)
        ax.set_yticks([8,16,32,64,128,256,512], labels=["8","16","32","64","128","256","512"])
        ax.set(xlabel="Paso de entrenamiento", ylabel="Neuronas de la capa oculta")
        ax.set_title("Crecimiento por semilla", loc="left")
        ax.legend(fontsize=8, title="Semillas", ncols=2)
    fig.suptitle("CIFAR-100 · cinco semillas emparejadas · 12.000 pasos")
    fig.savefig(output / "crecimiento.png", dpi=165)
    plt.close(fig)
    if compare:
        ref = read_scores(REFERENCE)
        deviation = max(abs(scores[key] - ref[key]) for key in ref)
        print(f"Diferencia máxima respecto al registro publicado (25 aciertos): {deviation:.6f} pp")
    print(f"Tabla y gráfico en {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=OUTPUT)
    parser.add_argument("--verificar-replica", action="store_true",
                        help="También comprueba la repetición completa publicada de la 5090.")
    parser.add_argument("--verificar-entrenamiento", type=Path, metavar="CARPETA",
                        help="Comprueba evaluacion.json y trayectorias.json de una campaña local terminada.")
    args = parser.parse_args()
    history = json.loads((HERE / "trayectorias.json").read_text(encoding="utf-8"))
    if args.verificar_replica:
        verificar_replica(history)
    if args.verificar_entrenamiento is not None:
        verificar_replica(history, args.verificar_entrenamiento)
    generate(REFERENCE, args.salida, trajectories=history)
