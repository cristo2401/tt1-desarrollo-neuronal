"""Poda, regreso de habilidades, herencia y una vida de arena documentada."""

import gzip
import json
from collections import defaultdict
from statistics import mean

import numpy as np
from estilo import (
    AZUL,
    EXP,
    GRIS,
    NARANJA,
    ROOT,
    TINTA,
    VERDE,
    eje,
    escala_porcentual,
    figura,
    intervalo,
    leer_csv,
    leer_json,
    numero,
    titulo_panel,
)
from matplotlib.lines import Line2D


def poda():
    folder = EXP / "poda_por_dano"
    fashion = leer_json(folder / "examen_fashion.json")
    cnn = leer_json(folder / "examen_cnn_cifar100.json")["original"]
    fig = figura(
        "Cuánta poda toleraron dos redes entrenadas",
        "Los pesos supervivientes se mantuvieron congelados. Se compara la poda por daño estimado con retirar igual cantidad al azar.",
        "Fashion-MNIST se evaluó con tres redes densas y 9.000 imágenes. En CIFAR-100 se usaron cinco CNN con ramas y un examen interno de 5.000 imágenes.\n"
        "Los puntos son dosis medidas. El rombo marca la dosis por daño elegida en validación para cada arquitectura.",
    )
    for col in range(2):
        ax = eje(fig, (0.088 + 0.485 * col, 0.25, 0.392, 0.46))
        if col == 0:
            title = "Fashion-MNIST · neuronas densas"
            unit = "Neuronas retiradas en cada capa"
            vals = defaultdict(dict)
            for method in ("daño", "azar"):
                for r in fashion["rows"]:
                    if r["method"] == method:
                        vals[method].setdefault(r["dose"], []).append(r["accuracy"])
                if any(len(v) != 3 for v in vals[method].values()):
                    raise ValueError("En Fashion-MNIST se requieren tres redes por dosis.")
            selected = fashion["selected"]
        else:
            title = "CIFAR-100 · canales de la CNN con ramas"
            unit = "Fracción nominal de canales retirados"
            vals = {
                label: {r["dose"]: [r[key]] for r in cnn["summary"]}
                for label, key in (("daño", "damage"), ("azar", "random"))
            }
            selected = cnn["selected"]
        for method, name, color, style in (
            ("daño", "Por daño", VERDE, "-"),
            ("azar", "Al azar", NARANJA, "--"),
        ):
            doses = sorted(vals[method])
            acc = [mean(vals[method][q]) for q in doses]
            ax.plot(
                100 * np.array(doses), acc, label=name, color=color, ls=style, lw=2.2, marker="o", ms=4.6
            )
        chose = mean(vals["daño"][selected])
        ax.scatter(
            100 * selected, chose, s=92, marker="D", color=VERDE, edgecolor="white", lw=0.9, zorder=4
        )
        ax.annotate(
            f"{numero(100 * selected, 0)} % elegido\n{numero(chose)} % de acierto",
            xy=(100 * selected, chose),
            xytext=(5, 65) if col else (7, 54),
            ha="left",
            va="center",
            color=TINTA,
            fontsize=10,
            arrowprops={"arrowstyle": "-", "color": GRIS, "lw": 0.9, "shrinkB": 5},
        )
        ax.set(
            xlim=(-2, 102),
            ylim=(-3, 103),
            xticks=[0, 25, 50, 75, 100],
            yticks=[0, 25, 50, 75, 100],
            xlabel=unit,
        )
        escala_porcentual(ax)
        escala_porcentual(ax, horizontal=True)
        titulo_panel(ax, title)
        if col == 0:
            ax.set_ylabel("Acierto")
        else:
            ax.legend(loc="upper right", frameon=False, fontsize=10)
    return fig


def archivo():
    folder = EXP / "reutilizacion_de_ramas"
    panels = leer_json(folder / "paneles.json")
    groups = defaultdict(lambda: defaultdict(list))
    for r in leer_csv(folder / "retornos.csv"):
        groups[r["panel"], r["condicion"]][int(r["liga"])].append(float(r["acierto_al_regresar_pct"]))
    fig = figura(
        "Reactivar una rama cambió el acierto al regresar",
        "En el juego de balizas, el selector pudo recuperar una rama archivada antes de la primera partida de la regla que volvía.",
        "128 ligas y 512 regresos por condición y panel. A la izquierda, cada punto tenue representa una liga. IC del 95 % por remuestreo de ligas.\n"
        "El tiempo de recuperación incluye las habilidades previamente adquiridas y se restringe al horizonte de 96 partidas.",
    )
    arrivals = eje(fig, (0.134, 0.262, 0.346, 0.445), "x")
    recovery = eje(fig, (0.626, 0.262, 0.320, 0.445), "x")
    colors = (AZUL, VERDE)
    for i, panel in enumerate(("principal", "replica")):
        for j, arm in enumerate(("sin_reactivar", "selectivo")):
            evidence = panels[panel]["arms"][arm]
            color = colors[j]
            y = i + (-0.14 if j == 0 else 0.14)
            points = groups[panel, arm]
            if len(points) != 128 or any(len(v) != 4 for v in points.values()):
                raise ValueError("Las observaciones deben incluir cuatro regresos por liga y condición.")
            distribution = [mean(points[league]) for league in sorted(points)]
            estimate = evidence["metrics"]["arrival"]
            np.testing.assert_allclose(mean(distribution), estimate[0], rtol=0, atol=1e-9)
            jitter = np.random.default_rng(4101).uniform(-0.065, 0.065, len(distribution))
            arrivals.scatter(distribution, y + jitter, color=color, s=7, alpha=0.19, linewidths=0)
            for ax, triplet, decimals in (
                (arrivals, estimate, 1),
                (recovery, evidence["recovery"]["rm"], 1),
            ):
                intervalo(ax, *triplet, y, color, "s" if j == 0 else "o")
                ax.annotate(
                    numero(triplet[0], decimals),
                    (triplet[0], y),
                    xytext=(0, 9 if j == 0 else -14),
                    textcoords="offset points",
                    ha="center",
                    fontsize=10,
                    color=TINTA,
                    weight="bold",
                )
    for ax, label, limit in (
        (arrivals, "Acierto esperado", (0, 100)),
        (recovery, "Partidas hasta recuperar el nivel previo", (0, 50)),
    ):
        ax.set(
            yticks=[0, 1],
            yticklabels=["Principal", "Réplica"],
            ylim=(1.58, -0.58),
            xlim=limit,
            xlabel=label,
        )
    escala_porcentual(arrivals, horizontal=True)
    titulo_panel(arrivals, "Acierto antes de practicar")
    titulo_panel(recovery, "Práctica necesaria para recuperar")
    fig.legend(
        handles=[
            Line2D([], [], marker="s", ls="", color=AZUL, label="Selector sin reactivación"),
            Line2D([], [], marker="o", ls="", color=VERDE, label="Selector con reactivación"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.51, 0.831),
        ncols=2,
        frameon=False,
    )
    return fig


def herencia():
    data = leer_json(EXP / "herencia_y_memoria/descendientes.json")
    fig = figura(
        "Cómo crecieron los hijos que heredaron reglas",
        "Dos hijos del mismo progenitor nacieron con pesos nuevos. Uno copió las reglas y el otro recibió dos mutaciones al azar.",
        "Ascendencia G3 · 64 hijos por condición · 384 partidas por hijo. El área de aprendizaje resume el desempeño a lo largo de la práctica (0 a 100).\n"
        "El intervalo simultáneo del 95 % se calculó entre corridas. Incluye tanto una pequeña pérdida como una mejora.",
    )
    left = eje(fig, (0.084, 0.26, 0.36, 0.445))
    x = np.arange(2)
    for j, (arm, label, color) in enumerate(
        (("copia", "Copia", AZUL), ("mutante", "Dos mutaciones", NARANJA))
    ):
        values = [data["events"][f"3/{arm}"][event] for event in ("crece", "poda")]
        bars = left.bar(x + (j - 0.5) * 0.32, values, width=0.29, color=color, label=label)
        left.bar_label(bars, padding=4, fontsize=11, color=TINTA)
    left.set(
        xticks=x,
        xticklabels=["Crecimientos", "Podas"],
        ylim=(0, 240),
        ylabel="Intervenciones acumuladas",
    )
    left.legend(loc="upper right", frameon=False, fontsize=9)
    titulo_panel(left, "Cambios de estructura")
    right = eje(fig, (0.622, 0.26, 0.323, 0.445), "x")
    contrast = data["contrasts"]["copia"]
    values = np.array(contrast["units"])
    np.testing.assert_allclose(mean(values), contrast["mean"], atol=1e-9, rtol=0)
    right.scatter(values, np.linspace(-0.24, 0.24, len(values)), s=29, color=GRIS, alpha=0.78)
    intervalo(right, contrast["mean"], *contrast["ci"], 1, NARANJA, "D")
    right.text(
        contrast["mean"],
        0.79,
        f"+{numero(contrast['mean'])} puntos",
        ha="center",
        weight="bold",
        color=TINTA,
    )
    right.set(
        ylim=(1.50, -0.53),
        xlim=(-3.5, 4.3),
        yticks=[0, 1],
        yticklabels=["16 corridas", "Media e IC"],
        xlabel="Mutación menos copia (puntos de área)",
    )
    right.axvline(0, color=GRIS, ls="--", lw=1)
    titulo_panel(right, "Diferencia en aprendizaje")
    return fig


def continuo():
    data = leer_json(EXP / "herencia_y_memoria/aprendizaje_continuo.json")
    fig = figura(
        "Qué se conservó al regresar a ocho tareas",
        "Se evaluó a cada organismo al aprender, al volver con los pesos congelados y después de practicar de nuevo.",
        "Contexto inferido · 24 vidas emparejadas en cada panel · intervalos del 95 % por linaje. Ambos sistemas tienen el mismo presupuesto.\n"
        "El ajuste individual evalúa cada tarea al terminar su práctica. El último examen vuelve a evaluar las ocho tareas sobre el mismo organismo.",
    )
    keys = ("last", "retention", "continued_post", "after_third")
    cats = [
        "Última visita\ninicial",
        "Regreso\ncongelado",
        "Tras afinar\ncada tarea",
        "Examen\nconjunto",
    ]
    for i, panel in enumerate(("principal", "replica")):
        ax = eje(fig, (0.09 + i * 0.485, 0.278, 0.384, 0.416))
        rec = data["panels"][panel]["modes"]["inferred"]
        for label, arm, color, marker, offset in (
            ("Dinámica", "paired", VERDE, "o", -0.105),
            ("Fija", "fixed", AZUL, "s", 0.105),
        ):
            rows = [rec["table"][arm][k] for k in keys]
            avg = np.array([r["mean"] for r in rows]) * 100
            bounds = np.array([r["ci"] for r in rows]).T * 100
            ax.errorbar(
                np.arange(4) + offset,
                avg,
                yerr=[avg - bounds[0], bounds[1] - avg],
                fmt=marker,
                color=color,
                capsize=4,
                ms=7,
                elinewidth=1.8,
                label=label,
            )
        ax.set(
            xlim=(-0.53, 3.53), ylim=(45, 82), xticks=range(4), xticklabels=cats, yticks=[50, 60, 70, 80]
        )
        escala_porcentual(ax)
        titulo_panel(ax, "Panel principal" if i == 0 else "Réplica")
        if i == 0:
            ax.set_ylabel("Acierto balanceado")
    fig.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color=VERDE, label="Dinámica"),
            Line2D([], [], marker="s", ls="", color=AZUL, label="Fija"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.50, 0.831),
        ncols=2,
        frameon=False,
    )
    return fig


def vida():
    path = ROOT / "implementacion/phase8/phase8_5_r2/artifacts/mundos/l00-s0-v0.json.gz"
    with gzip.open(path, "rt") as f:
        recorded = json.load(f)["lives"][-1]["arms"]["atribucion"]
    state = leer_json(ROOT / "organismo_actual/pesos_y_estado.json")
    exams = np.array(recorded["exams"])
    ages = np.arange(0, state["edad"] + 1, 4)
    if exams.shape != (len(ages), 3) or recorded["terminal"] != state["sha256_estado"]:
        raise ValueError("El mundo y el checkpoint terminal no corresponden a la misma vida.")
    np.testing.assert_allclose(exams[-1], state["acierto_ABC"], atol=1e-10, rtol=0)
    fig = figura(
        "Una vida de 912 partidas, regla por regla",
        "Se siguió el primer mundo por identificador. Cada cuatro partidas se midió el acierto esperado en A, B y C.",
        "La franja muestra qué regla se practicó. Las tres curvas provienen del mismo organismo, con sus pesos congelados durante cada examen.\n"
        "El último punto corresponde al checkpoint distribuido. Esta trayectoria individual complementa los resultados de los paneles de ligas.",
    )
    colors = {"A": VERDE, "B": AZUL, "C": NARANJA}
    stripe = fig.add_axes((0.118, 0.73, 0.714, 0.047))
    stripe.set(xlim=(0, state["edad"]), ylim=(0, 1), xticks=[], yticks=[])
    stripe.set_frame_on(False)
    previous = 0
    for row in leer_csv(ROOT / "organismo_actual/calendario.csv"):
        a, b, t = int(row["primera_partida"]), int(row["ultima_partida"]), row["regla_practicada"]
        if a != previous + 1 or b < a:
            raise ValueError("Calendario no contiguo.")
        stripe.axvspan(a - 1, b, facecolor=colors[t], edgecolor="white", linewidth=1)
        stripe.text(
            (a - 1 + b) / 2,
            0.49,
            t,
            ha="center",
            va="center",
            color="white",
            fontsize=9.5,
            weight="bold",
        )
        previous = b
    if previous != state["edad"]:
        raise ValueError("Calendario incompleto.")
    stripe.text(-0.02, 0.50, "Práctica", transform=stripe.transAxes, ha="right", va="center", color=GRIS)
    ax = eje(fig, (0.118, 0.227, 0.714, 0.453))
    for i, (t, style) in enumerate(zip("ABC", ("-", "--", "-."))):
        ax.plot(ages, exams[:, i], color=colors[t], ls=style, lw=2.15)
    ax.set(
        xlim=(0, state["edad"]),
        ylim=(-2, 102),
        xticks=[0, 144, 288, 432, 576, 720, 864, 912],
        yticks=[0, 25, 50, 75, 100],
        xlabel="Partidas jugadas",
        ylabel="Acierto esperado",
    )
    escala_porcentual(ax)
    fig.text(0.854, 0.645, "Al terminar", fontsize=11, color=TINTA, weight="bold")
    for i, t in enumerate("ABC"):
        fig.text(
            0.854,
            0.575 - 0.085 * i,
            f"{t}   {numero(exams[-1, i])} %",
            fontsize=13,
            weight="bold",
            color=colors[t],
        )
    return fig
