"""Resultados de clasificación, curvas de validación y controles del diccionario."""

import hashlib
from collections import defaultdict
from math import sqrt
from statistics import mean, stdev

import numpy as np
from estilo import (
    AZUL,
    CLARO,
    EXP,
    GRIS,
    NARANJA,
    ROOT,
    TINTA,
    VERDE,
    eje,
    escala_porcentual,
    escribir_csv,
    figura,
    intervalo,
    leer_csv,
    leer_json,
    numero,
    titulo_panel,
)
from matplotlib.lines import Line2D

VISUAL = EXP / "diccionario_visual"
CRECER = EXP / "crecimiento_cifar100"
SEMILLAS = set(range(4101, 4106))
T95 = {3: 4.30265273, 5: 2.77644511}


def arquitecturas(salida):
    growth = leer_json(CRECER / "registros.json")
    compact = leer_json(VISUAL / "examen_18_epocas.json")
    pure = leer_json(VISUAL / "examen.json")
    hybrid = leer_json(VISUAL / "examen_hibrido.json")
    if len({s["test_sha256"] for s in (compact, pure, hybrid)}) != 1 or any(
        s["n"] != 10000 for s in (compact, pure, hybrid)
    ):
        raise ValueError("Los tres exámenes visuales deben compartir las 10.000 imágenes oficiales.")

    # El estudio de crecimiento identificó el examen mediante el nombre y el digest binario.
    raw_hash = bytes.fromhex(hybrid["test_sha256"])
    if hashlib.sha256(b"test.bin" + raw_hash).hexdigest() != growth["test_identity_sha256"]:
        raise ValueError("El examen de crecimiento corresponde a imágenes diferentes.")

    # Cada fila se conserva por semilla. La columna de espejo queda vacía si el estudio midió una vista.
    rows = []
    for label, key in [
        ("Fija pequeña", "STATIC_SMALL"),
        ("Fija de cómputo similar", "STATIC_COMPUTE"),
        ("Fija de tamaño final", "STATIC_FINAL"),
        ("Otro calendario", "YOKED_COMPUTE"),
        ("Densa que crece", "ADAPTIVE"),
    ]:
        for r in growth["rows"]:
            if r["condition"] == key:
                rows.append(
                    (
                        "Crecimiento denso",
                        "12.000 pasos",
                        label,
                        r["seed"],
                        100 * r["sealed_test_balanced_accuracy"],
                        None,
                    )
                )
    for label, key in [
        ("Densa compacta", "mlp_compacta"),
        ("Diccionario original", "historica"),
        ("CNN convencional", "cnn"),
    ]:
        for r in compact["arms"][key]:
            rows.append(("Modelos compactos", "18 épocas", label, r["seed"], r["accuracy"], None))
    for label, key in [
        ("Control lineal", "compartida_control"),
        ("Solo bloques", "compartida_principal"),
    ]:
        for r in pure["resultados"][key]:
            rows.append(
                ("Bloques compartidos", "100 épocas", label, r["seed"], r["una_vista"], r["espejo"])
            )
    for label, key in [
        ("Parches + identidad", "alternative_identity"),
        ("Parches + bloques", "alternative"),
        ("CNN + identidad", "identity"),
        ("CNN + bloques", "winner"),
    ]:
        for r in hybrid["results"][key]:
            rows.append(
                (
                    "Parches y CNN residual",
                    "100 épocas",
                    label,
                    r["seed"],
                    r["percentage"]["simple"],
                    r["percentage"]["espejo"],
                )
            )
    escribir_csv(
        salida / "cifar100_por_semilla.csv",
        ("estudio", "presupuesto", "modelo", "semilla", "una_vista_pct", "con_espejo_pct"),
        [
            (group, budget, label, seed, f"{one:.4f}", "" if two is None else f"{two:.4f}")
            for group, budget, label, seed, one, two in rows
        ],
    )

    fig = figura(
        "CIFAR-100 con cuatro protocolos de entrenamiento",
        "Acierto en el examen oficial, una sola vista. Cada punto pequeño representa una semilla y el rombo indica la media.",
        "10.000 imágenes · 100 por clase · azar uniforme 1 %. Los paneles tienen arquitecturas y presupuestos distintos.\n"
        "Todas las medias reúnen cinco semillas, salvo el control lineal y las dos variantes de parches de 100 épocas, con tres.",
    )
    panels = list(dict.fromkeys((g, b) for g, b, *_ in rows))
    for idx, (group, budget) in enumerate(panels):
        col, row_idx = idx % 2, idx // 2
        left = 0.202 + col * 0.500
        bottom = 0.571 - 0.333 * row_idx
        ax = eje(fig, (left, bottom, 0.253, 0.190 + 0.017 * row_idx), "x")
        selection = defaultdict(list)
        for g, _, label, _, one, _ in rows:
            if g == group:
                selection[label].append(one)
        for y, (label, vals) in enumerate(selection.items()):
            offsets = np.linspace(-0.22, 0.22, len(vals))
            ax.scatter(vals, y + offsets, s=16, color=GRIS, zorder=3)
            avg = mean(vals)
            ax.scatter(avg, y, s=53, marker="D", facecolor=VERDE, edgecolor="white", lw=0.55, zorder=4)
            ax.text(
                max(vals) + 2.7, y, numero(avg), va="center", fontsize=10, weight="bold", color=TINTA
            )
        ax.set(
            yticks=range(len(selection)),
            yticklabels=list(selection),
            xlim=(0, 100),
            ylim=(len(selection) - 0.50, -0.50),
            xticks=[0, 25, 50, 75, 100],
        )
        escala_porcentual(ax, horizontal=True)
        fig.text(
            0.055 + col * 0.50,
            bottom + 0.190 + 0.017 * row_idx + 0.039,
            f"{group} · {budget}",
            fontsize=13,
            weight="bold",
            color=TINTA,
        )
    return fig


def curvas():
    rows = leer_csv(CRECER / "validacion_por_paso.csv")
    groups = defaultdict(dict)
    for r in rows:
        key = int(r["semilla"]), r["condicion"]
        step = int(r["paso"])
        if step in groups[key]:
            raise ValueError(f"Paso duplicado en {key}")
        groups[key][step] = (float(r["acierto_balanceado_validacion_pct"]), int(r["mac_acumulados"]))
    trials = leer_json(ROOT / "resultados/crecimiento_cifar100/ejecucion.json")["entrenamientos"]
    steps = np.arange(0, 12001, 500)
    if len(groups) != 25 or {s for s, _ in groups} != SEMILLAS:
        raise ValueError("Se esperaban 25 trayectorias emparejadas.")
    for trial in trials:
        key = trial["seed"], trial["condition"]
        series = groups[key]
        if sorted(series) != steps.tolist() or series[12000][1] != trial["training_macs_total"]:
            raise ValueError(f"Trayectoria incompleta o cómputo distinto en {key}")
        auc = np.trapezoid([series[i][0] / 100 for i in steps], steps) / 12000
        if not np.isclose(auc, trial["validation_auc"], rtol=0, atol=1e-9):
            raise ValueError(f"Área de validación distinta en {key}")
    fig = figura(
        "¿Qué cambió al empezar con ocho neuronas?",
        "La red que crece y dos controles fijos, con los mismos 12.000 pasos por entrenamiento.",
        "Validación en 5.000 imágenes. Cada línea promedia las mismas cinco semillas. En el panel derecho cada punto pequeño es un entrenamiento.\n"
        "Un MAC es una multiplicación y acumulación. El coste teórico incluye el paso hacia delante y hacia atrás. El examen oficial se evaluó al terminar.",
    )
    left = eje(fig, (0.083, 0.246, 0.46, 0.488))
    right = eje(fig, (0.706, 0.246, 0.240, 0.488), "x")
    arms = [
        ("ADAPTIVE", "Red que crece", VERDE, "-"),
        ("STATIC_FINAL", "Fija de tamaño final", AZUL, "--"),
        ("STATIC_COMPUTE", "Fija de cómputo similar", NARANJA, ":"),
    ]
    for y, (key, label, color, style) in enumerate(arms):
        acc = [[groups[s, key][int(step)][0] for step in steps] for s in sorted(SEMILLAS)]
        left.plot(steps, np.mean(acc, axis=0), label=label, color=color, ls=style, lw=2.5)
        compute = [groups[s, key][12000][1] / 1e12 for s in sorted(SEMILLAS)]
        right.scatter(compute, y + np.linspace(-0.14, 0.14, 5), color=color, alpha=0.62, s=24, zorder=2)
        right.plot(np.mean(compute), y, marker="D", ms=9, color=color, markeredgecolor="white", zorder=4)
        right.text(
            np.mean(compute), y - 0.24, numero(mean(compute), 2), ha="center", color=TINTA, fontsize=10
        )
    left.set(
        xlim=(0, 12000),
        ylim=(0, 30),
        xticks=[0, 3000, 6000, 9000, 12000],
        xticklabels=["0", "3.000", "6.000", "9.000", "12.000"],
        xlabel="Pasos de entrenamiento",
    )
    escala_porcentual(left)
    left.legend(frameon=False, loc="lower right", fontsize=9.5)
    right.set(
        yticks=range(3),
        yticklabels=["Crece", "Fija final", "Fija de cómputo\nsimilar"],
        ylim=(2.6, -0.52),
        xlim=(0, 33),
        xlabel="Billones de MAC (10¹²)",
    )
    titulo_panel(left, "Acierto balanceado durante el aprendizaje")
    titulo_panel(right, "Cómputo acumulado")
    return fig


def aporte(salida):
    doc = leer_json(VISUAL / "examen_hibrido.json")
    fig = figura(
        "¿Cuánto aportó el programa de bloques?",
        "La comparación empareja cada red con una entrenada desde cero con el mismo cuerpo, presupuesto y una función identidad.",
        "Puntos porcentuales de acierto en CIFAR-100. Los círculos pequeños son las diferencias por semilla.\n"
        "La marca central y la barra muestran la media y el IC t descriptivo del 95 % sobre una única partición.",
    )
    out = []
    for index, (name, arm, control, color) in enumerate(
        (
            ("CNN residual", "winner", "identity", VERDE),
            ("Parches jerárquicos", "alternative", "alternative_identity", AZUL),
        )
    ):
        ax = eje(fig, (0.148 + 0.488 * index, 0.285, 0.308, 0.41), "x")
        scores = {r["seed"]: r["percentage"] for r in doc["results"][arm]}
        bases = {r["seed"]: r["percentage"] for r in doc["results"][control]}
        if scores.keys() != bases.keys():
            raise ValueError(f"Semillas sin pareja en {name}")
        for y, mode in enumerate(("simple", "espejo")):
            diff = [scores[s][mode] - bases[s][mode] for s in sorted(scores)]
            n = len(diff)
            avg = mean(diff)
            half = T95[n] * stdev(diff) / sqrt(n)
            refkey = f"{arm}_minus_identity_{mode}"
            if refkey in doc["differences"]:
                ref = doc["differences"][refkey]
                np.testing.assert_allclose(
                    (avg, avg - half, avg + half), (ref["mean"], ref["lo"], ref["hi"]), atol=1e-8, rtol=0
                )
            out.append((name, mode, n, round(avg, 5), round(avg - half, 5), round(avg + half, 5)))
            ax.scatter(diff, y + np.linspace(0.12, 0.26, n), s=27, color=color, alpha=0.55)
            intervalo(ax, avg, avg - half, avg + half, y, color, marca="D")
            ax.text(
                avg,
                y - 0.20,
                ("+" if avg >= 0 else "") + numero(avg) + " pp",
                ha="center",
                fontsize=11,
                weight="bold",
                color=TINTA,
            )
        titulo_panel(ax, f"{name} · {len(scores)} semillas")
        ax.set(
            yticks=[0, 1],
            yticklabels=["Una vista", "Con espejo"],
            xlim=(-2, 5.25),
            ylim=(1.55, -0.48),
            xticks=[-2, -1, 0, 1, 2, 3, 4, 5],
            xlabel="Diferencia frente a identidad (pp)",
        )
        ax.axvline(0, color=GRIS, lw=1.1, ls="--")
    escribir_csv(
        salida / "cifar100_aporte.csv",
        ("arquitectura", "vista", "n_semillas", "diferencia_pp", "ic95_inf", "ic95_sup"),
        out,
    )
    return fig


def clases(salida):
    metadata = leer_csv(VISUAL / "clases_cifar100.csv")
    if [int(r["id_clase"]) for r in metadata] != list(range(100)):
        raise ValueError("Se requieren los 100 identificadores oficiales de clase en orden.")
    counts, true_labels, recalls = None, None, {}
    for label, archive, source, hash_key, arm, one in (
        (
            "bloques",
            "predicciones_bloques.npz",
            "examen.json",
            "predicciones_sha256",
            "compartida_principal",
            "una_vista",
        ),
        (
            "hibrido",
            "predicciones_hibrido.npz",
            "examen_hibrido.json",
            "predictions_sha256",
            "winner",
            "simple",
        ),
    ):
        record = leer_json(VISUAL / source)
        with (VISUAL / archive).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != record[hash_key]:
                raise ValueError(f"El archivo de predicciones difiere del examen de {label}.")
        rows = record["resultados"][arm] if label == "bloques" else record["results"][arm]
        with np.load(VISUAL / archive, allow_pickle=False) as raw:
            labels = raw["labels"]
            counts = np.bincount(labels, minlength=100)
            if len(rows) != 5 or labels.shape != (10000,) or np.any(counts != 100):
                raise ValueError("El examen requiere 100 imágenes por clase y cinco semillas.")
            if true_labels is not None:
                np.testing.assert_array_equal(labels, true_labels)
            true_labels = labels
            for mode in (one, "espejo"):
                hits = []
                for r in rows:
                    pred = raw[f"{arm}_{r['seed']}_{mode}"]
                    if pred.shape != labels.shape or np.any(pred >= 100):
                        raise ValueError("Vector de predicciones incorrecto.")
                    correct = pred == labels
                    expected = (r if label == "bloques" else r["percentage"])[mode]
                    np.testing.assert_allclose(100 * correct.mean(), expected, atol=1e-9, rtol=0)
                    hits.append(np.bincount(labels[correct], minlength=100) * 100 / counts)
                recalls[label, "simple" if mode == one else mode] = np.mean(hits, axis=0)
    keys = [("bloques", "simple"), ("hibrido", "simple"), ("bloques", "espejo"), ("hibrido", "espejo")]
    escribir_csv(
        salida / "cifar100_por_clase.csv",
        (
            "id",
            "clase",
            "familia",
            "n_imagenes",
            "bloques_una_vista_pct",
            "hibrido_una_vista_pct",
            "bloques_con_espejo_pct",
            "hibrido_con_espejo_pct",
        ),
        [
            (i, r["clase"], r["familia_es"], int(counts[i]), *(round(recalls[k][i], 3) for k in keys))
            for i, r in enumerate(metadata)
        ],
    )
    groups = defaultdict(list)
    for i, r in enumerate(metadata):
        groups[r["familia_es"]].append(i)
    if len(groups) != 20 or any(len(indices) != 5 for indices in groups.values()):
        raise ValueError("Se esperaban 20 familias de cinco clases.")
    fig = figura(
        "En qué familias de imágenes acierta cada modelo",
        "Acierto en la clase exacta, a una vista. Las 20 familias se ordenan por el acierto del modelo de solo bloques.",
        "Cada familia reúne 500 imágenes de cinco clases. Se promedian cinco entrenamientos por modelo sobre las mismas imágenes.\n"
        "Ambos modelos tienen 600.000 parámetros. El híbrido añade un extractor convolucional y difiere en su arquitectura y receta.",
    )
    groups = sorted(
        groups.items(), key=lambda pair: (np.mean(recalls["bloques", "simple"][pair[1]]), pair[0])
    )
    for col in range(2):
        ax = eje(fig, (0.214 + 0.483 * col, 0.190, 0.245, 0.55), "x")
        names = []
        for y, (group, ids) in enumerate(groups[10 * col : 10 * col + 10]):
            a, b = (np.mean(recalls[k][ids]) for k in keys[:2])
            ax.plot([a, b], [y, y], color=CLARO, lw=2.4)
            ax.scatter(a, y, marker="o", s=40, color=VERDE, zorder=3)
            ax.scatter(b, y, marker="D", s=40, color=AZUL, zorder=3)
            names.append(
                group.replace("Grandes omnívoros y herbívoros", "Omnívoros y herbívoros grandes")
            )
        ax.set(
            yticks=range(10),
            yticklabels=names,
            ylim=(9.7, -0.7),
            xlim=(0, 100),
            xticks=[0, 25, 50, 75, 100],
        )
        escala_porcentual(ax, horizontal=True)
        ax.tick_params(axis="y", labelsize=9.5)
    fig.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color=VERDE, label="Solo bloques"),
            Line2D([], [], marker="D", ls="", color=AZUL, label="CNN residual + bloques"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.831),
        ncols=2,
        frameon=False,
        fontsize=11,
    )
    return fig
