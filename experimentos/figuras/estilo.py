"""Formato común para figuras independientes, en pantalla y en PDF."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experimentos"
TINTA = "#163445"
VERDE = "#007C73"
AZUL = "#365FA5"
NARANJA = "#AD5021"
GRIS = "#566675"
CLARO = "#DAE3E7"


def leer_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def leer_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def escribir_csv(path, columnas, filas):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columnas)
        writer.writerows(filas)


def numero(valor, decimales=2):
    return f"{valor:.{decimales}f}".replace(".", ",")


def figura(titulo, subtitulo, pie):
    fig = plt.figure(figsize=(12.5, 7.2), facecolor="white")
    fig.text(0.055, 0.942, titulo, va="top", fontsize=23, weight="bold", color=TINTA)
    fig.text(0.056, 0.878, subtitulo, va="top", fontsize=12, color=GRIS)
    fig.text(0.056, 0.055, pie, va="bottom", fontsize=9.6, color=GRIS, linespacing=1.45)
    return fig


def eje(fig, rect, rejilla="y"):
    ax = fig.add_axes(rect)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(CLARO)
    ax.tick_params(axis="both", colors=TINTA, length=3, labelsize=10)
    ax.grid(axis=rejilla, color=CLARO, lw=0.7)
    ax.set_axisbelow(True)
    return ax


def titulo_panel(ax, texto):
    ax.set_title(texto, loc="left", pad=11, fontsize=13, color=TINTA, weight="bold")


def escala_porcentual(ax, horizontal=False):
    regla = ax.xaxis if horizontal else ax.yaxis
    regla.set_major_formatter(FuncFormatter(lambda n, _: f"{n:g}".replace(".", ",") + " %"))


def intervalo(ax, media, bajo, alto, y, color, marca="o"):
    ax.errorbar(
        media,
        y,
        xerr=[[max(0, media - bajo)], [max(0, alto - media)]],
        fmt=marca,
        markersize=8,
        elinewidth=2.2,
        capsize=4,
        color=color,
        zorder=4,
    )
