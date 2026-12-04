"""Recalcula o consulta las comparaciones complementarias con la biblioteca estándar."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def poda():
    fashion = load("poda_por_dano/examen_fashion.json")
    rows = fashion["rows"]
    original = [r for r in rows if r["dose"] == 0 and r["method"] == "daño"]
    assert len(original) == 3
    intact = mean(r["accuracy"] for r in original)
    print(f"Fashion-MNIST, examen de {fashion['n']:,} imágenes. Red completa: {intact:.2f} %.")
    for method in sorted({r["method"] for r in rows}):
        eligible = [r for r in rows if r["dose"] == fashion["selected"] and r["method"] == method]
        if len(eligible) != 3:
            raise ValueError("Se requieren los tres checkpoints en cada condición.")
        score = mean(r["accuracy"] for r in eligible)
        print(f"Poda al {100*fashion['selected']:.0f} % ({method}): {score:.2f} %, "
              f"{mean(r['params'] for r in eligible):,.0f} de {original[0]['params']:,} parámetros.")
    cnn = load("poda_por_dano/examen_cnn_cifar100.json")
    print("CIFAR-100, prueba interna de 5.000 imágenes. CNN con ramas congelada:")
    for r in cnn["original"]["summary"]:
        print(f"  Canales retirados {100*r['dose']:6.2f} % · daño {r['damage']:5.2f} % · azar {r['random']:5.2f} %")
    print(f"Dosis elegida por validación: {100*cnn['original']['selected']:.2f} %.")


def ramas():
    sealed = load("reutilizacion_de_ramas/paneles.json")
    groups = defaultdict(dict)
    with (HERE / "reutilizacion_de_ramas/retornos.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            key = tuple(r[name] for name in ("liga", "orden", "jugador", "bloque", "tarea"))
            group = groups[r["panel"], r["condicion"]]
            if key in group:
                raise ValueError("Retorno repetido.")
            group[key] = float(r["acierto_al_regresar_pct"])
    for panel in ("principal", "replica"):
        arms = sealed[panel]["arms"]
        yes = groups[panel, "selectivo"]
        no = groups[panel, "sin_reactivar"]
        if yes.keys() != no.keys() or len(yes) != 512:
            raise ValueError("El panel requiere 512 regresos emparejados.")
        for name, scores in (("selectivo", yes), ("sin_reactivar", no)):
            if not math.isclose(mean(scores.values()), arms[name]["metrics"]["arrival"][0], abs_tol=1e-9):
                raise ValueError("La media discrepa del registro sellado.")
        print(f"{panel.capitalize()}, {len(yes)} regresos, 128 ligas: con reactivación {mean(yes.values()):.2f} %, "
              f"sin reactivación {mean(no.values()):.2f} %, diferencia {mean(yes[k] - no[k] for k in yes):+.2f} pp.")


def diccionario():
    data = load("diccionario_visual/examen.json")
    print(f"CIFAR-100, {data['n']:,} imágenes de examen, 600.000 parámetros.")
    for arm, rows in data["resultados"].items():
        print(f"{arm}: {len(rows)} semillas, {mean(r['una_vista'] for r in rows):.2f} % a una vista, "
              f"{mean(r['espejo'] for r in rows):.2f} % con imagen y espejo.")
    one = next(r for r in data["resultados"][data["ganador"]] if r["seed"] == data["entregada"])
    print(f"Pesos distribuidos, semilla {one['seed']}: {one['una_vista']:.2f} % y {one['espejo']:.2f} %.")


def herencia():
    study = load("herencia_y_memoria/descendientes.json")
    print(f"Ascendencia G3, 64 descendientes por condición, {len(study['units'])} corridas independientes.")
    for arm in ("copia", "mutante"):
        changes = study["events"][f"3/{arm}"]
        scores = study["means"][1][study["arms"].index(arm)]
        print(f"{arm}: {changes['crece']} crecimientos, {changes['poda']} podas, "
              f"área de aprendizaje {scores[0]:.2f}/100, acierto final {scores[1]:.2f} %.")
    contrast = study["contrasts"]["copia"]
    print(f"Mutación menos copia, media de los {len(contrast['units'])} contrastes: {mean(contrast['units']):+.2f} puntos. "
          f"IC simultáneo publicado [{contrast['ci'][0]:+.2f}, {contrast['ci'][1]:+.2f}].")
    study = load("herencia_y_memoria/aprendizaje_continuo.json")
    for panel, stats in study["panels"].items():
        modes = stats["modes"]["inferred"]["table"]
        print(f"Aprendizaje continuo, contexto inferido, {panel}: retención congelada "
              f"{100*modes['paired']['retention']['mean']:.2f} % dinámica, "
              f"{100*modes['fixed']['retention']['mean']:.2f} % fija.")


STUDIES = {"poda": poda, "ramas": ramas, "diccionario": diccionario, "herencia": herencia}
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("estudio", nargs="?", default="todos", choices=("todos", *STUDIES))
    chosen = parser.parse_args().estudio
    for key, run in STUDIES.items():
        if chosen in (key, "todos"):
            print(f"\n{key.upper()}")
            run()
