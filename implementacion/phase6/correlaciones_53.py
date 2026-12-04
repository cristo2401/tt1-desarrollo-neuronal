"""Reanálisis descriptivo por vida de los productos sellados de GALAXY.5.3.

Desde TT1: mamba run -n ml-repro-pytorch python phase6/correlaciones_53.py
El JSON se escribe en la salida estándar.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import rankdata, spearmanr


ROOT = Path(__file__).resolve().parents[1] / "phase5_GALAXY/galaxy_5/galaxy_5_3"
SEED = 530600
BOOTSTRAPS = 10_000
PANELS = ("principal", "replica")


def sealed_input(relative, manifest):
    expected = [digest for name, digest in manifest.items() if name.endswith("/" + relative)]
    raw = (ROOT / relative).read_bytes()
    if expected != [hashlib.sha256(raw).hexdigest()]:
        raise ValueError(f"Archivo ausente del sello o SHA-256 distinto: {relative}")
    return json.loads(raw)


def recovery_cost(row):
    step = row["step"]
    if step not in (None, 0, 1, 2, 4, 8, 12):
        raise ValueError(f"Paso de recuperación inválido: {step}")
    expected = 192 if step is None else 16 * step
    if row["examples"] != expected or row["restored"] != (step is not None):
        raise ValueError("Ejemplos y censura incompatibles con el protocolo de 5.3")
    return expected


def summarize_life(panel, life, intervention, manifest):
    differences = []
    for capacity in (1, 2):
        filename = f"artifacts/scores/{panel}_{life:02}_{capacity}_inferred.json"
        record = sealed_input(filename, manifest)
        identity = tuple(record[key] for key in ("panel", "life", "capacity", "mode"))
        tasks = record["arms"]["paired"]["tasks"]
        if identity != (panel, life, capacity, "inferred") or sorted(t["task"] for t in tasks) != list(range(8)):
            raise ValueError(f"Identidad o cobertura inesperada: {filename}")
        for task in tasks:
            if task["anchor"]:
                recovery = task["recovery"]
                differences.append(recovery_cost(recovery["zeroed"]) - recovery_cost(recovery["continued"]))
    anchors = len(differences)
    total = intervention["tasks"]
    reads = intervention["read_archive"]
    if not (0 < anchors == intervention["anchors"] <= total == 16 and 0 <= reads <= total):
        raise ValueError(f"Conteo discordante en {panel}, vida {life}")
    return {
        "vida": life,
        "anclas": anchors,
        "lecturas_archivo": reads,
        "fraccion_lecturas": reads / total,
        "beneficio_archivo_pp": 100 * intervention["archive_gain"] / total,
        "ahorro_ejemplos": float(np.mean(differences)),
    }


def correlation(rows, first, second, draws):
    x = np.array([row[first] for row in rows])
    y = np.array([row[second] for row in rows])
    rank_x = rankdata(x[draws], method="average", axis=1)
    rank_y = rankdata(y[draws], method="average", axis=1)
    rank_x -= rank_x.mean(axis=1, keepdims=True)
    rank_y -= rank_y.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(rank_x, axis=1) * np.linalg.norm(rank_y, axis=1)
    valid = denominator > 0
    if not valid.any() or np.unique(x).size < 2 or np.unique(y).size < 2:
        raise ValueError(f"Correlación indefinida entre {first} y {second}")
    boot = (rank_x * rank_y).sum(axis=1)[valid] / denominator[valid]
    return {"rho": float(spearmanr(x, y).statistic), "IC95": np.quantile(boot, [0.025, 0.975]).tolist(),
            "remuestras_validas": int(valid.sum())}


def main():
    seal_path = ROOT / "analysis/mechanisms_seal.json"
    raw_seal = seal_path.read_bytes()
    seal = json.loads(raw_seal)["files"]
    manifest = sealed_input("artifacts/complete.json", seal)["files"]
    mechanisms = sealed_input("analysis/mechanisms.json", seal)["panels"]
    panels = {}
    for index, panel in enumerate(PANELS):
        lineages = mechanisms[panel]["inferred"]["lineages"]
        if len(lineages) != 24:
            raise ValueError(f"Se esperaban 24 vidas en {panel}")
        rows = [summarize_life(panel, i, lineage, manifest) for i, lineage in enumerate(lineages)]
        seed = SEED + index
        draws = np.random.Generator(np.random.PCG64(seed)).integers(0, len(rows), (BOOTSTRAPS, len(rows)))
        panels[panel] = {
            "semilla_bootstrap": seed, "vidas": len(rows), "encuentros_congelados": 16 * len(rows),
            "anclas": sum(r["anclas"] for r in rows), "lecturas_archivo": sum(r["lecturas_archivo"] for r in rows),
            "media_beneficio_archivo_pp": float(np.mean([r["beneficio_archivo_pp"] for r in rows])),
            "media_ahorro_ejemplos_por_vida": float(np.mean([r["ahorro_ejemplos"] for r in rows])),
            "fraccion_lecturas_vs_beneficio_archivo": correlation(rows, "fraccion_lecturas", "beneficio_archivo_pp", draws),
            "beneficio_archivo_vs_ahorro_ejemplos": correlation(rows, "beneficio_archivo_pp", "ahorro_ejemplos", draws),
            "observaciones": rows,
        }
    result = {
        "origen": "GALAXY.5.3 / inferred / paired",
        "sha256_sello_mecanismos": hashlib.sha256(raw_seal).hexdigest(),
        "unidad": "Vida. Dos capacidades y ocho tareas por vida. Paneles por separado.",
        "recuperacion": "Solo anclas. Coste restringido a 192 ejemplos de gradiente. Ahorro = zeroed menos continued.",
        "estimador": "Spearman; rangos medios para empates. IC95 percentil por pares de vidas con reposición, "
                     "rangos recalculados por remuestra. Cada vida pesa igual. Análisis exploratorio.",
        "bootstrap": {"repeticiones": BOOTSTRAPS, "generador": "PCG64", "semilla_base": SEED},
        "versiones": {"numpy": np.__version__, "scipy": scipy.__version__},
        "paneles": panels,
    }
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
