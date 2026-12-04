"""Carga una vida de arena, mide sus tres reglas y permite continuar su práctica."""
import argparse
import gzip
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "implementacion"
WORLD_DIR = SOURCE / "phase8/phase8_5_r2/artifacts"


def compare_state(actual, expected, path="estado"):
    """Estructura y valores discretos exactos. Tolerancia absoluta sólo entre flotantes."""
    if isinstance(expected, dict) and isinstance(actual, dict) and actual.keys() == expected.keys():
        for key in expected:
            compare_state(actual[key], expected[key], f"{path}/{key}")
    elif isinstance(expected, list) and isinstance(actual, (list, tuple)) and len(actual) == len(expected):
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare_state(a, b, f"{path}/{i}")
    elif type(expected) is float and type(actual) is float and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-9):
        return
    elif type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"La reconstrucción discrepa en {path}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verificar-trayectoria", action="store_true",
                        help="Repite las decisiones y exámenes desde la partida 256.")
    parser.add_argument("--exacta", action="store_true", help="Exige además igualdad bit a bit al reconstruir.")
    parser.add_argument("--tarea", choices=("A", "B", "C"), default="A")
    parser.add_argument("--observacion", type=int, choices=range(16), default=0,
                        help="Índice de la combinación de baliza actual y anterior (0–15).")
    parser.add_argument("--practicar", type=int, metavar="PARTIDAS", default=0,
                        help="Continúa la vida en memoria con muestras nuevas de la tarea seleccionada.")
    parser.add_argument("--semilla", type=int, default=2026)
    args = parser.parse_args()
    if args.practicar < 0 or args.semilla < 0:
        parser.error("Las partidas y la semilla deben ser enteros no negativos.")
    if args.exacta:
        args.verificar_trayectoria = True
    if args.verificar_trayectoria and not __debug__:
        parser.error("La verificación de trayectoria requiere ejecutar Python sin -O.")
    sys.path[:0] = [str(SOURCE / path) for path in (HERE / "rutas_motor.txt").read_text().splitlines()]
    import numpy as np
    from banks80 import arrow_policy
    from vidas import AprendizArena, Relay, canonical_sha256, play, resume, world_id

    package = json.loads((HERE / "pesos_y_estado.json").read_text())
    world = package["mundo"]
    label = world_id(world)
    with gzip.open(WORLD_DIR / "mundos" / f"{label}.json.gz", "rt") as source:
        record = json.load(source)
    historical = record["lives"][-1]
    expected = historical["arms"]["atribucion"]
    life = AprendizArena.restore(package["estado"])
    actual_hash = canonical_sha256(life.state())
    if (package["formato"] != "tt1-arena-1" or life.m.age != package["edad"]
            or actual_hash != package["sha256_estado"] or actual_hash != expected["terminal"]
            or package["sha256_trayectoria"] != expected["tape"]):
        raise ValueError("El checkpoint no concuerda con el registro experimental.")
    arena = Relay(package["semilla_mundo"], world[2])
    scores = arena.scores(life)
    np.testing.assert_allclose(scores, expected["exams"][-1], rtol=0, atol=1e-9)
    np.testing.assert_allclose(scores, package["acierto_ABC"], rtol=0, atol=1e-9)
    print(f"Vida {label} · {life.m.age} partidas · ramas residentes {life.geometry()['live']}")
    print("Acierto esperado por regla: " + ", ".join(f"{t} {s:.2f} %" for t, s in zip("ABC", scores)))
    print(f"SHA-256 del estado restaurado: {actual_hash}")
    if args.verificar_trayectoria:
        def check_terminal(state, events, historical_events):
            compare_state(events, historical_events, "intervenciones")
            compare_state(json.loads(json.dumps(state)), package["estado"])
            print("Huella binaria final idéntica:", "sí" if canonical_sha256(state) == actual_hash else "no")

        proof = resume(world, WORLD_DIR / "testigos" / f"{label}.json", historical, record["stamp"],
                       verify_terminal=None if args.exacta else check_terminal)
        if args.exacta:
            print("Trayectoria y estado verificados bit a bit.")
        print(f"Reproducidas {proof['episodes']} partidas desde la {proof['age']}. "
              f"Coinciden {proof['exams']} exámenes, {proof['decisions']} intervenciones y las acciones de toda la trayectoria.")
    task = "ABC".index(args.tarea)
    if args.practicar:
        rng = np.random.default_rng(args.semilla)
        for _ in range(args.practicar):
            play(life, "atribucion", arena, task, arena.draw(rng, task))
        print(f"Tras {args.practicar} partidas nuevas en {args.tarea} (edad {life.m.age}): "
              + ", ".join(f"{t} {s:.2f} %" for t,s in zip("ABC", arena.scores(life))))
    cue = arena.cues[task][0]
    _, p = arrow_policy(life.model(cue), arena.x[args.observacion:args.observacion + 1])
    print(f"Regla {args.tarea}, observación {args.observacion}, probabilidades de las cuatro acciones: "
          + ", ".join(f"{v:.4f}" for v in p[0]))


if __name__ == "__main__":
    main()
