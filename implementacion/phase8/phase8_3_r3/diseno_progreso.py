"""Mundos públicos, regla de observación y contrato registrado para 8.3-R3."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np
from base72 import sha, load_json
from canales83 import ArrowWorld
from cues_r3 import context
from design_r3 import case, seed
from design_short import METHODS, N, inherit, express
from diseno81 import commit
from juegos import choose

HERE = Path(__file__).resolve().parent
OUT = HERE/"artifacts"
PREV = HERE.parent/"phase8_3_r2"
VERSION = "tt1/8.3-R3/sondeo-pareado-v1"
TASKS = ("arena", "rotadas", "una", "dos", "directas", "alternante", "convergentes", "tres")
CUTS = (0, 4, 8, 12, 16, 24, 40, 64, 96)
ARMS = ("adaptativa", "r2", "apagada", "encendida", "rapida_binaria", "misma_inicial",
        "misma_posterior", "siempre_progreso", "siempre_inicial", "forzar_0", "forzar_1")
METRICS = ("area", "final", "area16")
FILES = ("PROTOCOLO.md", "diseno_progreso.py", "vidas_progreso.py", "analisis_progreso.py",
         "campana_r3.py", "run.sh")


@dataclass(frozen=True)
class World:
    pod: int
    side: int
    rep: int
    scenario: str

    @property
    def task(self):
        # Las dos reglas nuevas reutilizan el árbitro parametrizado de R2.
        return "dos" if self.scenario in ("convergentes", "tres") else self.scenario

    @property
    def arrow(self):
        return self.task not in ("arena", "alternante")

    @property
    def rule(self):
        return 0 if self.task == "directas" else 2

    @property
    def rival(self):
        return "recolector" if self.task == "arena" else "alternante"

    def birth(self):
        return seed(VERSION, "natal", self.pod, self.side, self.rep)

    @lru_cache(maxsize=8192)
    def address(self):
        name = f"{VERSION}/{self.pod}/{self.side}/{self.rep}/{self.scenario}"
        if self.scenario == "rotadas":
            for trial in range(1024):
                addr = f"{name}/{trial}"
                if case(addr, self.pod)["turn"] == (1 if self.rep%2 == 0 else 3):
                    return addr
            raise ValueError("faltó el sentido de giro solicitado")
        return name

    def glyph(self):
        return ArrowWorld(self.address(), self.pod, "flechas", (self.rule,), self.birth())

    @lru_cache(maxsize=8192)
    def labels(self):
        if self.scenario in ("directas", "rotadas"):
            return tuple(map(int, context(self.address(), self.pod)[2][self.rule]))
        if self.scenario not in ("una", "dos", "tres", "convergentes"):
            raise ValueError("escenario sin regla de flechas")
        rng = np.random.default_rng(seed(VERSION, "etiquetas", self.pod, self.side, self.scenario))
        a, b, c, d = np.roll(rng.permutation(4), -self.rep)
        target = np.arange(4)
        if self.scenario == "convergentes":
            target[[c,d]] = [a,b]
        elif self.scenario == "tres":
            target[d] = a
        elif self.scenario == "dos":
            target[[c,d]] = [d,c]
        else:
            target[[b,c,d]] = np.roll([b,c,d], 1 if self.rep%2 == 0 else -1)
        return tuple(map(int, target))


def advantage(scores):
    y = np.asarray(scores, dtype=float)
    if y.shape != (2,2) or not np.isfinite(y).all():
        raise ValueError("se requieren dos copias y dos asientos")
    return float((y[1]-y[0]).mean())


def early(before):
    d = advantage(before)
    if d <= 0:
        return 0
    if d >= 14:
        return 1
    return None


def policies(before, after):
    d0, d4 = advantage(before), advantage(after)
    short = early(before)
    initial, post = int(d0>0), int(d4>0)
    progress = int(d0+4*(d4-d0)>0)
    def adapt(choice):
        return (16, choice) if short is None else (4, short)
    return dict(zip(ARMS, (adapt(progress), (4, choose(before)), (0,0), (0,1), (4,initial),
                           adapt(initial), adapt(post), (16,progress), (16,initial), (16,0), (16,1)), strict=True))


def register():
    return commit(OUT/"registro.json", dict(previous=sha(PREV/"artifacts/cierre.json"), version=VERSION,
                  tasks=TASKS, arms=ARMS, sources={f:sha(HERE/f) for f in FILES}))


def registry():
    r = load_json(OUT/"registro.json")
    if r["sources"] != {f:sha(HERE/f) for f in FILES} or r["previous"] != sha(PREV/"artifacts/cierre.json"):
        raise ValueError("fuentes incompatibles con el registro R3")
    return sha(OUT/"registro.json")
