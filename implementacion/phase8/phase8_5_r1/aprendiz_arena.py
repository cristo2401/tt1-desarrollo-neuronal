"""Aprendiz de referencia para experimentos posteriores a 8.5-R1."""
from collections import Counter, defaultdict
from copy import deepcopy

from birth80 import Child
from design_r3 import seed
from neurodev_phase4.genome.representation import TypedGenome
from patrones import FEATURES, Patterns


class AprendizArena(Patterns):
    VERSION = "aprendiz-arena/atribucion/1"

    def __init__(self, genoma, semilla_natal, semilla_poda=None):
        if semilla_poda is None:
            semilla_poda = seed("poda-por-dano", int(semilla_natal))
        super().__init__(genoma, semilla_natal, "atribucion", semilla_poda)
        self._crecimiento = []
        self._poda = None

    def update(self, trace):
        """Completa una partida, incluidas las intervenciones que correspondan."""
        fuente = self.m.body.heads[0].routes[int(trace["tag"][0])]
        self.observe_trace(trace)
        super().update(trace)
        self._crecimiento = []
        self._poda = None
        if self.m.age % 16 == 0:
            self._crecimiento = super().review(trace)
            self._poda = self.decide(fuente)
            self.intervene(self._poda)

    def review(self, trace):
        """Devuelve el crecimiento ya aplicado al cerrar la última partida."""
        return self._crecimiento.copy()

    @property
    def ultima_poda(self):
        return deepcopy(self._poda)

    def practicar(self, traza):
        """Aprende de una partida y devuelve crecimiento y decisión de poda."""
        self.update(traza)
        return self.review(traza), self.ultima_poda

    def state(self):
        """Instantánea independiente al cierre de una partida, serializable en JSON."""
        estado = super().state()
        estado["last_use"] = {str(s): age for s, age in self.last_use.items()}
        estado["poda"] = {
            "version": self.VERSION,
            "pendientes": {str(s): i for s, i in self.pending.items()},
            "borrados": {str(s): sorted(indices) for s, indices in self.erased.items()},
            "vetos": dict(self.veto),
            "recuerdos": {str(s): rows for s, rows in self.memory.rows.items()},
            "observaciones": {str(s): n for s, n in self.memory.n.items()},
            "azar_memoria": self.memory.rng.bit_generator.state,
            "azar_selector": self.rng.bit_generator.state,
            "ultimo_crecimiento": self._crecimiento,
            "ultima_poda": self._poda,
        }
        return deepcopy(estado)

    @classmethod
    def restore(cls, estado):
        """Reconstruye una vida independiente, incluso con una atenuación pendiente."""
        poda = estado.get("poda", {})
        if poda.get("version") != cls.VERSION:
            raise ValueError("La reanudación exacta requiere un checkpoint con el estado de poda de AprendizArena.")
        genoma = TypedGenome.from_dict(estado["germ"])
        aprendiz = cls(genoma, estado["child"]["birth_seed"])
        hijo = Child.rehydrate(deepcopy(estado["child"]))
        if (aprendiz.child.genome != hijo.genome or estado["arm"] != aprendiz.arm
                or estado["expression"] != [aprendiz.threshold, aprendiz.expiry, aprendiz.fidelity]
                or any(h.capacity != aprendiz.capacity for h in hijo.member.body.heads)):
            raise ValueError("El cuerpo guardado es incompatible con el genoma o el régimen de crecimiento.")
        aprendiz.child, aprendiz.m = hijo, hijo.member
        aprendiz.last_use = {int(s): edad for s, edad in estado["last_use"].items()}
        firma = estado["last_cue"]
        aprendiz.last_cue = tuple(firma) if firma is not None else None
        aprendiz.pending = {int(s): i for s, i in poda["pendientes"].items()}
        aprendiz.erased = defaultdict(set, {int(s): set(ix) for s, ix in poda["borrados"].items()})
        aprendiz.veto = Counter(poda["vetos"])
        aprendiz.memory.n = Counter({int(s): n for s, n in poda["observaciones"].items()})
        for fuente, filas in poda["recuerdos"].items():
            # JSON convierte la firma en lista. El estimador agrupa por firma inmutable.
            aprendiz.memory.rows[int(fuente)] = [
                (list(x), accion, recompensa, tuple(firma)) for x, accion, recompensa, firma in filas
            ]
        aprendiz.memory.rng.bit_generator.state = poda["azar_memoria"]
        aprendiz.rng.bit_generator.state = poda["azar_selector"]
        aprendiz._crecimiento = [tuple(op) for op in poda["ultimo_crecimiento"]]
        ultima = poda["ultima_poda"]
        aprendiz._poda = tuple(deepcopy(ultima)) if ultima is not None else None
        aprendiz._verificar_poda()
        return aprendiz

    def _verificar_poda(self):
        ramas = set(self.geometry()["live"])
        if (set(self.last_use) != ramas or any(not 0 <= a <= self.m.age for a in self.last_use.values())
                or not self.pending.keys() <= ramas
                or not self.erased.keys() <= ramas or not self.memory.rows.keys() <= ramas
                or not self.memory.n.keys() <= ramas or sum(self.memory.n.values()) != 4 * self.m.age):
            raise ValueError("La memoria de poda es incompatible con la edad o las ramas del cuerpo.")
        for s in ramas:
            pendientes = self.pending.get(s)
            borrados = self.erased.get(s, set())
            if (not borrados.issubset(FEATURES) or len(borrados) > 3
                    or (pendientes is not None and (pendientes not in FEATURES or pendientes in borrados))
                    or any(h.live[s][i] != 0 for h in self.m.body.heads for i in borrados)
                    or len(self.memory.rows.get(s, ())) != min(128, self.memory.n[s])):
                raise ValueError(f"El estado de poda de la rama {s} es inconsistente.")
