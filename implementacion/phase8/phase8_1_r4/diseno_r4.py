"""Poblaciones, parentesco, direcciones públicas y decisiones de selección en R4."""
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path

import numpy as np
from base72 import digest, load_json, sha
from birth80 import Child, MARGIN, RATE, decode, descendiente, genome_for, nacer
from design_r3 import seed
from diseno81 import alleles, commit
from diseno_arena import Cell
from evolucion81 import reflect
from neurodev_phase4.genome.representation import TypedGenome

HERE = Path(__file__).resolve().parent
OUT = HERE / "artifacts"
PREV = HERE.parent / "phase8_1_r3"
VERSION = "TT1/8.1-R4/descendencia-v1"
LINES = 20
SIZE = 8
METHODS = ("curva", "terminal", "por_tasa", "deriva", "solo_tasa")
PANELS = ("exterior_a", "exterior_b")
ARCH = ("archivo_a", "archivo_b")
SCREEN = 256
SELECT_REPS, OUTER_REPS = 6, 2
ANCHORS = ("lenta", "fundador", "rapida", "congelado", "copia")
FIELDS = ("area", "terminal", "retencion", "temprana", "tiempo", "alcanza", "retornos", "llegada")


def key(*parts):
    return seed(VERSION, *parts)


def rng(*parts):
    return np.random.default_rng(key(*parts))


@dataclass(frozen=True)
class Arena(Cell):
    def space(self, role, level):
        return f"{VERSION}/{self.panel}/{self.run}/{self.rep}/{role}/{level}"

    def birth(self):
        return key(self.space("natal", 0))

    def home(self):
        return OUT / self.panel / f"l{self.run:03d}" / f"w{self.rep}o{self.order}"


def worlds(stage, run):
    reps = SELECT_REPS if stage.startswith("seleccion_") else OUTER_REPS
    return [Arena(stage, run, rep, 0, 0, order) for rep in range(reps) for order in (0, 1)]


def screen_world(panel, index):
    # Las cuatro combinaciones de primera patrulla y primer retorno aparecen por igual.
    return Arena(panel, index, 0, 0, 0, (index // 2) % 2)


def base(run):
    return replace(genome_for("fundador"), genome_id=f"r4/l{run}/origen", lineage_id=f"r4/l{run}")


def initial(run, method):
    noise = rng("inicial", run)
    rate = np.array([-1., -.80, -.55, -.25, 0., .25, .65, 1.])
    free = [1, 2, 3, 5, 6]
    rate[free] += noise.uniform(-.08, .08, len(free))
    margin = np.zeros(SIZE)
    margin[[0, 1, 2, 3, 5, 6, 7]] = noise.permutation([-1., -.65, -.33, 0., .33, .65, 1.])
    order = noise.permutation(SIZE)
    return [alleles(base(run), rate[j], 0. if method == "solo_tasa" else margin[j],
                    f"r4/l{run}/{method}/g0/{slot}", 1, "POBLACION_INICIAL")
            for slot, j in enumerate(order)]


def select(method, scores, genomes, line, generation):
    tie = rng("desempate", line, generation).permutation(SIZE)
    if method == "deriva":
        ranking = list(np.argsort(tie))
    elif method == "por_tasa":
        ranking = sorted(range(SIZE), key=lambda j: (genomes[j].values[RATE], tie[j]))
    elif method in ("curva", "terminal", "solo_tasa"):
        col = FIELDS.index("terminal" if method == "terminal" else "area")
        ranking = sorted(range(SIZE), key=lambda j: (max(0., 40.-scores[j, 2]), -scores[j, col], tie[j]))
    else:
        raise ValueError(method)
    return list(map(int, ranking)), sorted(map(int, ranking[:2]), key=lambda j: tie[j])


def matched_pair(scores, run):
    tie = rng("parejas", run).permutation(28)
    choices = []
    for pos, (a, b) in enumerate(combinations(range(SIZE), 2)):
        da, dt = scores[a, 0] - scores[b, 0], scores[a, 1] - scores[b, 1]
        if min(scores[a, 2], scores[b, 2]) >= 40 and abs(da) >= 1 and 0 < abs(dt) <= 2 and da * dt < 0:
            pair = [a, b] if da > 0 else [b, a]
            choices.append((-abs(da), tie[pos], pair))
    return min(choices)[2] if choices else None


def mature_as(checkpoint, genome):
    """Materializa la identidad parental de una trayectoria compartida por genomas numéricos idénticos."""
    representative = TypedGenome.from_dict(checkpoint["genome"])
    if representative.genome_hash != genome.genome_hash:
        raise ValueError("el soma no corresponde al vector parental")
    return Child.rehydrate(dict(checkpoint, genome=genome.to_dict()))


def offspring(parents, run, method, generation):
    children, pedigree = [], []
    assignment = rng("plazas", run, generation).permutation(SIZE)
    for slot, draw in enumerate(assignment):
        row = int(draw % 2)
        parent = parents[row]
        if parent.member.age != 480:
            raise ValueError("el progenitor debe haber completado la vida")
        clean = descendiente(parent, key("germen", run, generation, slot))
        pr, pm = (clean.genome.values[i] for i in (RATE, MARGIN))
        dr, dm = rng("innovacion", run, generation, int(draw)).normal(0, [.30, .45]) if draw >= 2 else (0., 0.)
        new_r = reflect(pr + dr) if draw >= 2 else pr
        new_m = float(reflect(pm + dm) if draw >= 2 else pm) if method != "solo_tasa" else 0.
        ident = f"r4/l{run}/{method}/g{generation}/{slot}"
        gene = alleles(parent.genome, new_r, new_m, ident, clean.genome.generation,
                       "MUTACION" if draw >= 2 else "TRANSMISION")
        original = nacer(gene, clean.birth_seed)
        if clean.member.age or clean.member.memory or clean.cards.rows or clean.member.body.heads[0].cold:
            raise ValueError("fuga somática en el nacimiento")
        if not all(not h.common.any() and not h.live[0].any() for h in original.member.body.heads):
            raise ValueError("pesos natales distintos de cero")
        children.append(gene)
        pedigree.append(dict(parent=parent.genome.genome_id, state=digest(parent.sealed()), draw=int(draw),
                             transmission=clean.genome.genome_hash, new=gene.genome_hash,
                             noise=[float(dr), float(dm) if method != "solo_tasa" else 0.]))
    return children, pedigree


def register():
    from informe_r3 import verify
    verify()
    names = ("PROTOCOLO.md", "run.sh", "diseno_r4.py", "vidas_r4.py", "seleccion_r4.py",
             "retorno_r4.py", "estadistica_r4.py", "campana_r4.py")
    return commit(OUT/"registro.json", dict(version=VERSION, previous=sha(PREV/"artifacts/cierre.json"),
                  code={n: sha(HERE/n) for n in names}, lines=LINES, screen=SCREEN, methods=METHODS,
                  fields=FIELDS, selection_worlds=SELECT_REPS, outer_worlds=OUTER_REPS,
                  labels=PANELS, archive=ARCH))


def registry():
    path = OUT/"registro.json"
    record = load_json(path)
    if any(sha(HERE/n) != h for n, h in record["code"].items()) or sha(PREV/"artifacts/cierre.json") != record["previous"]:
        raise ValueError("cambió el protocolo registrado")
    return sha(path)
