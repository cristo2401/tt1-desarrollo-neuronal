"""Dosis del mismo fundador y direcciones de azar de MorphoArena para 8.1-R3."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from pathlib import Path

from base72 import sha
from birth80 import MARGIN, RATE, decode, genome_for
from design_r3 import seed
from diseno81 import RUNS, alleles, commit
from diseno_arena import Cell

HERE = Path(__file__).resolve().parent
OUT = HERE / "artifacts"
PREV = HERE.parent / "phase8_1_r2"
VERSION = "TT1/8.1-R3/dosis-v1"
PANELS = {"desarrollo": 2, "confirmacion_a": 4, "confirmacion_b": 4}
CONFIRM = ("confirmacion_a","confirmacion_b")
LOCI = ("tasa","margen")
DOSES = (-1.,-.5,.5,1.)
LABEL = {-1.:"m100",-.5:"m050",.5:"p050",1.:"p100"}


@dataclass(frozen=True)
class Arm:
    name: str
    gene: str
    dose: float
    plastic: bool = True


ARMS = (Arm("fundador","referencia",0.),) + tuple(
    Arm(f"{g}_{LABEL[x]}",g,x) for g in LOCI for x in DOSES
) + (Arm("copia","referencia",0.),Arm("congelado","referencia",0.,False))
CANDIDATES = tuple(range(1+len(LOCI)*len(DOSES)))
SHAM, FROZEN = len(ARMS)-2, len(ARMS)-1


def key(*parts):
    return seed(VERSION,*parts)


@lru_cache(maxsize=1)
def genomes():
    founder=genome_for("fundador")
    population=[]
    for arm in ARMS:
        if arm.name in ("fundador","congelado"):
            population.append(founder)
            continue
        rate=arm.dose if arm.gene=="tasa" else 0.
        margin=arm.dose if arm.gene=="margen" else 0.
        child=alleles(founder,rate,margin,VERSION+"/"+arm.name,1,"COPIA" if arm.name=="copia" else "UN_LOCUS")
        changed=[j for j,(x,y) in enumerate(zip(founder.values,child.values,strict=True)) if x!=y]
        assert changed==({"tasa":[RATE],"margen":[MARGIN]}.get(arm.gene,[]))
        population.append(child)
    return tuple(population)


@dataclass(frozen=True)
class Trial(Cell):
    def space(self,role,level):
        return f"{VERSION}/{self.panel}/{self.run}/{self.rep}/{role}/{level}"

    def birth(self,level=0):
        return key(self.space("natal",level))

    def home(self):
        return OUT/self.panel/f"s{self.run}"/f"b{self.rep}"/f"m{self.layout}a{self.action}o{self.order}"


def trials(panel):
    return [Trial(panel,r,b,m,a,o) for r,b,m,a,o in
            product(RUNS,range(PANELS[panel]),range(2),range(3),range(2))]


def register():
    from informe_arena import verify
    verify()
    source=("PROTOCOLO.md","run.sh","diseno_r3.py","simulacion_r3.py","mecanismos_r3.py","analisis_r3.py","campana_r3.py")
    payload=dict(version=VERSION,previous=sha(PREV/"artifacts/cierre.json"),
                 code={p:sha(HERE/p) for p in source},panels=PANELS,
                 arms=[dict(**arm.__dict__,genome=g.to_dict(),expressed=decode(g).__dict__)
                       for arm,g in zip(ARMS,genomes(),strict=True)])
    return commit(OUT/"registro.json",payload)
