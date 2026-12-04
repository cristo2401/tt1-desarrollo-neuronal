"""Nacimiento, acceso físico y restauración del aprendiz de arena."""
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from access_r4 import Cards, apply, features, options, serving, visible_cue
from base72 import digest, load_json, sha
from controller_r4 import AccessController
from design_r4 import CONFIGS, HORIZON, OUT as R4
from development_r1 import proposal
from integration_r2 import IntegratedController
from league_r3 import educate
from neurodev_phase4.genome.representation import TypedGenome, zero_founder
from neurodev_phase4.genome.schema import frozen_schema_v1
from player_r2 import Member, observe
from policy_r4 import forest

HERE = Path(__file__).resolve().parent
OUT = HERE / "artifacts"
VERSION = "arena-8.0-v1"
SCHEMA = frozen_schema_v1()
RATE = SCHEMA.gene("lr_plateau_response").raw_index
MARGIN = SCHEMA.gene("reactivation_importance").raw_index
ARMS = ("fundador", "tasa", "margen", "congelado")


@dataclass(frozen=True)
class Rules:
    rate: float
    margin: float


def decode(genome):
    SCHEMA.validate_version(genome.schema_version)
    for i, x in enumerate(genome.values):
        if (i in (RATE, MARGIN) and abs(x) > 1) or (i not in (RATE, MARGIN) and x != 0):
            raise ValueError("alelo fuera del contrato arena-8.0-v1")
    return Rules(.90 * 2. ** genome.values[RATE], 20. ** genome.values[MARGIN])


def genome_for(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    parent = zero_founder("R4", "R4-acceso-responde")
    if arm in ("fundador", "congelado"):
        return parent
    alleles = list(parent.values)
    index, value = (RATE, -1.) if arm == "tasa" else (MARGIN, 1.)
    alleles[index] = value
    return replace(parent, genome_id="R4-" + arm, values=tuple(alleles), generation=1,
                   parent_ids=(parent.genome_id,), birth_operation="CAMBIO_UN_LOCUS")


@lru_cache(maxsize=1)
def policy_id():
    from integration_r2 import OUT as r2
    stamp = load_json(R4 / "politica_congelada.json")
    if stamp["config"] != "acceso" or CONFIGS["acceso"] != (.50, 1.):
        raise ValueError("incompatibilidad con el fundador registrado")
    return digest([VERSION, sha(R4 / "selector.json.gz"), sha(R4 / "politica_congelada.json"),
                   sha(r2 / "integrado.json"), "responde", 2, 1, "brujula"])


class PublicCards(Cards):
    def learn_cue(self, member, trace, cue):
        """Una ruta por partida. La firma del contexto viaja separada del vector de control."""
        tags = trace["tag"]
        if not np.all(tags == tags[0]):
            raise ValueError("una ficha debe corresponder a una sola rama física")
        source = member.body.heads[0].routes[int(tags[0])]
        rows = self.rows.setdefault(source, [])
        row = next((r for r in rows if tuple(r["cue"]) == cue), None)
        if row is None:
            if len(rows) == 2:
                rows.remove(min(rows, key=lambda r: (r["n"], r["last"])))
            row = dict(cue=list(cue), n=0, last=0, confidence=0., positive=0., negative=0.)
            rows.append(row)
        decay = .20 if row["n"] else 1.
        row["n"] += 1
        row["last"] = member.age + 1
        reward = trace["reward"]
        for key, value in (("confidence", trace["p"].max(1).mean()),
                           ("positive", (reward > 0).mean()), ("negative", (reward < 0).mean())):
            row[key] += (float(value) - row[key]) * decay
        self.last = cue


class Child(AccessController):
    def __init__(self, genome, birth_seed, member=None, cards=None):
        self.genome = genome
        self.birth_seed = int(birth_seed)
        self.rules = decode(genome)
        super().__init__(member if member is not None else Member(2, self.birth_seed),
                         cards if cards is not None else PublicCards(), "responde")
        self.member.rate = self.rules.rate
        self.contract = policy_id()
        if self.member.identity != str(self.birth_seed):
            raise ValueError("semilla del cuerpo incompatible")

    def decision(self, cue, trace=None, review=None):
        member = self.member
        entry = trace is None
        legacy = "reusar" if entry else IntegratedController.load().choose(observe(member, trace, review)[0])
        menu = options(member, cue, legacy, review)
        wakes = [i for i, op in enumerate(menu) if op.kind == "reactivar"]
        advantage = None
        if not wakes:
            index = next(i for i, op in enumerate(menu) if op.kind == legacy)
        else:
            sensors = [features(member, self.cards, cue, op, entry) for op in menu]
            values = forest().predict(sensors)
            values[0] = 0.
            merit = ((values[:, 0] + values[:, 1]) / 2 + .50 * (values[:, 2] + values[:, 3]) / 2
                     - .12 * np.maximum(values[:, 4] - 3., 0.))
            best = max((i for i, op in enumerate(menu) if op.kind != "reactivar"), key=merit.__getitem__)
            wake = max(wakes, key=merit.__getitem__)
            advantage = float(merit[wake] - merit[best])
            index = best
            if merit[wake] > merit[best] + self.rules.margin:
                src = serving(member, cue)[1]
                index = next(i for i in wakes if menu[i].victim == src)
        return menu[index], advantage

    def _select(self, cue, trace=None, review=None):
        op, advantage = self.decision(cue, trace, review)
        apply(self.member, cue, op, trace, review)
        self.cards.clean(self.member)
        return dict(age=self.member.age, entry=trace is None, action=op.record(),
                    cue=list(cue), wake_advantage=advantage)

    def begin_cue(self, cue):
        cue = tuple(map(float, cue))
        if len(cue) != 4 or not np.isfinite(cue).all() or min(cue) < 0 or abs(sum(cue) - 1) > 1e-10:
            raise ValueError("firma sensorial inválida")
        if self.pending is not None:
            if self.pending != cue:
                raise ValueError("partida abierta con otra señal")
            return None
        event = self._select(cue) if self.cards.last != cue else None
        self.pending = cue
        return event

    def begin(self, observation):
        return self.begin_cue(visible_cue(observation))

    def finish(self, trace):
        cue = tuple(map(float, trace["signature"]))
        if self.pending != cue:
            raise ValueError("señal distinta de la registrada al abrir la partida")
        self.cards.learn_cue(self.member, trace, cue)
        m = self.member
        episode = m.age + 1
        event = None
        if episode <= HORIZON:
            educate(m, trace, episode)
            if episode == HORIZON:
                m.fix_reference()
        elif (episode - 4) % 16 == 0:
            event = self._select(cue, trace, proposal(m, trace))
        else:
            m.practice(trace)
        self.pending = None
        return event

    def sealed(self):
        return dict(version=VERSION, contract=self.contract, genome=self.genome.to_dict(),
                    birth_seed=self.birth_seed, expressed=dict(rate=self.rules.rate, margin=self.rules.margin),
                    phenotype=super().snapshot())

    @classmethod
    def rehydrate(cls, record):
        if record["version"] != VERSION or record["contract"] != policy_id():
            raise ValueError("el decodificador o controlador del checkpoint cambió")
        genome = TypedGenome.from_dict(record["genome"])
        state = record["phenotype"]
        if state["victim"] != "responde":
            raise ValueError("política de víctima incompatible")
        child = cls(genome, record["birth_seed"], Member.restore(state["member"]), PublicCards(state["cards"]))
        if record["expressed"] != dict(rate=child.rules.rate, margin=child.rules.margin):
            raise ValueError("los alelos no reproducen la expresión registrada")
        child.pending = tuple(state["pending"]) if state["pending"] is not None else None
        return child


def nacer(genome, seed):
    return Child(genome, seed)


def descendiente(parent, seed):
    germ = parent.genome
    inherited = replace(germ, genome_id=f"{germ.genome_id}/{seed}", parent_ids=(germ.genome_id,),
                        generation=germ.generation + 1, birth_operation="TRANSMISION")
    return nacer(inherited, seed)
