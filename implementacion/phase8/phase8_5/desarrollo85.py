"""Genomas tipados y vida somática de los gemelos de la arena."""
from dataclasses import replace

import numpy as np
from banks80 import preview, view
from birth80 import Child, MARGIN, RATE, SCHEMA
from development_r1 import physical
from evolucion81 import reflect
from neurodev_phase4.genome.representation import TypedGenome
from organism import Action

GROW, PRUNE, COPY = (SCHEMA.gene(name).raw_index for name in
                     ("growth_threshold", "prune_threshold", "learning_identity_pull"))
EXTRA = (GROW, PRUNE, COPY)
ARMS = ("mutante", "copia", "una_mut", "una_copia", "cuatro", "sin_poda", "neutro", "historico")


def offspring(parent, label, changes):
    values = list(parent.values)
    for index, delta in changes.items():
        values[index] = float(reflect(values[index] + delta))
    return replace(parent, genome_id=f"{parent.genome_id}/85-{label}", values=tuple(values),
                   parent_ids=(parent.genome_id,), generation=parent.generation + 1,
                   birth_operation="MUTACION" if changes else "COPIA")


def pedigree(record, rng):
    old = TypedGenome.from_dict(record)
    first = offspring(old, "f1", dict(zip(EXTRA, rng.uniform(-.8, .8, 3), strict=True)))
    changes = {int(rng.choice((GROW, PRUNE))): rng.normal(0, .45),
               int(rng.choice((RATE, COPY))): rng.normal(0, .4)}
    return first, offspring(first, "f2c", {}), offspring(first, "f2m", changes)


class Life:
    def __init__(self, germ, arm, seed):
        self.germ = germ
        self.arm = arm
        # El motor 8.0 acepta los dos genes históricos. Los otros se expresan aquí.
        historical = replace(germ, values=tuple(v if i in (RATE, MARGIN) else 0.
                                                for i, v in enumerate(germ.values)))
        self.child = Child(historical, seed)
        self.m = self.child.member
        self.capacity = 2 if arm == "historico" else (1 if arm.startswith("una_") else 4)
        for head in self.m.body.heads:
            head.capacity = self.capacity
            if arm == "cuatro":
                for i in range(1, self.capacity):
                    head.apply(Action("grow", i), i, 0)
                    del head.routes[i]
            head.check()
        genes = [0.] * 3 if arm == "neutro" else [germ.values[i] for i in EXTRA]
        self.threshold = .46 + .22 * genes[0]
        self.expiry = round(80 + 36 * genes[1])
        self.fidelity = .60 + .38 * genes[2]
        self.last_use = {0: 0}
        self.last_cue = None

    def state(self):
        return dict(germ=self.germ.to_dict(), arm=self.arm, child=self.child.sealed(),
                    last_use=self.last_use, last_cue=self.last_cue,
                    expression=[self.threshold, self.expiry, self.fidelity])

    def model(self, cue, training=False):
        if self.arm == "historico" and not training:
            return preview(self.child, cue)
        return view(self.child, cue)

    def begin(self, cue):
        if self.arm == "historico":
            return self.child.begin_cue(cue)
        if not self.m.router.prototypes:
            self.bind(0, cue)
        return None

    def bind(self, source, cue):
        self.m.router.prototypes[source] = np.array(cue)
        self.m.router.counts[source] = 1
        for head in self.m.body.heads:
            head.routes[source] = source

    def update(self, trace):
        if self.arm == "historico":
            return self.child.finish(trace)
        self.m.practice(trace)
        chosen = int(trace["tag"][0])
        self.last_use[chosen] = self.m.age
        self.last_cue = tuple(map(float, trace["signature"]))
        return None

    def review(self, trace):
        """Una decisión usa la rama que sirvió y el uso previo. El juez es externo."""
        if self.arm == "historico" or self.m.age % 16:
            return []
        m, age = self.m, self.m.age
        head = m.body.heads[0]
        source = int(trace["tag"][0])
        cue = trace["signature"]
        distance = .5 * np.abs(m.router.prototypes[source] - cue).sum()
        events = []
        if self.arm not in ("cuatro", "sin_poda") and self.capacity > 1:
            idle = [s for s in self.last_use if s != source and age - self.last_use[s] >= self.expiry]
            if idle:
                victim = min(idle, key=lambda s: (self.last_use[s], s))
                action = Action("reuse", source, victim, "prune")
                self.apply(action, source)
                for h in m.body.heads:
                    h.routes.pop(victim, None)
                del m.router.prototypes[victim], m.router.counts[victim], self.last_use[victim]
                m.tag, m.guard_source = source, source
                events.append(("poda", victim))
        if distance > self.threshold and self.arm == "cuatro":
            unused = sorted(head.live.keys() - self.last_use.keys())
            if unused:
                dest = unused[0]
                self.bind(dest, cue)
                self.last_use[dest] = age
                events.append(("asigna", dest))
        elif distance > self.threshold and len(head.live) < self.capacity:
            dest = head.serial
            self.apply(Action("grow", dest), dest)
            # Interpola entre la respuesta local del padre somático y logits uniformes.
            for h in m.body.heads:
                neutral = -h.common.copy()
                neutral[1] -= 1.
                h.live[dest] = self.fidelity * h.live[source] + (1. - self.fidelity) * neutral
            self.bind(dest, cue)
            self.last_use[dest] = age
            events.append(("crece", dest))
        for h in m.body.heads:
            h.check()
        return events

    def apply(self, action, tag):
        heads = self.m.body.heads
        if not all(action in h.actions() for h in heads):
            raise ValueError(f"acción física inviable {action}")
        for h in heads:
            h.apply(action, tag, self.m.age // 4)

    def geometry(self):
        h, other = self.m.body.heads
        assert (set(h.live), set(h.cold), h.routes) == (set(other.live), set(other.cold), other.routes)
        return physical(self.m)
