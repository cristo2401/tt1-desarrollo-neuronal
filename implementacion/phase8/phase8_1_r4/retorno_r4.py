"""Criba prospectiva y tres políticas de retorno que parten del mismo cuerpo aprendido."""
from collections import Counter
from dataclasses import replace
from hashlib import sha256

import numpy as np
from banks80 import grid_game, view
from base72 import digest, load_json, sha, worker_lock
from birth80 import Child, PublicCards, nacer
from diseno81 import alleles, commit
from diseno_r4 import ARCH, OUT, SCREEN, base, screen_world
from player_r2 import Member
from simular_arena import run_block, stimuli
from vidas_r4 import checked_summary, checkpoint, compact, curves, integrate, parallel, seal

POLICIES = ("normal", "alto", "apagado", "copia")
RETURN_FIELDS = ("area", "llegada", "temprana", "retencion", "retorno_1", "retorno_2", "reactivaciones", "ocasiones")


class NoWake(Child):
    """Elige la mejor opción nativa entre las que conservan el archivo sin despertarlo."""
    def decision(self, cue, trace=None, review=None):
        inherited = self.rules
        self.rules = replace(inherited, margin=float("inf"))
        try:
            op, advantage = super().decision(cue, trace, review)
        finally:
            self.rules = inherited
        if op.kind == "reactivar":
            raise ValueError("la política de control despertó una rama")
        return op, advantage


def warm_block(c, pos, child):
    stream, task = c.streams()[pos], c.tasks()[pos]
    tickets, cues, inputs = stimuli(c.space("mapa", 0), c.space("accion", 0), stream, task)
    start = digest(child.sealed())
    source, tape = Counter(), sha256()
    for t, public in zip(tickets, cues, strict=True):
        cue = tuple(public)
        child.begin_cue(cue)
        trace = grid_game(t, cue, task, [view(child, cue)])[0][0]
        tag = int(trace["tag"][0])
        source[str(child.member.body.heads[0].routes[tag])] += 1
        child.finish(trace)
        tape.update(np.column_stack((trace["tag"], trace["action"], trace["reward"])).astype("<i2").tobytes())
    end = child.sealed()
    assert child.member.age == 96*(pos+1) and sum(source.values()) == 96
    return dict(position=pos, task=task, inputs=inputs, start=start, end=digest(end), checkpoint=end,
                history=dict(source), practice=tape.hexdigest())


def split(state):
    ref = Child.rehydrate(state)
    if not ref.member.body.heads[0].cold:
        raise ValueError("se requiere archivo al inicio del retorno")
    phen = state["phenotype"]
    group = []
    for name in POLICIES:
        cls = NoWake if name == "apagado" else Child
        genome = alleles(ref.genome, 0., float(name == "alto"), ref.genome.genome_id+"/"+name,
                         ref.genome.generation, "INTERVENCION_AL_RETORNO")
        ch = cls(genome, ref.birth_seed, Member.restore(phen["member"]), PublicCards(phen["cards"]))
        assert digest(ch.snapshot()) == digest(ref.snapshot()) and ch.member.age == 288
        group.append(ch)
    return group


def return_metrics(blocks, i):
    scores = np.array([curves(b["rows"][i], b["task"]) for b in blocks])
    final = np.array([[v["score"] for v in deck if v["cut"] == 96] for deck in blocks[-1]["rows"][i]["exams"]])
    events = Counter()
    for b in blocks:
        events.update(b["rows"][i]["events"])
    auc = integrate(scores)
    return list(map(float, [auc.mean(), scores[:, 0].mean(), integrate(scores, 24).mean(),
                            np.delete(final, blocks[-1]["task"], axis=1).mean(), *auc,
                            events["reactivar"], events["legal"]]))


def assay(job):
    c, registry = job
    home = c.home()
    stamp = digest([registry, c.__dict__, "prefijo_y_bifurcacion"])
    with worker_lock(home/"grupo.lock"):
        completed = home/"resumen.json"
        if completed.exists():
            eligible = load_json(completed)["eligible"]
            tags = [f"p{p}" for p in range(3)] + (["b3", "b4"] if eligible else [])
            return checked_summary(home, stamp, tags)
        child = nacer(base(c.run), c.birth())
        previous, history = None, []
        for pos in range(3):
            start = digest(child.sealed())
            record, previous = checkpoint(home, "p"+str(pos), stamp, previous, lambda: warm_block(c, pos, child))
            assert record["start"] == start and record["end"] == digest(record["checkpoint"])
            child = Child.rehydrate(record["checkpoint"])
            history.append(record["history"])
        cold = sorted(child.member.body.heads[0].cold)
        result = dict(contract=stamp, panel=c.panel, world=c.run, eligible=bool(cold), prefix=previous,
                      split=digest(child.snapshot()), cold=cold, order=c.tasks(), archive_exposure=None)
        if cold:
            source = str(cold[0])
            result["archive_exposure"] = {str(task):h.get(source, 0) for task, h in zip(c.tasks()[:3], history, strict=True)}
            group = split(child.sealed())
            slim = []
            for pos in (3, 4):
                starts = [digest(ch.sealed()) for ch in group]
                raw, previous = checkpoint(home, "b"+str(pos), stamp, previous,
                                           lambda: run_block(c, pos, group, [True]*len(group)))
                for r, s in zip(raw["rows"], starts, strict=True):
                    assert r["start"] == s and r["end"] == digest(r["checkpoint"])
                norm, high, off, sham = raw["rows"]
                assert norm["checkpoint"]["phenotype"] == sham["checkpoint"]["phenotype"]
                assert all(norm[k] == sham[k] for k in ("exams", "practice", "events"))
                assert off["events"].get("reactivar", 0) == 0
                group = [(NoWake if p == "apagado" else Child).rehydrate(r["checkpoint"])
                         for p, r in zip(POLICIES, raw["rows"], strict=True)]
                slim.append(dict(task=raw["task"], rows=[dict(exams=r["exams"], events=r["events"]) for r in raw["rows"]]))
            result["metrics"] = {p:return_metrics(slim, i) for i, p in enumerate(POLICIES)}
        result["chain"] = previous
        commit(completed, result)
        return completed


def archive(registry, workers):
    for stage in ARCH:
        jobs = [(screen_world(stage, i), registry) for i in range(SCREEN)]
        files = parallel(assay, jobs, workers, stage)
        seal(stage, registry, files)
