"""Gemelos de práctica y sondeos emparejados con preservación de la copia elegida."""
from hashlib import sha256
import numpy as np
from banks80 import view
from base72 import digest, worker_lock
from diseno81 import commit
from juegos import cue_for, examine, interactions
from vidas_r4 import checkpoint
from diseno_progreso import CUTS, OUT, TASKS, World, early, express, inherit, policies

# Índices 0–1 desde el nacimiento, 2–4 desde la partida 5, 5–6 para las dos copias.
WEIGHTS = (0., 1., 0., .5, 1., 0., 1.)


def trace_bytes(trace):
    return np.column_stack((trace["action"], trace["reward"])).astype("i1").tobytes()


def frozen_pair(w, children):
    scores = [[], []]
    tapes = [[], []]
    for seat in (0, 1):
        cue = cue_for(w, seat, True)
        traces = interactions(w, seat, [view(c,cue) for c in children], cue, True)
        for j, tr in enumerate(traces):
            scores[j].append(int(tr["reward"].sum()))
            tapes[j].append(trace_bytes(tr).hex())
    return dict(scores=scores, tapes=tapes)


def update(w, episode, group, ids, hashes, support=False):
    cue = cue_for(w, episode, support)
    for i in ids:
        group[i].begin_cue(cue)
    traces = interactions(w, episode, [view(group[i],cue) for i in ids], cue, support)
    tapes = []
    for i, tr in zip(ids, traces, strict=True):
        tr["signature"] = np.asarray(cue)
        group[i].finish(tr)
        tape = trace_bytes(tr)
        hashes[i].update(tape)
        if support:
            tapes.append(tape.hex())
    return tapes


def simulate(w, g, packet):
    group = [express(g, w.birth(), packet, a) for a in WEIGHTS]
    starts = [digest(c.sealed()) for c in group]
    hashes = [sha256() for _ in group]
    before = frozen_pair(w, group[5:])
    gate = early(before["scores"])
    reads, probes = [], []
    for elapsed in range(97):
        if elapsed in CUTS:
            reads.append(examine(w, elapsed, group))
        if elapsed == 12:
            snapshot = [digest(c.sealed()) for c in group[5:]]
            after = frozen_pair(w, group[5:])
            assert snapshot == [digest(c.sealed()) for c in group[5:]]
            decisions = policies(before["scores"], after["scores"])
        if elapsed == 96:
            break
        ids = [0,1]
        if elapsed >= 4:
            ids.extend([2,3,4])
        if elapsed >= 16:
            ids.extend([5,6])
        update(w, elapsed, group, ids, hashes)
        if elapsed in (5,7,9,11):
            # Un par de partidas cobrado: ambos extremos ven la misma entrada y azar.
            episode = 2+(elapsed-5)//2
            probes.append(update(w, episode, group, [5,6], hashes, support=True))
    ages = [c.member.age for c in group]
    assert ages == [96,96,92,92,92,84,84]
    return dict(world=w.address(), birth=w.birth(), start=starts, reads=reads,
                before=before, after=after, gate=gate, decisions=decisions, probes=probes, trained=snapshot,
                tapes=[h.hexdigest() for h in hashes], end=[c.sealed() for c in group])


def lot(job):
    p, method, stamp = job
    folder = OUT/"vidas"/f"l{p:02d}"/method
    assets = []
    with worker_lock(folder/"grupo.lock"):
        for side in (0,1):
            g, parent, packet = inherit(p, method, side)
            for rep in range(4):
                meta = dict(pod=p, regime=method, side=side, rep=rep, registry=stamp,
                            parent=digest(parent), genome=g.to_dict(), packet=packet.hex())
                contract = digest(meta)
                previous = None
                for name in TASKS:
                    w = World(p, side, rep, name)
                    tag = f"s{side}m{rep}_{name}"
                    _, previous = checkpoint(folder, tag, contract, previous, lambda: simulate(w,g,packet))
                assets.append(dict(**meta, chain=previous))
        dst = folder/"resumen.json"
        commit(dst, dict(source=stamp, cases=assets))
    return str(dst.relative_to(OUT))
