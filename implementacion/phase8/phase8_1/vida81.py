"""Vidas independientes, observación causal y exámenes congelados con números aleatorios comunes."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import resource
import time

import numpy as np

from arena72 import ticket
from banks80 import (PAIRS, array_hash, arrow_policy, grid_exam, grid_game, grid_inputs, preview, view)
from base72 import digest, load_json, save_json, sha, worker_lock
from birth80 import Child, nacer
from cues_r3 import arrows, context, practice_input, sample
from design_r2 import read_group, write_group
from development_r1 import physical
from diseno81 import CUTS, key, rng
from escala80 import LEVELS
from games_r1 import randoms


@lru_cache(maxsize=40000)
def arrow_cue(w, variant, task, block, channel, batch):
    base, _, _ = context(w.panel, w.unit)
    cue = base[task]
    if variant == "parcial" and block >= 3:
        # Alternar tandas con un desplazamiento independiente del agente y de su genoma.
        offset = key(w.panel, w.unit, block, task, channel, "fase") % 2
        if (batch + offset) % 2:
            noise = rng(w.panel, w.unit, block, task, channel, batch, "visibilidad")
            others = [t for t in range(3) if t != task]
            other = others[int(noise.integers(2))]
            alpha = int(noise.integers(3, 7))/8.
            cue = alpha*cue + (1-alpha)*base[other]
    return tuple(map(float, cue))


@lru_cache(maxsize=512)
def arrow_features(cue):
    x = np.zeros((4, 8))
    x[:, 0] = 1.
    x[:, 2:6] = np.eye(4)
    x[:, 6] = cue[0] - cue[1]
    x[:, 7] = cue[2]
    return x


@lru_cache(maxsize=2048)
def exams_inputs(w, block, cut, task, variant):
    tickets = [ticket(w.panel, w.unit, ("examen-8.0", block, cut, task), p, s)
               for p in range(PAIRS) for s in (0, 1)]
    a = np.stack([(arrows(t.world) + 2*t.seat) % 4 for t in tickets])
    u, v = (randoms(np.array([getattr(t, attr) for t in tickets], dtype=np.uint64))
            for attr in ("actor","rival"))
    cues = [arrow_cue(w, variant, task, block, ("examen", cut), p) for p in range(PAIRS)]
    unique = list(dict.fromkeys(cues))
    ind = np.repeat([unique.index(c) for c in cues], 2)
    truth = context(w.panel, w.unit)[2][task]
    rivals = np.stack([(v < level).sum(1) for level in LEVELS])
    return a, u, truth, rivals, unique, ind


def exam(w, variant, block, cut, task, children):
    if w.bank == "morpho":
        native = grid_exam(w.panel, w.unit, block, cut, task, children)
        return [dict(task=task, cut=cut, score=x["score"], seats=x["seats"], sha=x["action_sha"],
                     margins=x["margins"]) for x in native]
    a, u, truth, rivals, cues, ind = exams_inputs(w, block, cut, task, variant)
    results = []
    for c in children:
        probs = np.stack([arrow_policy(preview(c, cue), arrow_features(cue))[1] for cue in cues])
        actions = sample(probs[ind[:,None], a], u)
        hits = (actions == truth[a]).sum(1)
        diff = hits[None,:] - rivals
        points = 100*(diff > 0) + 50*(diff == 0)
        results.append(dict(task=task, cut=cut, score=float(points.mean()),
                            seats=[float(points[:,seat::2].mean()) for seat in (0,1)],
                            levels=points.mean(1).tolist(), hits=hits.tolist(),
                            sha=array_hash(actions.astype(np.uint8))))
    return results


def train_arrows(w, block, e, task, cue, models):
    a, u, v = practice_input(w.panel, w.unit, 0, block, e)
    x = arrow_features(cue)[a]
    targets = context(w.panel, w.unit)[2][task, a]
    rival = (v < .55).astype(np.int8)
    out = []
    for m in models:
        z, p = arrow_policy(m, x)
        act = sample(p, u)
        out.append(dict(x=x, z=z, p=p, action=act, reward=(act == targets).astype(np.int8)-rival,
                        tag=np.full(len(a), m["tags"][0]), signature=np.array(cue)))
    return out


def count_event(counts, event, margin):
    if event is None:
        return
    kind = event["action"][0]
    counts[kind] += 1
    adv = event["wake_advantage"]
    if adv is not None:
        counts["legal"] += 1
        counts["sensible_rango"] += int(.05 < adv <= 20)
        counts["sensible_neutral"] += int((adv > 1.) != (adv > margin))


def block_run(w, variant, block, children, plastic):
    task = w.order[block]
    starts = [digest(c.sealed()) for c in children]
    counts = [Counter() for c in children]
    exams = [[] for c in children]
    tapes = [sha256() for c in children]
    peak = [physical(c.member)["total"] for c in children]
    prepared = grid_inputs(w.panel, w.unit, block, -1, task, True) if w.bank == "morpho" else None
    for e in range(97):
        if e in CUTS:
            targets = range(3) if e == 96 and block == 4 else (task,)
            for t in targets:
                for rows, x in zip(exams, exam(w, variant, block, e, t, children), strict=True):
                    rows.append(x)
        if e == 96:
            break
        cue = (arrow_cue(w, variant, task, block, "practica", e//8) if prepared is None
               else tuple(prepared[1][e]))
        for c, active, tally in zip(children, plastic, counts, strict=True):
            if active:
                count_event(tally, c.begin_cue(cue), c.rules.margin)
        models = [view(c, cue) for c in children]
        if prepared is None:
            traces = train_arrows(w, block, e, task, cue, models)
        else:
            traces = grid_game(prepared[0][e], cue, task, models)[0]
        for i, (c, tr, active) in enumerate(zip(children, traces, plastic, strict=True)):
            if active:
                count_event(counts[i], c.finish(tr), c.rules.margin)
            tape = np.column_stack((tr["tag"], tr["action"], tr["reward"])).astype("<i2")
            tapes[i].update(tape.tobytes())
            peak[i] = max(peak[i], physical(c.member)["total"])
    rows = []
    for i,c in enumerate(children):
        snap = c.sealed()
        assert c.pending is None and c.member.age == (96*(block+1) if plastic[i] else 0)
        assert peak[i] <= 64 and len(c.member.body.heads[0].cold) <= 1
        rows.append(dict(start=starts[i], end=digest(snap), checkpoint=snap, exams=exams[i],
                         practice_sha=tapes[i].hexdigest(), events=dict(counts[i]), stored=peak[i],
                         cold=len(c.member.body.heads[0].cold)))
    return dict(block=block, task=task, rows=rows)


def summarize(w, blocks, slot):
    curves, seats, events, times = [], [], Counter(), []
    for b, state in enumerate(blocks):
        r = state["rows"][slot]
        task = state["task"]
        primary = [x for x in r["exams"] if x["task"] == task]
        assert [x["cut"] for x in primary] == list(CUTS)
        ys = [x["score"] for x in primary]
        curves.append(ys)
        seats.append([np.trapezoid([x["seats"][s] for x in primary], CUTS)/96 for s in (0,1)])
        events.update(r["events"])
        if b < 3:
            reached = 0 if b == 0 and ys[0] >= 60 else next(
                (CUTS[j] for j in range(1, len(ys)) if ys[j-1] >= 60 and ys[j] >= 60), None)
            times.append(reached)
    last = blocks[-1]
    final = [x["score"] for x in sorted(last["rows"][slot]["exams"], key=lambda item:item["task"]) if x["cut"] == 96]
    assert len(final) == 3
    return dict(auc=float(np.trapezoid(curves, CUTS, axis=1).mean()/96),
                terminal=float(np.mean(final)), retention=float(np.mean([v for i,v in enumerate(final) if i!=last["task"]])),
                arrival=curves[0][0], returns=float(np.mean([r[0] for r in curves[3:]])), final=final,
                first_time=times, seats=np.mean(seats, axis=0).tolist(), curves=curves, events=dict(events),
                action_sha=digest([s["rows"][slot]["practice_sha"] for s in blocks]),
                max_stored=max(s["rows"][slot]["stored"] for s in blocks))


def lives(w, variant, genomes, plastic, home, registry):
    """La cadena guarda el cursor ambiental y todos los estados. Un recibo es el punto de commit."""
    if len(genomes) != len(plastic) or not genomes:
        raise ValueError("lote vacío o desalineado")
    contract = digest(dict(world=w.__dict__, variant=variant, genomes=[g.to_dict() for g in genomes],
                           plastic=plastic, registry=registry))
    previous = None
    blocks = []
    children = [nacer(g, w.birth_seed) for g in genomes]
    with worker_lock(home/"grupo.lock"):
        for b in range(5):
            body, receipt = home/f"b{b}.json.gz", home/f"b{b}.recibo.json"
            if receipt.exists():
                rec = load_json(receipt)
                if (rec["contract"], rec["parent"], rec["sha"]) != (contract, previous, sha(body)):
                    raise ValueError(f"bloque o parentesco alterado en {body}")
                data = read_group(body)
                if data["block"] != b or data["task"] != w.order[b]:
                    raise ValueError("cursor ambiental inválido")
                children = [Child.rehydrate(r["checkpoint"]) for r in data["rows"]]
            else:
                before, cpu = time.perf_counter(), time.process_time()
                data = block_run(w, variant, b, children, plastic)
                write_group(body, data)
                rec = dict(contract=contract, parent=previous, sha=sha(body), wall=time.perf_counter()-before,
                           cpu=time.process_time()-cpu, rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
                save_json(receipt, rec, exclusive=True)
            if blocks:
                assert all(r["start"] == p["end"] for r,p in zip(data["rows"], blocks[-1]["rows"], strict=True))
            previous = rec["sha"]
            blocks.append(dict(block=b, task=data["task"], rows=[{k:v for k,v in row.items() if k!="checkpoint"} for row in data["rows"]]))
    return dict(contract=contract, chain=previous, world=w.__dict__, entries=[summarize(w,blocks,i) for i in range(len(children))])
