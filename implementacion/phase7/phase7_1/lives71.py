"""Resumable life branches. Only the referee knows A/B/C and assigns games."""
from time import perf_counter, process_time
import resource
import numpy as np
from base71 import ROOT, OUT, ARMS, digest, seal, verify, save_json, load_json, worker_lock
from game71 import play
from learner71 import Life, EDUCATION, PRACTICE_A
from world71 import seed, roster, CUTS, RETURN, HELD


def learn_block(home, key, learner, opponent, panel, life, stream, start, stop, mode):
    path = home / "bloques" / (key+".json")
    before = digest(learner.snapshot())
    if path.exists():
        old = load_json(path)
        if old["before"] != before or old["setup"] != [opponent, stream, start, stop, mode]:
            raise ValueError(f"checkpoint incompatible {path}")
        return Life.restore(old["state"])
    log = []
    sim_time = update_time = 0.
    cpu = process_time()
    for episode in range(start, stop):
        clk = perf_counter()
        trace = play(learner, opponent, panel, life, stream, 1, episode=episode)
        sim_time += perf_counter() - clk
        clk = perf_counter()
        if mode == "frozen":
            record = dict(public_return=int(trace["reward"].sum()))
        else:
            record = learner.update(trace, structure=mode == "full")
        update_time += perf_counter()-clk
        record["actions"] = trace["action"].tolist()
        record["probabilities"] = trace["p"][np.arange(len(trace["x"])), trace["action"]].tolist()
        record["route"] = trace["tag"].tolist()
        log.append(record)
    snap = learner.snapshot()
    if mode == "frozen" and digest(snap) != before:
        raise AssertionError("mutación del gemelo congelado")
    save_json(path, dict(setup=[opponent, stream, start, stop, mode], before=before, state=snap, episodes=log,
                         seconds=dict(play=sim_time, update=update_time, cpu=process_time()-cpu)))
    return learner


def practice(home, label, m, rival, panel, life, stream, start, end, mode):
    for e in range(start, end, 4):
        m = learn_block(home, f"{label}_{e:02d}", m, rival, panel, life, stream, e, min(e+4, end), mode)
    return m


def probe(model, opponent, panel, life, pairs, terrain="estandar"):
    return play(model, opponent, panel, life, "juez_"+terrain, pairs, terrain=terrain).astype(int).tolist()


def frozen_probe(model, rivals, panel, life, pairs, shifted=False):
    before = digest(model.snapshot())
    result = {name: probe(model, rival, panel, life, pairs) for name, rival in rivals.items()}
    if shifted:
        for name, rival in rivals.items():
            result[name+"_pilares"] = probe(model, rival, panel, life, pairs, "pilares")
    if before != digest(model.snapshot()):
        raise AssertionError("escritura durante examen")
    return result


def one_life(job):
    panel, life, pairs = job
    home = OUT/"vidas"/panel/f"{life:03d}"
    end = home/"sello.json"
    with worker_lock(home/".lock"):
        if end.exists():
            verify(end)
            if load_json(home/"juicio.json")["pairs"] != pairs:
                raise ValueError("cambió el número de sondas")
            return
        start = perf_counter()
        rivals = roster(panel, life)
        cap = 1 + (life//8 + life%2) % 2
        identity = str(seed(panel, life, "birth"))
        states, baseline = {}, {}
        for kind in ("dinamico","banco"):
            m = Life(kind, cap, identity, load_json(OUT/"calificacion.json")["chosen"])
            m = practice(home, kind+"_edu", m, "azar", panel, life, "educacion", 0, EDUCATION, "full")
            baseline[kind] = frozen_probe(m, {"A":rivals["A"]}, panel, life, pairs)
            m = practice(home, kind+"_A", m, rivals["A"], panel, life, "practica_A", 0, PRACTICE_A, "full")
            states[kind] = m.snapshot()
        forks, summary = {}, {}
        held = {k:k for k in HELD}
        for arm in ARMS:
            m = Life.restore(states["banco" if arm == "banco" else "dinamico"])
            forks[arm] = digest(m.snapshot())
            mode = {"congelado":"frozen", "anatomia":"weights"}.get(arm,"full")
            opponent = rivals["C" if arm == "expuesto_C" else "B"]
            visits = {}
            for i, cut in enumerate(CUTS):
                if i:
                    m = practice(home, arm+"_B", m, opponent, panel, life, "transferencia", CUTS[i-1], cut, mode)
                names = dict(B=rivals["B"])
                if cut in (0, 32):
                    names.update(A=rivals["A"], C=rivals["C"])
                if cut == 32 and panel != "piloto" and arm in ("dinamico","congelado","banco"):
                    names.update(held)
                visits[str(cut)] = frozen_probe(m, names, panel, life, pairs)
                if cut == 32 and panel != "piloto" and arm in ("dinamico","congelado","banco"):
                    snap_hash = digest(m.snapshot())
                    for name in ("B", *HELD):
                        visits[str(cut)][name+"_pilares"] = probe(m, names[name], panel, life, pairs, "pilares")
                    assert digest(m.snapshot()) == snap_hash
            recovery = {"0": visits["32"]["A"]}
            for prev, cut in zip(RETURN[:-1], RETURN[1:], strict=True):
                m = practice(home, arm+"_retorno", m, rivals["A"], panel, life, "retorno", prev, cut,
                             "weights" if arm == "anatomia" else "full")
                recovery[str(cut)] = frozen_probe(m, {"A":rivals["A"]}, panel, life, pairs)["A"]
            summary[arm] = dict(B=visits, recovery=recovery)
        assert len(set(forks[k] for k in ("dinamico","congelado","anatomia","expuesto_C"))) == 1
        ref = dict(rivals)
        if panel != "piloto":
            ref.update(held)
        reference = {name: probe("recolector", opp, panel, life, pairs) for name, opp in ref.items()}
        if panel != "piloto":
            for name in ("B", *HELD):
                reference[name+"_pilares"] = probe("recolector", ref[name], panel, life, pairs,"pilares")
        save_json(home/"juicio.json", dict(panel=panel, life=life, pairs=pairs, cap=cap, roster=rivals, forks=forks,
                  education=baseline, arms=summary, reference=reference, life_wall_s=perf_counter()-start,
                  peak_process_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
        seal(end, [home/"juicio.json", *sorted((home/"bloques").glob("*.json"))])
