"""Pedigrí, partidas con sorteos emparejados y archivo íntegro por familia."""
from pathlib import Path
import numpy as np
from base72 import digest, load_json, sha, worker_lock
from design_r2 import read_group, write_group
from design_r3 import seed
from diseno81 import commit
from desarrollo85 import ARMS, Life, pedigree
from relevo85 import BLOCK, ORDER, Relay

HERE = Path(__file__).resolve().parent
OUT = HERE / "artifacts"
PREVIOUS = HERE.parent / "phase8_4" / "artifacts"
FILES = ("PROTOCOLO.md", "desarrollo85.py", "relevo85.py", "ensayo85.py", "campana85.py", "analisis85.py", "run.sh", "test85.py")
VERSION = "TT1/8.5/relevo/v1"


def key(*parts):
    return seed(VERSION, *parts)


def genomes(p, side, origin):
    rows = load_json(PREVIOUS / "cohortes.json")["rows"]
    source = rows[2*p + side]
    assert (source["p"], source["side"]) == (p, side)
    slot = key("plaza", p, side) % len(source["slots82"])
    rec = source["genes"]["g0" if origin == 0 else "reciente"][slot]
    return pedigree(rec, np.random.default_rng(key("pedigri", p, side)))


def register():
    files = {name: sha(HERE / name) for name in FILES}
    previous = load_json(PREVIOUS / "cierre.json")
    for name in ("artifacts/cohortes.json", "RESULTS.md"):
        assert sha(PREVIOUS.parent / name) == previous["files"][name]
    from birth80 import policy_id
    import organism, banks80, learner71, birth80, development_r1
    dependencies = {m.__name__: sha(Path(m.__file__)) for m in (organism,banks80,learner71,birth80,development_r1)}
    parents = {f"{p}-{s}-{g}": [v.to_dict() for v in genomes(p,s,g)]
               for p in range(16) for s in (0,1) for g in (0,3)}
    return commit(OUT / "registro.json", dict(files=files, previous=sha(PREVIOUS/"cierre.json"),
                  genomes=parents, dependencies=dependencies, policy=policy_id()))


def delta_events(before, after):
    prev, now = set(before["live"]), set(after["live"])
    cold, stored = set(before["cold"]), set(after["cold"])
    ev = []
    for label, ids in (("crece", now-prev-cold), ("poda", (prev|cold)-(now|stored)),
                       ("archiva", stored-cold), ("reactiva", now&cold)):
        ev.extend((label, i) for i in sorted(ids))
    return ev


def phenotype(life):
    geo = life.geometry()
    return {k: geo[k] for k in ("live","cold","routes","total","active")}


def simulate(relay, candidates, stream, blocks):
    lives = list(candidates.values())
    logs = {name: dict(birth=phenotype(c), gene=c.germ.genome_hash, events=[], exams=[], storage=[phenotype(c)["total"]])
            for name, c in candidates.items()}
    for life in lives:
        assert life.m.age == 0 and not life.m.memory and not life.child.cards.rows
        assert all(not h.common.any() and not h.cold and all(not w.any() for w in h.live.values()) for h in life.m.body.heads)
    rng = np.random.default_rng(stream)
    for name, life in candidates.items():
        logs[name]["exams"].append(relay.scores(life))
    for i in range(blocks*BLOCK):
        task = ORDER[i//BLOCK]
        draw = relay.draw(rng, task)
        for name, life in candidates.items():
            native = life.arm == "historico"
            if native:
                before = phenotype(life)
            life.begin(draw[0])
            if native:
                at_entry = phenotype(life)
                entry_ops = delta_events(before, at_entry)
                if entry_ops:
                    logs[name]["events"].append(dict(age=i+1, task=task, phase="entrada", ops=entry_ops,
                                                     before=before, after=at_entry))
                before = at_entry
            trace = relay.practice(life, task, draw)
            life.update(trace)
            row = logs[name]
            if native or (i+1)%16 == 0:
                if not native:
                    before = phenotype(life)
                    # El estado previo incorpora exactamente el mismo gradiente.
                    previous = relay.scores(life)
                    commanded = life.review(trace)
                else:
                    commanded = []
                after = phenotype(life)
                ev = delta_events(before, after)
                if not native:
                    assert set(ev) == {e for e in commanded if e[0] != "asigna"}
                    ev.extend(e for e in commanded if e[0]=="asigna")
                if ev:
                    event = dict(age=i+1, task=task, ops=ev, before=before, after=after)
                    if not native:
                        event.update(pre=previous, post=relay.scores(life))
                    row["events"].append(event)
                row["storage"].append(after["total"])
            if (i+1)%16 == 0:
                row["exams"].append(relay.scores(life))
    for name,c in candidates.items():
        assert c.m.age == blocks*BLOCK
        logs[name].update(end=phenotype(c), checkpoint=c.state())
    return logs


def family(p, side, stamp, salt):
    parents = {}
    children = {}
    for origin in (0,3):
        father, clone, mutant = genomes(p,side,origin)
        adult = Life(father,"mutante",key("vida-p",p,side))
        public = Relay(key("publico",p,side), p%2)
        parents[str(origin)] = simulate(public, {"f1":adult}, key("practica-p",p,side),4)["f1"]
        assert adult.germ.genome_hash == father.genome_hash
        for g in (clone,mutant):
            assert g.parent_ids == (adult.germ.genome_id,)
        children[str(origin)] = {}
        for variant in (0,1):
            arena = Relay(key(salt,"mundo",p,side,variant),variant)
            siblings = {arm: Life(clone if arm in ("copia","una_copia") else mutant,
                                  arm,key("vida-h",p,side,variant)) for arm in ARMS}
            children[str(origin)][str(variant)] = simulate(arena,siblings,key(salt,"practica",p,side,variant),len(ORDER))
    return dict(stamp=stamp, run=p, side=side, adults=parents, children=children)


def run_job(job):
    p,side,stamp,salt = job
    base = OUT/"familias"/f"r{p:02d}-l{side}"
    data, rec = base.with_suffix(".json.gz"), base.with_suffix(".recibo.json")
    with worker_lock(base.with_suffix(".lock")):
        if rec.exists():
            old = load_json(rec)
            if old != dict(stamp=stamp, sha=sha(data)):
                raise ValueError(f"huella alterada en {data}")
        else:
            write_group(data,family(p,side,stamp,salt))
            commit(rec,dict(stamp=stamp,sha=sha(data)))
    return p,side


def read_family(p,side,stamp):
    base = OUT/"familias"/f"r{p:02d}-l{side}"
    data = base.with_suffix(".json.gz")
    assert load_json(base.with_suffix(".recibo.json")) == dict(stamp=stamp,sha=sha(data))
    row = read_group(data)
    assert (row["run"],row["side"],row["stamp"]) == (p,side,stamp)
    return row
