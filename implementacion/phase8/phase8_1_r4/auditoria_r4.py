"""Recálculo de marcadores brutos, pedigrí, controles contrafactuales y particiones."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import t
from arena72 import ticket
from base72 import digest, load_json, sha
from birth80 import Child, MARGIN, RATE, decode, nacer
from design_r2 import read_group
from diseno81 import CUTS, commit
from diseno_arena import practice_tickets
from diseno_r4 import (ANCHORS, ARCH, FIELDS, LINES, METHODS, OUT, PANELS, PREV, SCREEN, SIZE,
                       TypedGenome, base, key, mature_as, rng, screen_world, worlds)
from retorno_r4 import NoWake, POLICIES, split
from seleccion_r4 import candidate_roster, cohort, exterior_roster, frozen_selection, record_path
from simular_arena import run_block
from vidas_r4 import pack, validate_seal


def read_receipted(home, tag, stamp, previous, cost):
    mark = load_json(home/(tag+".recibo.json"))
    raw = home/(tag+".json.gz")
    assert (mark["contract"], mark["previous"], mark["sha"]) == (stamp, previous, sha(raw))
    cost["cpu_sec"] += mark["cpu"]
    cost["peak_mib"] = max(cost["peak_mib"], mark["peak_mib"])
    return read_group(raw), mark["sha"]


def exam_points(row, pos, task):
    """Recompone los nueve cortes, puntuaciones por asiento y terminal desde las partidas."""
    curves, ends = [], []
    for deck in row["exams"]:
        expected = [(cut, opponent) for cut in CUTS for opponent in (range(3) if pos == 4 and cut == 96 else [task])]
        assert [(r["cut"], r["task"]) for r in deck] == expected
        margins = np.asarray([r["margins"] for r in deck], dtype=int)
        assert margins.shape == (len(expected), 16)
        pts = (1+np.sign(margins))*50
        scores = pts.mean(axis=1)
        assert np.array_equal(scores, [r["score"] for r in deck])
        assert np.array_equal(pts.reshape(-1, 8, 2).mean(axis=1), [r["seats"] for r in deck])
        assert np.array_equal((margins > 0).sum(1), [r["wins"] for r in deck])
        assert np.array_equal((margins == 0).sum(1), [r["ties"] for r in deck])
        assert all(r["n"] == 16 and len(r["action_sha"]) == 64 for r in deck)
        curves.append([v for v, (_, op) in zip(scores, expected, strict=True) if op == task])
        if pos == 4:
            ends.append(scores[-3:])
    assert len(curves) == 2
    return np.mean(curves, axis=0), (np.mean(ends, axis=0) if ends else None), len(expected)*32


def auc(values, stop):
    v = np.asarray(values)
    i = CUTS.index(stop)
    return (v[..., 1:i+1]+v[..., :i]) @ np.diff(CUTS[:i+1]) / (2*stop)


def audit_life(job):
    c, roster, link, replay = job
    home = c.home()
    s = load_json(home/"resumen.json")
    genes, index = pack(roster)
    assert s["index"] == index and s["fields"] == list(FIELDS)
    assert s["contract"] == digest([link, c.__dict__, [(tag, g.to_dict(), val) for tag,g,val in roster]])
    n = len(genes)
    assert (s["logical"], s["unique"]) == (len(roster), n)
    bodies = [nacer(g, c.birth()) for g, _ in genes]
    starts = [digest(ch.sealed()) for ch in bodies]
    costs = Counter(groups=1, logical=len(roster), physical=n, active=sum(p for _,p in genes))
    previous, scored = None, np.zeros((n, 5, len(CUTS)))
    terminal = np.zeros((n, 3))
    for pos in range(5):
        raw, previous = read_receipted(home, f"b{pos}", s["contract"], previous, costs)
        task = c.tasks()[pos]
        assert (raw["position"], raw["task"], raw["stream"]) == (pos, task, c.streams()[pos])
        assert len(raw["rows"]) == n
        if replay and pos == 4:
            check = run_block(c, pos, bodies, [p for _,p in genes])
            assert digest(check) == digest(raw)
            costs["replayed_blocks"] += 1
        if replay and pos == 3:
            bodies = [Child.rehydrate(r["checkpoint"]) for r in raw["rows"]]
        for j, (r, (g, plastic)) in enumerate(zip(raw["rows"], genes, strict=True)):
            cp = r["checkpoint"]
            assert len(r["practice"]) == 64 and r["start"] == starts[j] and r["end"] == digest(cp)
            assert cp["birth_seed"] == c.birth() and digest(cp["genome"]) == digest(g.to_dict())
            assert cp["expressed"] == decode(g).__dict__ and r["peak"] <= 64 and r["cold"] <= 1
            ph = cp["phenotype"]
            assert ph["member"]["age"] == 96*(pos+1)*plastic and ph["pending"] is None
            if not plastic:
                assert r["end"] == starts[j]
            starts[j] = r["end"]
            scored[j,pos], finals, count = exam_points(r, pos, task)
            if pos == 4:
                terminal[j] = finals
            costs["exams"] += count
        costs["states"] += n
        costs["practice"] += 96*n
        if "ref/copia" in index:
            a,b = [raw["rows"][index["ref/"+tag]] for tag in ("fundador","copia")]
            assert a["checkpoint"]["phenotype"] == b["checkpoint"]["phenotype"]
            assert all(a[k] == b[k] for k in ("exams","practice","events"))
    assert previous == s["chain"]
    full = auc(scored, 96)
    trained = scored[:, :3, :] >= 60
    qualified = trained[:, :, 1:] & trained[:, :, :-1]
    times = np.where(qualified.any(-1), np.array(CUTS[1:])[qualified.argmax(-1)], 96)
    measures = np.column_stack([full.mean(1), terminal.mean(1), np.delete(terminal, c.tasks()[-1], 1).mean(1),
                                auc(scored, 24).mean(1), times.mean(1), 100*qualified.any(-1).mean(1),
                                full[:, 3:].mean(1), scored[:, 3:, 0].mean(1)])
    np.testing.assert_allclose(measures, s["metrics"], rtol=0, atol=1e-10)
    return c.panel, dict(costs)


def audit_return(job):
    c, registry = job
    home = c.home()
    s = load_json(home/"resumen.json")
    assert s["contract"] == digest([registry, c.__dict__, "prefijo_y_bifurcacion"])
    current = nacer(base(c.run), c.birth())
    previous = None
    hist = {}
    costs = Counter(screened=1)
    for pos in range(3):
        raw, previous = read_receipted(home, f"p{pos}", s["contract"], previous, costs)
        assert raw["start"] == digest(current.sealed()) and raw["end"] == digest(raw["checkpoint"])
        assert raw["position"] == pos and raw["task"] == c.tasks()[pos] and sum(raw["history"].values()) == 96
        current = Child.rehydrate(raw["checkpoint"])
        assert current.member.age == 96*(pos+1)
        if c.run == 0 and pos == 0:
            native = run_block(c, 0, [nacer(base(c.run), c.birth())], [True])["rows"][0]
            assert native["practice"] == raw["practice"] and native["end"] == raw["end"]
            costs["replayed_prefixes"] += 1
        hist[str(raw["task"])] = raw["history"]
        costs["practice"] += 96
        costs["states"] += 1
    cold = current.member.body.heads[0].cold
    assert bool(cold) == s["eligible"] and sorted(cold) == s["cold"] and digest(current.snapshot()) == s["split"]
    assert s["prefix"] == previous
    if not cold:
        assert s["chain"] == previous and "metrics" not in s
        assert not (home/"b3.recibo.json").exists()
        return c.panel, dict(costs)
    costs["eligible"] += 1
    assert s["archive_exposure"] == {task:h.get(str(next(iter(cold))), 0) for task,h in hist.items()}
    bodies = split(current.sealed())
    values = np.zeros((4,2,len(CUTS)))
    events = [Counter() for _ in bodies]
    for pos in (3, 4):
        raw, previous = read_receipted(home, f"b{pos}", s["contract"], previous, costs)
        assert raw["position"] == pos and raw["task"] == c.tasks()[pos] and len(raw["rows"]) == 4
        final_scores = []
        for i, (name, body, row) in enumerate(zip(POLICIES, bodies, raw["rows"], strict=True)):
            assert digest(body.sealed()) == row["start"] and row["end"] == digest(row["checkpoint"])
            body = (NoWake if name == "apagado" else Child).rehydrate(row["checkpoint"])
            assert body.member.age == 96*(pos+1) and not body.pending and row["peak"] <= 64
            assert body.rules.rate == .9 and body.rules.margin == (20. if name == "alto" else 1.)
            assert bool(body.member.body.heads[0].cold) == bool(row["cold"])
            bodies[i] = body
            events[i].update(row["events"])
            values[i, pos-3], ends, count = exam_points(row, pos, raw["task"])
            final_scores.append(ends)
            costs["exams"] += count
            costs["practice"] += 96
            costs["states"] += 1
        a, _, off, sham = raw["rows"]
        assert a["exams"] == sham["exams"] and a["practice"] == sham["practice"]
        assert a["checkpoint"]["phenotype"] == sham["checkpoint"]["phenotype"] and off["events"].get("reactivar", 0) == 0
    assert s["chain"] == previous
    area = auc(values, 96)
    statistics = np.column_stack([area.mean(1), values[:,:,0].mean(1), auc(values, 24).mean(1),
                                  np.delete(np.array(final_scores), c.tasks()[-1], 1).mean(1), area,
                                  [e["reactivar"] for e in events], [e["legal"] for e in events]])
    np.testing.assert_allclose(statistics, [s["metrics"][n] for n in POLICIES], rtol=0, atol=1e-10)
    return c.panel, dict(costs)


def pedigree():
    from evolucion81 import reflect
    total = 0
    for line in range(LINES):
        for generation in (0,1):
            record = load_json(record_path(line, generation))
            assert record["previous"] == (None if not generation else sha(record_path(line,0)))
            stage = f"seleccion_g{generation}"
            assert record["source"] == sha(OUT/(stage+"_sellado.json"))
            cells = worlds(stage, line)
            reports = [load_json(c.home()/"resumen.json") for c in cells]
            mature = read_group(cells[0].home()/"b4.json.gz")["rows"]
            assert sha(cells[0].home()/"b4.json.gz") == record["mature_source"]
            cohort_here = cohort(line, generation)
            for method, data in record["rules"].items():
                scores = np.array([[r["metrics"][r["index"][f"{method}/{i}"]] for i in range(SIZE)] for r in reports]).mean(0)
                np.testing.assert_allclose(scores, data["scores"])
                prior = [TypedGenome.from_dict(x) for x in data["population"]]
                assert all(g.to_dict() == h.to_dict() for g, h in zip(prior, cohort_here[method], strict=True))
                tie = rng("desempate", line, generation).permutation(SIZE)
                if method == "deriva":
                    merit = lambda i: (tie[i],)
                elif method == "por_tasa":
                    merit = lambda i: (prior[i].values[RATE],tie[i])
                else:
                    col = int(method == "terminal")
                    merit = lambda i: (max(0, 40-scores[i,2]),-scores[i,col],tie[i])
                assert sorted(range(SIZE), key=merit) == data["ranking"]
                parents = sorted(data["ranking"][:2], key=lambda i:tie[i])
                assert parents == data["parents"]
                draws = rng("plazas", line, generation+1).permutation(SIZE)
                for i,(recorded, info) in enumerate(zip(data["descendencia"], data["family"], strict=True)):
                    draw = int(draws[i])
                    index = parents[draw%2]
                    parent = prior[index]
                    actual = TypedGenome.from_dict(recorded)
                    assert actual.parent_ids == (parent.genome_id,) and actual.generation == parent.generation+1
                    assert actual.lineage_id == parent.lineage_id and info["transmission"] == parent.genome_hash
                    cp = mature_as(mature[reports[0]["index"][f"{method}/{index}"]]["checkpoint"], parent)
                    assert digest(cp.sealed()) == info["state"] and cp.member.age == 480
                    assert info["new"] == actual.genome_hash and draw == info["draw"]
                    increments = rng("innovacion", line,generation+1,draw).normal(0,[.30,.45]) if draw>=2 else [0.,0.]
                    for j, locus in enumerate((RATE, MARGIN)):
                        expected = reflect(parent.values[locus]+increments[j]) if draw>=2 else parent.values[locus]
                        if method == "solo_tasa" and locus == MARGIN:
                            expected = 0.
                        assert actual.values[locus] == expected
                    assert all(v==0 for j,v in enumerate(actual.values) if j not in (RATE,MARGIN))
                    total += 1
                if generation == 0 and method == "curva":
                    order = rng("parejas",line).permutation(28)
                    choices = []
                    for rank,(a,b) in enumerate(combinations(range(SIZE), 2)):
                        if scores[b,0] > scores[a,0]:
                            a,b = b,a
                        if min(scores[[a,b],2])>=40 and scores[a,0]-scores[b,0]>=1 and 0<scores[b,1]-scores[a,1]<=2:
                            choices.append((scores[b,0]-scores[a,0],order[rank],[a,b]))
                    assert record["matched"] == (min(choices)[2] if choices else None)
    return total


def used_tickets(cell, length, exam_positions):
    ids = {cell.birth()}
    for pos in range(length):
        stream, skill = cell.streams()[pos], cell.tasks()[pos]
        for kind in ("juego", "observacion"):
            samples = practice_tickets(cell.space("mapa",0), cell.space("accion",0), stream, skill, kind)
            assert len(samples) == 96 and all(samples[i].world == samples[i+1].world for i in range(0,96,2))
            for v in samples:
                ids.update((v.world,v.actor,v.rival))
            if pos not in exam_positions:
                continue
            for d in (0,1):
                for cut in CUTS:
                    for task in (range(3) if pos==4 and cut==96 else [skill]):
                        for i in range(8):
                            for seat in (0,1):
                                v = ticket(cell.space("examen",d),0,("examen",kind,stream,cut,task),i,seat)
                                ids.update((v.world,v.actor,v.rival))
    n_exams = len(CUTS)*len(exam_positions) + 2*(4 in exam_positions)
    assert len(ids) == 1+length*2*48*5+n_exams*2*2*8*5
    return ids


def audit_seeds():
    from itertools import product
    from auditoria_r1 import address_keys
    from auditoria_r3 import keys_for
    from diseno_r1 import STAGES, canonical
    from diseno_arena import Cell, PANEL_REPS
    from diseno_r3 import PANELS as PRIOR_PANELS, Trial
    seen = set()
    spans = {}
    for stage,panel,run,rep in product(STAGES,(0,1),range(6),range(4)):
        seen.update(address_keys(canonical(stage,panel,run,rep,"morpho")))
    spans["R1"] = len(seen)
    for name, repetitions in PANEL_REPS.items():
        for r,b in product(range(6),range(repetitions)):
            seen.update(keys_for(Cell(name,r,b,0,0,0),2,2))
    spans["R2"] = len(seen)-spans["R1"]
    for name, repetitions in PRIOR_PANELS.items():
        for r,b in product(range(6),range(repetitions)):
            seen.update(keys_for(Trial(name,r,b,0,0,0),3,1))
    spans["R3"] = len(seen)-spans["R1"]-spans["R2"]
    for stage in ("seleccion_g0","seleccion_g1",*PANELS):
        before = len(seen)
        for line in range(LINES):
            cells = worlds(stage,line)
            for a,b in zip(cells[::2], cells[1::2], strict=True):
                assert a.birth() == b.birth() and set(zip(a.streams(),a.tasks())) == set(zip(b.streams(),b.tasks()))
                new = used_tickets(a, 5, range(5))
                assert new.isdisjoint(seen)
                seen.update(new)
        spans[stage] = len(seen)-before
    for stage in ARCH:
        before = len(seen)
        for i in range(SCREEN):
            c = screen_world(stage,i)
            included = load_json(c.home()/"resumen.json")["eligible"]
            new = used_tickets(c, 5 if included else 3, (3,4) if included else ())
            assert new.isdisjoint(seen)
            seen.update(new)
        spans[stage] = len(seen)-before
    return spans


def result_check(result):
    evo = result["evolution"]
    recorded = np.asarray(evo["sample"])
    for d, panel in enumerate(PANELS):
        for line in range(LINES):
            sums = np.zeros((len(METHODS),2,len(FIELDS)))
            for c in worlds(panel,line):
                s = load_json(c.home()/"resumen.json")
                for mi,m in enumerate(METHODS):
                    for gi,g in enumerate((0,2)):
                        sums[mi,gi] += np.array([s["metrics"][s["index"][f"g{g}/{m}/{j}"]] for j in range(SIZE)]).sum(0)
            np.testing.assert_allclose(sums/(SIZE*len(worlds(panel,line))), recorded[d,line], rtol=0, atol=1e-10)
    shift = np.diff(recorded[..., 0], axis=3)[..., 0]
    for i, m in enumerate(METHODS[1:], start=1):
        dif = (shift[:,:,0]-shift[:,:,i]).mean(0)
        estimate = evo["comparisons"][m]["area"]
        err = t.ppf(1-.05/8, LINES-1)*np.linalg.norm(dif-dif.mean())/np.sqrt(LINES*(LINES-1))
        np.testing.assert_allclose(estimate["ci"], [dif.mean()-err,dif.mean()+err], atol=1e-10)
    for m, ref in (("normal",0),("apagado",2)):
        vec = []
        for panel in ARCH:
            rows = [load_json(screen_world(panel,i).home()/"resumen.json") for i in range(SCREEN)]
            vec.append(np.array([r["metrics"]["alto"][0]-r["metrics"][m][0] for r in rows if r["eligible"]]))
        estimate = result["archive"]["comparisons"][m]["area"]
        assert estimate["n"] == list(map(len,vec))
        if min(estimate["n"]) >= 2:
            means = np.array([x.mean() for x in vec])
            parts = np.array([np.sum((x-x.mean())**2)/(len(x)*(len(x)-1)) for x in vec])
            avg = means.mean()
            err = 0.
            if parts.sum():
                df = parts.sum()**2 / sum(v**2/(len(x)-1) for v,x in zip(parts,vec,strict=True))
                err = .5*t.ppf(1-.05/4, df)*np.sqrt(parts.sum())
            np.testing.assert_allclose(estimate["ci"], [avg-err,avg+err], atol=1e-10)


def audit(stamp, workers):
    frozen = frozen_selection(stamp)
    result = load_json(OUT/"resultado.json")
    assert result["registry"] == stamp and result["frozen"] == frozen
    stages = ("seleccion_g0","seleccion_g1",*PANELS)
    jobs = []
    totals = {s:Counter() for s in (*stages,*ARCH)}
    for idx,stage in enumerate(stages):
        link = stamp if idx == 0 else sha(OUT/"padres_g0_sellado.json") if idx == 1 else frozen
        seal = validate_seal(stage, link)
        if idx >= 2:
            assert result["inputs"][stage] == seal
        for line in range(LINES):
            roster = candidate_roster(cohort(line, idx)) if idx < 2 else exterior_roster(line)
            jobs.extend((c, roster, link, line==0 and c.rep==1 and c.order==0) for c in worlds(stage, line))
    checks = [(screen_world(p, i), stamp) for p in ARCH for i in range(SCREEN)]
    for p in ARCH:
        assert result["inputs"][p] == validate_seal(p,stamp)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for fn, tasks in ((audit_life, jobs),(audit_return, checks)):
            for stage, data in pool.map(fn, tasks, chunksize=3):
                peak = max(totals[stage]["peak_mib"], data.pop("peak_mib",0))
                totals[stage].update(data)
                totals[stage]["peak_mib"] = peak
            print(f"Auditoría · {len(tasks)} grupos reconstruidos", flush=True)
    for stage in stages:
        s = totals[stage]
        assert s["practice"] == s["physical"]*480 and s["exams"] == s["physical"]*1504
    for stage in ARCH:
        s = totals[stage]
        assert s["screened"] == SCREEN and s["states"] == 3*SCREEN + 8*s["eligible"]
        assert s["practice"] == SCREEN*288 + 4*192*s["eligible"] and s["exams"] == 640*4*s["eligible"]
    offspring = pedigree()
    assert offspring == LINES*len(METHODS)*2*SIZE
    result_check(result)
    partitions = audit_seeds()
    out = dict(verified=True, result=sha(OUT/"resultado.json"), offspring=offspring, counts=totals, keys=partitions)
    commit(OUT/"auditoria.json", out)
    print("Auditoría ·", offspring, "nacimientos, transferencias y retornos verificados", flush=True)
