import numpy as np
import pytest
from base72 import digest, load_json, sha
from birth80 import Child, MARGIN, RATE, decode, nacer
from design_r2 import read_group
from diseno_r4 import (ARCH, FIELDS, LINES, METHODS, PANELS, PREV, SIZE, Arena, base, initial,
                       matched_pair, mature_as, screen_world, select, worlds)
from estadistica_r4 import equal_panels, interval
from retorno_r4 import NoWake, split, warm_block
from seleccion_r4 import anchor_roster
from simular_arena import run_block
from vidas_r4 import metrics, pack, simulate


def test_shared_populations_and_rate_only():
    populations = [initial(0, method) for method in METHODS]
    for method in populations[:4]:
        assert [g.genome_hash for g in method] == [g.genome_hash for g in populations[0]]
    assert [g.values[RATE] for g in populations[0]] == [g.values[RATE] for g in populations[-1]]
    assert all(g.values[MARGIN] == 0 for g in populations[-1])
    assert len({tuple(g.genome_hash for g in initial(r, "curva")) for r in range(LINES)}) == LINES


def test_selection_separates_objectives_without_outcomes_for_rate_and_drift():
    genomes = initial(2, "curva")
    scores = np.zeros((SIZE, len(FIELDS)))
    scores[:, :2] = np.column_stack([np.arange(SIZE), np.arange(SIZE)[::-1]])
    scores[:, 2] = 50
    scores[-1, 2] = 39
    assert select("curva", scores, genomes, 2, 0)[0][:2] == [6, 5]
    assert select("terminal", scores, genomes, 2, 0)[0][:2] == [0, 1]
    for method in ("por_tasa", "deriva"):
        assert select(method, scores, genomes, 2, 0) == select(method, -scores, genomes, 2, 0)
    ids = select("por_tasa", scores, genomes, 2, 0)[0]
    assert [genomes[j].values[RATE] for j in ids] == sorted(g.values[RATE] for g in genomes)


def test_terminal_matched_requires_reversal_and_eligibility():
    s = np.zeros((SIZE, len(FIELDS)))
    s[:2, :3] = [[55, 60, 40], [53, 62, 40]]
    assert matched_pair(s, 0) == [0, 1]
    for t in (60, 63):
        s[1, 1] = t
        assert matched_pair(s, 0) is None
    s[1, :3] = [53, 62, 39]
    assert matched_pair(s, 0) is None


def test_native_archive_checkpoint_and_frozen_access():
    records = load_json(PREV/"artifacts/mecanismos.json")["margin"]["states"]
    sample = next(s for s in records if s["source"] == "arena_R2" and s["path"].endswith("b2.json.gz"))
    cp = read_group(PREV.parent/sample["path"])["rows"][-2]["checkpoint"]
    group = split(cp)
    assert len({digest(ch.snapshot()) for ch in group}) == 1
    normal, strict, off, copy = group
    before = digest(off.sealed())
    assert normal.rules.margin == off.rules.margin == 1 and strict.rules.margin == 20
    wakes = 0
    for row in sample["observations"]:
        op, edge = off.decision(tuple(row["cue"]))
        native, same = normal.decision(tuple(row["cue"]))
        wakes += native.kind == "reactivar"
        assert op.kind != "reactivar" and same == edge
    assert wakes and digest(off.sealed()) == before
    assert digest(NoWake.rehydrate(off.sealed()).snapshot()) == digest(normal.snapshot())


def test_paired_rng_namespaces_and_orders():
    stage = ("seleccion_g0", "seleccion_g1", *PANELS)
    used = set()
    for label in stage:
        cells = [c for r in range(LINES) for c in worlds(label, r)]
        names = {c.space("mapa", 0) for c in cells}
        assert len(names) == len(cells)//2 and names.isdisjoint(used)
        assert all(c.tasks()[0] == c.order for c in cells)
        used.update(names)
    for label in ARCH:
        cells = [screen_world(label, i) for i in range(256)]
        assert {c.space("mapa", 0) for c in cells}.isdisjoint(used)
        used.update(c.space("mapa", 0) for c in cells)
        assert len({(c.tasks()[0], c.tasks()[3]) for c in cells}) == 4


def test_exogenous_keys_include_both_seats_and_uncharged_prefix_has_no_exams():
    from auditoria_r4 import used_tickets
    c = screen_world("prueba_direcciones", 3)
    prefix = used_tickets(c, 3, ())
    branched = used_tickets(c, 5, (3,4))
    assert len(prefix) == 1441 and prefix < branched and len(branched) == 5601


def test_rehydrate_transmitted_identity_and_sham():
    roster = anchor_roster(0)
    unique, index = pack(roster + [("alias", initial(0, "curva")[next(i for i,g in enumerate(initial(0,"curva")) if g.values[RATE]==0)], True)])
    assert len(unique) == 5 and index["ref/copia"] != index["ref/fundador"] == index["alias"]
    a = nacer(unique[index["ref/fundador"]][0], 8)
    clone = mature_as(a.sealed(), roster[-1][1])
    assert digest(a.snapshot()) == digest(clone.snapshot()) and clone.genome.genome_id != a.genome.genome_id
    with pytest.raises(ValueError):
        mature_as(a.sealed(), roster[0][1])


def test_screening_does_not_change_first_training_block():
    c = screen_world("prueba_prefijo", 3)
    g = base(c.run)
    screened = warm_block(c, 0, nacer(g, c.birth()))
    native = run_block(c, 0, [nacer(g, c.birth())], [True])["rows"][0]
    assert native["end"] == screened["end"] and native["practice"] == screened["practice"]
    assert sum(screened["history"].values()) == 96


def test_checkpoint_conserva_la_politica_de_retorno():
    sample = next(s for s in load_json(PREV/"artifacts/mecanismos.json")["margin"]["states"]
                  if s["source"] == "arena_R2" and s["path"].endswith("b2.json.gz"))
    cp = read_group(PREV.parent/sample["path"])["rows"][-2]["checkpoint"]
    c = screen_world("prueba_continuidad_archivo", 0)
    group = split(cp)
    first = run_block(c, 3, group, [True]*4)
    restored = [(NoWake if i == 2 else Child).rehydrate(r["checkpoint"]) for i,r in enumerate(first["rows"])]
    continuous = run_block(c, 4, group, [True]*4)
    resumed = run_block(c, 4, restored, [True]*4)
    assert digest(continuous) == digest(resumed) and resumed["rows"][2]["events"].get("reactivar", 0) == 0


def test_equal_weight_for_panels_and_missing_strata():
    a, b = [1., 1.], [3., 3., 3., 3.]
    assert equal_panels([a,b], .025) == dict(n=[2,4], mean=2., ci=[2.,2.])
    assert equal_panels([a,[]], .025)["ci"] is None and interval([])["ci"] is None


def test_tiempo_distingue_llegada_en_96_del_censurado():
    from diseno81 import CUTS
    blocks = []
    for i, skill in enumerate((0,1,2,0,1)):
        scores = ([65.]*len(CUTS) if i == 0 else [0.]*(len(CUTS)-2)+[60.,60.] if i == 1 else [0.]*len(CUTS))
        deck = [dict(task=skill, cut=cut, score=v) for cut,v in zip(CUTS,scores,strict=True)]
        if i == 4:
            deck.pop()
            deck.extend(dict(task=k,cut=96,score=0.) for k in range(3))
        blocks.append(dict(task=skill, rows=[dict(exams=[deck,deck])]))
    by_name = dict(zip(FIELDS,metrics(blocks,0),strict=True))
    assert by_name["tiempo"] == pytest.approx((4+96+96)/3)
    assert by_name["alcanza"] == pytest.approx(200/3)


def test_abort_restarts_without_changing_measurements(tmp_path, monkeypatch):
    cell = Arena("prueba_reanudacion", 1, 2, 0, 0, 1)
    monkeypatch.setattr(Arena, "home", lambda self: tmp_path)
    roster = anchor_roster(0)[1:2]
    path = simulate((cell, roster, "prueba"))
    original = sha(path)
    original_block = sha(tmp_path/"b4.json.gz")
    path.unlink()
    (tmp_path/"b4.recibo.json").unlink()
    assert sha(simulate((cell, roster, "prueba"))) == original and sha(tmp_path/"b4.json.gz") == original_block
    from auditoria_r4 import audit_life
    _, costs = audit_life((cell, roster, "prueba", True))
    assert (costs["states"], costs["practice"], costs["exams"]) == (5, 480, 1504)
    with pytest.raises(ValueError, match="cadena"):
        simulate((cell, roster, "otro protocolo"))
