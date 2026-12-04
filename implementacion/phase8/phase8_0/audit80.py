"""Pruebas independientes de nacimiento, reanudación, paridad y legibilidad causal."""
import argparse
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import json
import platform
import subprocess
import time

import numpy as np

from access_r4 import features, options, serving
from arena70 import Arena, Layout
from arena72 import Neural, field, play, referee, ticket
from banks80 import (BANKS, DEVELOPMENT, PILOT, arrow_game, array_hash, grid_inputs,
                     preview, program, survey_on, view)
from base72 import digest, load_json, save_json, sha
from birth80 import ARMS, MARGIN, OUT, RATE, Child, PublicCards, decode, descendiente, genome_for, nacer
from cues_r3 import context, practice_input, profile, train_matches
from design_r2 import read_group
from design_r3 import HORIZON, TASKS, seed
from design_r4 import blockfile, receipt, world
from escala80 import commit_scale, run_scale
from pilot80 import folder, initial, paths, register, simulate_block, validated
from player_r2 import Member
from policy_r4 import forest, ranked_choice
from world71 import view_seats


def historical_parity():
    split, unit = "victimas_principal", 0
    panel = world(split)
    keys = [(unit, 2, "responde", j) for j in (0, 1)]
    children = [nacer(genome_for("fundador"), seed(panel, unit, j, "nacer")) for j in (0, 1)]
    ctx = context(panel, unit)
    results = []
    for b, task in enumerate(program(panel, unit)):
        for e in range(HORIZON):
            for j, child in enumerate(children):
                a = practice_input(panel, unit, j, b, e)[0]
                child.begin(ctx[1][task, a[0]])
            views = [profile(c.member, ctx) for c in children]
            if e % 8 == 0:
                peers = views[::-1]
            for c, tr in zip(children, train_matches(panel, keys, views, peers, b, e, [task]*2), strict=True):
                c.finish(tr)
        path = blockfile(split, unit, b)
        cert = load_json(receipt(path))
        assert sha(path) == cert["sha256"]
        snap = read_group(path)
        for key, child in zip(keys, children, strict=True):
            r = next(r for r in snap["rows"] if r["key"] == list(key))
            candidate = digest([child.member.snapshot(), child.cards.snapshot()])
            assert r["end"] == candidate == digest([r["member"], r["cards"]])
            assert child.pending is None
            results.append(dict(block=b+1, member=key[-1], age=child.member.age, sha=candidate,
                                historical_file_sha=cert["sha256"]))
        children = [Child.rehydrate(c.sealed()) for c in children]
    return results


def reset_and_rate():
    parents = [Child.rehydrate(read_group(paths(folder(DEVELOPMENT, bank, 0), 4)[0])["rows"][0]["checkpoint"])
               for bank in BANKS]
    assert all(p.member.age == 480 and p.member.seen and p.cards.rows and p.member.memory for p in parents)
    assert digest(parents[0].member.snapshot()["body"]) != digest(parents[1].member.snapshot()["body"])
    assert parents[0].member.body.heads[0].cold
    birth_seed = seed(DEVELOPMENT, "intercambio-de-padres")
    kids = [descendiente(p, birth_seed) for p in parents]
    fresh = nacer(genome_for("fundador"), birth_seed)
    natal = digest(fresh.snapshot())
    for c in kids:
        m = c.member
        assert digest(c.snapshot()) == natal and m.age == m.seen == 0
        assert m.router.snapshot() == {} and not m.memory and not m.window and m.anchor_inputs.shape == (0, 6)
        assert np.array_equal(m.guard, np.eye(16)) and m.guard_source == m.tag == 0
        assert not m.base.any() and not m.reference.any() and m.new_source == m.born_at == -1
        assert c.pending is None and not c.cards.rows and c.cards.last is None
        for h in m.body.heads:
            assert h.capacity == 2 and set(h.live) == {0} and not h.live[0].any() and not h.common.any()
            assert not h.cold and h.routes == {0: 0}
    # La procedencia se conserva fuera del fenotipo y la semilla posterior cambia el reservorio.
    kids += [Child.rehydrate(nacer(genome_for(a), birth_seed).sealed()) for a in ("tasa", "margen")]
    cue = context(DEVELOPMENT, 0)[0][0]
    for c in kids:
        c.begin_cue(cue)
    traces = arrow_game(DEVELOPMENT, 0, 0, 0, 0, [view(c, cue) for c in kids])
    for tr in traces[1:]:
        for k in ("p", "tag", "action", "reward"):
            np.testing.assert_array_equal(traces[0][k], tr[k])
    for c, tr in zip(kids, traces, strict=True):
        c.finish(tr)
    a, b, slow, gated = kids
    assert digest(a.snapshot()) == digest(b.snapshot()) == digest(gated.snapshot())
    def weight_vector(c):
        return np.concatenate([v for h in c.member.body.heads for v in (h.common, h.live[0])])
    native, slower = weight_vector(a), weight_vector(slow)
    assert np.linalg.norm(native) > 0
    np.testing.assert_array_equal(slower, .5 * native)
    return dict(parents=[dict(age=p.member.age, experience_sha=digest(p.snapshot()), seen=p.member.seen,
                              live=len(p.member.body.heads[0].live), cold=len(p.member.body.heads[0].cold))
                         for p in parents], natal_sha=natal, first_update_sha=digest(a.snapshot()),
                children_equal=True, action_sha=array_hash(traces[0]["action"]),
                genotype_hash=kids[0].genome.genome_hash,
                rate_locus=RATE, margin_locus=MARGIN, first_update_norm=float(np.linalg.norm(native)),
                slow_update_norm=float(np.linalg.norm(slower)), ratio=float(np.linalg.norm(slower)/np.linalg.norm(native)))


def margin_test():
    cases = []
    witness = None
    for b in range(5):
        checkpoint = read_group(paths(folder(DEVELOPMENT, "flechas", 0), b)[0])["rows"][0]["checkpoint"]
        child = Child.rehydrate(checkpoint)
        if not child.member.body.heads[0].cold:
            continue
        conservative = Child(genome_for("margen"), child.birth_seed, Member.restore(child.member.snapshot()),
                             PublicCards(deepcopy(child.cards.snapshot())))
        seen = 0
        differing = 0
        for i in range(9):
            for j in range(9-i):
                for k in range(9-i-j):
                    cue = (i/8., j/8., k/8., (8-i-j-k)/8.)
                    if cue == child.cards.last:
                        continue
                    old, adv = child.decision(cue)
                    new, val = conservative.decision(cue)
                    assert adv == val
                    menu = options(child.member, cue, "reusar", None)
                    values = forest().predict([features(child.member, child.cards, cue, o, True) for o in menu])
                    original = menu[ranked_choice("selectivo", menu, values, True, "acceso")]
                    assert old.kind == original.kind
                    seen += 1
                    if old != new:
                        differing += 1
                        assert 1 < adv <= 20
                        if witness is None:
                            twins = [Child.rehydrate(c.sealed()) for c in (child, conservative)]
                            before = digest(twins[0].snapshot())
                            assert before == digest(twins[1].snapshot())
                            ops = [t.begin_cue(cue) for t in twins]
                            assert [t["action"][0] for t in ops] == ["reactivar", "reusar"]
                            assert [len(h.cold) for h in twins[0].member.body.heads] == [1, 1]
                            assert twins[0].member.body.heads[0].routes != twins[1].member.body.heads[0].routes
                            witness = dict(block=b+1, cue=cue, advantage=adv, start_sha=before,
                                           actions=[ev["action"] for ev in ops],
                                           bodies=[digest(t.member.snapshot()["body"]) for t in twins])
        cases.append(dict(block=b+1, menus=seen, changed=differing))
    return dict(public_grid=cases, witness=witness)


def hidden_map():
    # Mismo pasado público y terreno distinto fuera de la ventana, y un futuro diferente.
    batch = [ticket(DEVELOPMENT, 0, "prueba-oculta", 0, 0)]
    base = Layout.seeded((batch[0].world,))
    # Banco de prueba controlado. La pared intermedia mantiene las dos ventanas
    # en la banda norte durante los ocho pasos para cualquier acción posible.
    base.walls[:, 4, :] = True
    base.pulses[:, :, 4, :] = False
    base.starts[0] = [[0, 1], [0, 7]]
    other = Layout(base.walls.copy(), base.starts.copy(), base.pulses.copy())
    other.walls[0, 8, 0] = not other.walls[0, 8, 0]
    other.pulses[-1, 0, 8, 8] = not other.pulses[-1, 0, 8, 8]
    def compare(layout):
        return survey_on(Arena(layout), batch, ["patrulla_N"], keep_history=True)
    cue, history = compare(base)
    alt, alternative = compare(other)
    for left, right in zip(history, alternative, strict=True):
        for x, y in zip(left, right, strict=True):
            np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(cue, alt)
    child = Child.rehydrate(read_group(paths(folder(DEVELOPMENT, "flechas", 0), 4)[0])["rows"][0]["checkpoint"])
    before = digest(child.sealed())
    versions = [preview(child, c[0]) for c in (cue, alt)]
    assert digest(versions[0]) == digest(versions[1]) and digest(child.sealed()) == before
    # El mismo controlador vive de verdad en cada mapa. También se compara cada movimiento de ambos.
    players = [Neural([v], np.array([batch[0].actor], dtype=np.uint64)) for v in versions]
    boards = [Arena(layout) for layout in (base, other)]
    tapes = []
    for _ in range(8):
        moves = [player.choose(arena.observe()[0], True) for arena, player in zip(boards, players, strict=True)]
        for x, y in zip(moves[0][1], moves[1][1], strict=True):
            np.testing.assert_array_equal(x, y)
        tapes.append(int(moves[0][0][0]))
        for arena, (a, _) in zip(boards, moves, strict=True):
            arena.step(np.column_stack((a, [1])))
    return dict(public_steps=len(history), hidden_layouts=[digest(x.pack()) for x in (base, other)],
                cue=cue[0].tolist(), route=versions[0]["tags"], actions=tapes, frozen_exam_pure=True)


def final_audit():
    from perfil80 import accelerator, solo
    pre = load_json(OUT / "integridad_previa.json")
    assert len(pre["historical"]) == 10 and pre["birth"]["ratio"] == .5 and pre["margin"]["witness"]
    stamp = register()
    commit_scale()
    counts = dict(blocks=0, checkpoints=0, official_games=0, practice_games=0, survey_steps=0)
    restarts, paired, fingerprints = [], [], {}
    for panel in (DEVELOPMENT, PILOT):
        for bank in BANKS:
            for unit in ([0] if panel == DEVELOPMENT else range(3)):
                home = folder(panel, bank, unit)
                starters = [digest(c.sealed()) for c in initial(panel, unit, bank, ARMS)]
                natal_frozen = starters[-1]
                parent = None
                for b in range(5):
                    path, recpath = paths(home, b)
                    rec = validated(path, recpath, parent, stamp)
                    parent = rec["sha256"]
                    fingerprints[str(path.relative_to(OUT))] = parent
                    s = read_group(path)
                    assert (s["panel"], s["unit"], s["bank"], s["block"]) == (panel, unit, bank, b)
                    assert s["next_practice"] == 96*(b+1) and s["task"] == s["order"][b]
                    assert [r["arm"] for r in s["rows"]] == list(ARMS)
                    for arm, row, old in zip(ARMS, s["rows"], starters, strict=True):
                        c = Child.rehydrate(row["checkpoint"])
                        assert row["start"] == old and row["end"] == digest(c.sealed())
                        assert c.pending is None and c.genome.genome_hash == genome_for(arm).genome_hash
                        assert c.member.age == (0 if arm == "congelado" else 96*(b+1))
                        assert len(row["practice"]) == HORIZON and row["physical"]["active"] == 32
                        assert row["max_stored"] <= 64 and len(c.member.body.heads[0].cold) <= 1
                        if arm == "congelado":
                            assert row["end"] == natal_frozen and not row["events"]
                        for x in row["exams"]:
                            assert x["n"] == 16 and len(x["margins"]) == x["n"]
                            ms = np.array(x["margins"])
                            pts = 100*(ms>0)+50*(ms==0)
                            assert pts.mean() == x["score"]
                            assert [pts[i::2].mean() for i in (0, 1)] == x["seats"]
                            counts["official_games"] += x["n"]
                            if bank == "morpho" and x["mode"] == "sensor":
                                counts["survey_steps"] += 8*x["n"]
                        counts["checkpoints"] += 1
                        counts["practice_games"] += HORIZON
                        if bank == "morpho":
                            counts["survey_steps"] += 8*HORIZON
                    if b == 0:
                        base = s["rows"][0]["exams"][0]
                        if bank == "morpho":
                            for row in s["rows"]:
                                direct = next(x for x in row["exams"] if x["mode"] == "directo")
                                assert all(direct[k] == base[k] for k in ("action_sha","margins","seats","score"))
                        assert all(row["exams"][0] == base for row in s["rows"])
                        assert len({r["practice"][0]["tape"] for r in s["rows"]}) == 1
                        paired.append(dict(panel=panel, bank=bank, unit=unit, first_game=s["rows"][0]["practice"][0]["tape"]))
                    for e in range(HORIZON):
                        assert all(r["practice"][e]["cue"] == s["rows"][0]["practice"][e]["cue"] for r in s["rows"])
                    counts["blocks"] += 1
                    starters = [r["end"] for r in s["rows"]]
                if panel == DEVELOPMENT:
                    # Un bloque completo repetido con corte de energía simulado DESPUÉS de begin y antes de actuar.
                    preblock = read_group(paths(home, 2)[0])
                    children = [Child.rehydrate(r["checkpoint"]) for r in preblock["rows"]]
                    result, _ = simulate_block(panel, unit, bank, 3, children, restore_at=13)
                    reference = read_group(paths(home, 3)[0])
                    assert digest(result) == digest(reference)
                    restarts.append(dict(bank=bank, block=4, open_episode=14, arm_count=len(children),
                                         content_sha=digest(result)))
                elif bank == "flechas":
                    scale = read_group(home / "escala.json.gz")
                    assert scale["registry"] == sha(OUT / "escala_registro.json") and scale["unit"] == unit
                    raw = sum(len(r["exams"]) for b in range(5) for r in read_group(paths(home,b)[0])["rows"])
                    assert len(scale["rows"]) == raw
    prior = OUT.parent / "registro_inicial/artifacts"
    original = [k for k in fingerprints if k.startswith("integridad/")]
    assert all(sha(prior / k) == fingerprints[k] for k in original)
    path = OUT / "auditoria.json"
    cert = dict(verified=True, **counts, chains=fingerprints,
              paired_births=paired, restored_blocks=restarts, same_blocks_after_registry_repair=len(original),
              immutable_receipt=sha(OUT.parents[2] / "phase7/phase7_2/artifacts/reserva_m8.json"))
    if path.exists():
        saved = load_json(path)
        if any(saved.get(k) != v for k, v in cert.items()):
            raise ValueError("la auditoría difiere de la evidencia registrada")
    else:
        cert.update(hardware=accelerator(), solo_lives=solo())
        save_json(path, cert, exclusive=True)
    print("Auditoría completa", counts, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--etapa", choices=("previa", "escala", "cierre", "verificar"), default="cierre")
    args = parser.parse_args()
    if args.etapa == "previa":
        commit_scale()
        pre = dict(historical=historical_parity(), birth=reset_and_rate(), sensor=hidden_map(), margin=margin_test())
        save_json(OUT / "integridad_previa.json", pre)
        print("Controles previos", len(pre["historical"]), bool(pre["margin"]["witness"]), flush=True)
    elif args.etapa == "escala":
        run_scale()
    elif args.etapa == "verificar":
        from report80 import verify_closure
        verify_closure()
    else:
        final_audit()


if __name__ == "__main__":
    main()
