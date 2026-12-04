"""Escenarios con prefijos comunes y testigo de una vida interrumpida."""
from hashlib import sha256
from pathlib import Path

import numpy as np
from aprendiz_arena import AprendizArena
from base72 import load_json, save_json
from desarrollo85 import Life
from design_r3 import seed
from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_phase4.genome.representation import TypedGenome
from patrones import Patterns
from relevo85 import BLOCK, Relay

ARMS = ("atribucion", "conservar", "rama", "pareado")
GAPS = (48, 240, 720)
EXIT = 3 * BLOCK
OUT = Path(__file__).resolve().parent / "artifacts"


def address(salt, world, name):
    return seed("TT1/8.5-R2", salt, world, name)


def scenario(world, salt):
    layout = address(salt, world, "mundo")
    arena = Relay(layout, world[2])
    streams = [np.random.default_rng(address(salt, world, channel)) for channel in ("practica", "regreso")]
    return arena, streams


def schedule(age, gap):
    if age < EXIT:
        return (0, 1, 0)[age // BLOCK], 0
    if age < EXIT + gap:
        return 1 + ((age - EXIT) // BLOCK) % 2, 0
    return 0, 1


def tape(previous, trace):
    # Un byte por acción y recompensa. Longitud y tipo fijos para todas las partidas.
    moves = np.column_stack((trace["action"], trace["reward"])).astype(np.int8)
    return sha256(previous + moves.tobytes()).digest()


def born(arm, gene, birth, sampler):
    if arm == "atribucion":
        return AprendizArena(gene, birth, sampler)
    if arm == "pareado":
        return Patterns(gene, birth, arm, sampler)
    return Life(gene, "sin_poda" if arm == "conservar" else "mutante", birth)


def play(life, arm, arena, task, draw, leader=None):
    life.begin(draw[0])
    trace = arena.practice(life, task, draw)
    if arm == "atribucion":
        growth, prune = life.practicar(trace)
    else:
        if arm == "pareado":
            life.observe_trace(trace)
        life.update(trace)
        growth = life.review(trace)
        prune = life.matched(leader) if arm == "pareado" else None
        if prune is not None:
            life.intervene(prune)
    return trace, growth, prune


def record_events(age, growth, prune):
    events = [[age, *op] for op in growth]
    if prune:
        op, src, feature, estimate = prune
        events.append([age, op, src, feature, estimate])
    return events


def world_id(world):
    return "l%02d-s%d-v%d" % tuple(world)


def witness_path(world):
    return OUT / "testigos" / (world_id(world) + ".json")


def run_life(world, salt, gene, gap, witness=None, stamp=""):
    arena, streams = scenario(world, salt)
    birth = address(salt, world, "nacimiento")
    lives = {a:born(a, gene, birth, address(salt, world, a)) for a in ARMS}
    records = {a:dict(exams=[arena.scores(c)], events=[], logical_sum=0, allocated_sum=0, prefix={})
               for a,c in lives.items()}
    tapes = dict.fromkeys(ARMS, bytes(32))
    cut = None
    for age in range(1, EXIT + gap + BLOCK + 1):
        task, stream = schedule(age-1, gap)
        draw = arena.draw(streams[stream], task)
        leader = None
        for arm, life in lives.items():
            tr, growth, prune = play(life, arm, arena, task, draw, leader)
            if arm == "atribucion":
                leader = prune
            rec = records[arm]
            rec["events"].extend(record_events(age, growth, prune))
            tapes[arm] = tape(tapes[arm], tr)
            allocated = life.geometry()["total"]
            rec["allocated_sum"] += allocated
            rec["logical_sum"] += allocated - (life.erased_count() if isinstance(life, Patterns) else 0)
            if age % 4 == 0:
                rec["exams"].append(arena.scores(life))
            if age in (EXIT, EXIT+48, EXIT+240, EXIT+720) and age <= EXIT+gap:
                rec["prefix"][str(age)] = tapes[arm].hex()
        if witness is not None and cut is None and ((leader and leader[0] == "atenua") or age == EXIT+gap):
            cut = dict(age=age, pending=bool(lives["atribucion"].pending))
            save_json(witness, dict(stamp=stamp, world=list(world), gap=gap, layout=address(salt, world, "mundo"),
                                    cut=cut, state=lives["atribucion"].state(), tape=tapes["atribucion"].hex(),
                                    streams=[s.bit_generator.state for s in streams]))
    for arm, life in lives.items():
        records[arm]["tape"] = tapes[arm].hex()
        assert life.m.age == EXIT+gap+BLOCK
    records["atribucion"]["terminal"] = canonical_sha256(lives["atribucion"].state())
    return dict(gap=gap, arms=records, cut=cut)


def resume(world, path, reference, stamp, *, verify_terminal=None):
    check = load_json(path)
    assert check["world"] == list(world) and check["stamp"] == stamp
    gap = check["gap"]
    assert gap == max(GAPS) and check["cut"] == reference["cut"]
    cut = check["cut"]["age"]
    life = AprendizArena.restore(check["state"])
    assert life.m.age == cut and bool(life.pending) == check["cut"]["pending"]
    arena = Relay(check["layout"], world[2])
    streams = [np.random.default_rng() for _ in range(2)]
    for rng, state in zip(streams, check["streams"], strict=True):
        rng.bit_generator.state = state
    val = bytes.fromhex(check["tape"])
    ref = reference["arms"]["atribucion"]
    events = []
    exams = 0
    for i in range(cut, EXIT+gap+BLOCK):
        task, idx = schedule(i, gap)
        draw = arena.draw(streams[idx], task)
        tr, growth, prune = play(life, "atribucion", arena, task, draw)
        val = tape(val, tr)
        events.extend(record_events(i+1, growth, prune))
        if (i+1) % 4 == 0:
            scores, expected = arena.scores(life), ref["exams"][(i+1)//4]
            if verify_terminal is None:
                np.testing.assert_array_equal(scores, expected)
            else:
                np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-9)
            exams += 1
    historical_events = [e for e in ref["events"] if e[0] > cut]
    assert val.hex() == ref["tape"]
    if verify_terminal is None:
        assert events == historical_events and canonical_sha256(life.state()) == ref["terminal"]
    else:
        # Verify every event and the entire terminal checkpoint with the public portability policy.
        verify_terminal(life.state(), events, historical_events)
    return dict(world=list(world), age=cut, pending=check["cut"]["pending"], decisions=len(events),
                exams=exams, episodes=life.m.age-cut)
