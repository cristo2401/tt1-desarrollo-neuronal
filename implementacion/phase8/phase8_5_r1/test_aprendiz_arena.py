"""Continúa un hijo de la arena desde disco y contrasta su vida con R1."""
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from aprendiz_arena import AprendizArena
from base72 import load_json, save_json
from design_r2 import read_group
from estudio import BLOCK, ORDER, Relay, TypedGenome, key
from neurodev_galaxy2.contracts import canonical_sha256

ART = Path(__file__).resolve().parent / "artifacts"


def replay(p, side, variant, destination):
    world = read_group(ART / "mundos" / f"l{p:02}-{side}.json.gz")[variant]
    saved = world["arms"]["atribucion"]
    salt = load_json(ART / "reserva.json")["salt"]
    genome = TypedGenome.from_dict(saved["terminal"]["germ"])
    birth = key("vida", p, side, variant)
    sampler = key(salt, "patrones", p, side, variant, "atribucion")
    world_seed = key(salt, "mundo", p, side, variant)
    arena = Relay(world_seed, variant)
    stream = np.random.default_rng(key(salt, "practica", p, side, variant))
    learner = AprendizArena(genome, birth, sampler)

    cuts = {0, 97, len(ORDER) * BLOCK}
    for op in ("atenua", "borra"):
        ages = [e["age"] for e in saved["events"] if e["ops"][0][0] == op]
        if ages:
            cuts.add(ages[0])
    operations = []
    exams = [arena.scores(learner)]
    for age in range(len(ORDER) * BLOCK + 1):
        if age in cuts:
            snapshot = learner.state()
            save_json(destination, {"organismo": snapshot, "stream": stream.bit_generator.state,
                                    "mundo": world_seed, "variante": variant})
            ckpt = load_json(destination)
            was_pending = dict(learner.pending)
            learner = AprendizArena.restore(ckpt["organismo"])
            arena = Relay(ckpt["mundo"], ckpt["variante"])
            stream = np.random.default_rng(0)
            stream.bit_generator.state = ckpt["stream"]
            assert learner.m.age == age and learner.pending == was_pending
            assert canonical_sha256(learner.state()) == canonical_sha256(snapshot)
        if age == len(ORDER) * BLOCK:
            break
        task = ORDER[age // BLOCK]
        draw = arena.draw(stream, task)
        learner.begin(draw[0])
        trace = arena.practice(learner, task, draw)
        if (age // BLOCK) % 2:
            # Ruta de actualización habitual, con consulta repetida de eventos.
            assert learner.update(trace) is None
            growth = learner.review(trace)
            assert learner.review(trace) == growth
            prune = learner.ultima_poda
        else:
            growth, prune = learner.practicar(trace)
        if growth:
            operations.append((age+1, [list(action) for action in growth], None))
        if prune:
            operations.append((age+1, [list(prune[:3])], prune[3]))
        if (age+1) % 4 == 0:
            exams.append(arena.scores(learner))
    np.testing.assert_array_equal(exams, saved["exams"])
    assert operations == [(e["age"], e["ops"], e.get("estimate")) for e in saved["events"]]
    terminal = learner.state()
    pruning = terminal.pop("poda")
    assert canonical_sha256(terminal) == canonical_sha256(saved["terminal"])
    assert pruning["pendientes"] == saved["extra"]["pending"]
    assert pruning["borrados"] == saved["extra"]["erased"]
    assert pruning["vetos"] == saved["extra"]["veto"]
    assert {k:len(v) for k,v in pruning["recuerdos"].items()} == saved["extra"]["memory"]
    return len(cuts), len(exams), len(operations)


@pytest.mark.parametrize("p,side,variant", list(product(range(16), (0, 1), (0, 1))))
def test_continuidad_del_expediente(tmp_path, p, side, variant):
    replay(p, side, variant, tmp_path / "partida.json")


def test_instantanea_independiente_y_fallo_explicito():
    from birth80 import genome_for

    life = AprendizArena(genome_for("fundador"), 17)
    original = life.state()
    twin = AprendizArena.restore(original)
    original["last_use"]["0"] = 13
    assert life.last_use[0] == twin.last_use[0] == 0

    old = deepcopy(original)
    del old["poda"]
    with pytest.raises(ValueError, match="checkpoint con el estado de poda"):
        AprendizArena.restore(old)
    original["last_use"]["0"] = 0
    original["poda"]["pendientes"]["0"] = 99
    with pytest.raises(ValueError, match="inconsistente"):
        AprendizArena.restore(original)
