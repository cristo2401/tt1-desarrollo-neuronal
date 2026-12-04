from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
import pytest

from access_r4 import Cards, visible_cue
from audit80 import historical_parity
from banks80 import DEVELOPMENT, arrow_game, grid_game, grid_inputs, preview, view
from base72 import digest
from birth80 import ARMS, MARGIN, RATE, PublicCards, Child, decode, descendiente, genome_for, nacer
from cues_r3 import context
from arena72 import referee


def test_single_locus_and_pedigree():
    f, s, m, frozen = [genome_for(a) for a in ARMS]
    assert f == frozen
    for child, locus in ((s, RATE), (m, MARGIN)):
        assert [j for j, (a, b) in enumerate(zip(child.values, f.values)) if a != b] == [locus]
        assert child.parent_ids == (f.genome_id,)
        assert child.genome_hash != f.genome_hash
    assert decode(s).rate == .45 and decode(s).margin == 1
    assert decode(m).rate == .9 and decode(m).margin == 20
    assert decode(f).rate == .9 and decode(f).margin == 1
    invalid = list(f.values)
    invalid[0] = 1.
    with pytest.raises(ValueError):
        nacer(replace(f, values=tuple(invalid)), 1)
    with pytest.raises(ValueError):
        nacer(replace(f, schema_version="2"), 1)
    invalid = list(f.values)
    invalid[MARGIN] = 1.5
    with pytest.raises(ValueError):
        nacer(replace(f, values=tuple(invalid)), 1)


@pytest.mark.parametrize("arm", ARMS)
def test_restore_open_episode_and_gene_integrity(arm):
    child = nacer(genome_for(arm), 203)
    cue, x, _ = context(DEVELOPMENT, 0)
    assert child.begin(x[0, 1]) is not None
    assert child.begin(x[0, 3]) is None
    with pytest.raises(ValueError):
        child.begin(x[1, 0])
    state = json.loads(json.dumps(child.sealed()))
    twin = Child.rehydrate(state)
    assert twin.member.rate == child.member.rate
    ts = arrow_game(DEVELOPMENT, 0, 0, 1, 0, [view(child, cue[0]), view(twin, cue[0])])
    with pytest.raises(ValueError):
        twin.finish(dict(ts[1], signature=cue[1]))
    for a, tr in zip((child, twin), ts, strict=True):
        a.finish(tr)
    assert digest(child.sealed()) == digest(twin.sealed())
    assert child.member.age == 1 and len(child.member.window) == 1
    bad = deepcopy(state)
    bad["expressed"]["rate"] *= 2
    with pytest.raises(ValueError):
        Child.rehydrate(bad)
    bad = deepcopy(state)
    bad["genome"]["values"][RATE] += .125
    with pytest.raises(ValueError):
        Child.rehydrate(bad)


def test_cards_and_historical_public_encoding():
    c = nacer(genome_for("fundador"), 197)
    reference = Cards()
    sig, x, _ = context(DEVELOPMENT, 0)
    for i, task in enumerate((0, 1, 2, 1, 0, 2)):
        s = visible_cue(x[task, i % 4])
        c.begin_cue(s)
        tr = arrow_game(DEVELOPMENT, 0, 0, i, task, [view(c, sig[task])])[0]
        reference.learn(c.member, tr)
        c.finish(tr)
        assert digest(c.cards.snapshot()) == digest(reference.snapshot())


def test_exam_is_readonly_and_arena_has_public_only_routing():
    child = nacer(genome_for("tasa"), 2)
    batch, cues = grid_inputs(DEVELOPMENT, 0, 0, 0, 0)
    field_cue = cues[0]
    before = digest(child.sealed())
    models = [preview(child, field_cue), preview(child, None)]
    traces, margins, tape = grid_game(batch[0], field_cue, 0, models)
    np.testing.assert_array_equal(tape[0], tape[1])
    np.testing.assert_array_equal(margins, referee(tape, [batch[0]]*2))
    assert np.all(traces[0]["tag"] == traces[0]["tag"][0])
    assert np.array_equal(traces[0]["signature"], field_cue)
    assert digest(child.sealed()) == before


def test_offspring_separates_birth_rng_and_somatic_history():
    parent = nacer(genome_for("tasa"), 50)
    former = descendiente(parent, 303)
    cue = context(DEVELOPMENT, 0)[0][1]
    for e in range(6):
        parent.begin_cue(cue)
        parent.finish(arrow_game(DEVELOPMENT, 0, 0, e, 1, [view(parent, cue)])[0])
    again = descendiente(parent, 303)
    different = descendiente(parent, 304)
    assert former.genome.genome_hash == again.genome.genome_hash == different.genome.genome_hash
    assert digest(former.sealed()) == digest(again.sealed())
    for e in range(5):
        for c in (again, different):
            c.begin_cue(cue)
            c.finish(arrow_game(DEVELOPMENT, 0, 0, e, 1, [view(c, cue)])[0])
    assert digest(again.member.memory) != digest(different.member.memory)


def test_parity_against_sealed_r4():
    assert len(historical_parity()) == 10


def test_registry_compares_the_public_serialization(tmp_path, monkeypatch):
    import pilot80
    monkeypatch.setattr(pilot80, "OUT", tmp_path)
    assert pilot80.register() == pilot80.register()


def test_tampered_block_is_rejected(tmp_path):
    from base72 import save_json, sha
    from pilot80 import validated
    path = tmp_path/"bloque.gz"
    path.write_bytes(b"primero")
    receipt = tmp_path/"bloque.json"
    save_json(receipt, dict(parent=None, registry="contrato", sha256=sha(path)))
    assert validated(path, receipt, None, "contrato")["sha256"] == sha(path)
    with pytest.raises(ValueError):
        validated(path, receipt, "otro", "contrato")
    path.write_bytes(b"distinto")
    with pytest.raises(ValueError):
        validated(path, receipt, None, "contrato")
