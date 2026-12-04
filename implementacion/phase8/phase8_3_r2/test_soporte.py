import numpy as np
import pytest
from banks80 import view
from base72 import digest
from cues_r3 import context, practice_input
from design_short import ALPHAS, ARMS, CUTS, World, adult_twins, express, inherit
from ensayo import choose as prior_choose
from juegos import choose, cue_for, examine, interactions, support
from stats_short import read_values
from vida81 import exam, train_arrows
from vidas import simulate
from vidas_r4 import checkpoint


def test_short_rule_and_shared_prefix():
    base = np.zeros((2, 8))
    base[1, :2] = (1, 2)
    assert choose(base[:, :2]) == .5
    for suffix in (-10, 0, 10):
        base[1, 2:] = suffix
        assert choose(base) == prior_choose(base)
        assert choose(base[:, :2]) == .5
    assert choose([[4, 5], [5, 4]]) == 0
    assert choose([[4, 5], [6, 7]]) == 1
    for invalid in (np.zeros((2, 4)), [[0, np.nan], [0, 0]]):
        with pytest.raises(ValueError):
            choose(invalid)
    g, _, packet = inherit(1, 'reciente', 0)
    w = World(37, 0, 3, 'dos')
    obs = support(w, g, packet)
    assert obs['short'] == choose(np.array(obs['scores'])[:, :2])
    assert obs['long'] == prior_choose(obs['scores'])


def test_partial_rules_balance_and_reward():
    for task, count in [('una', 1), ('dos', 2)]:
        worlds = [World(39, 0, rep, task) for rep in range(4)]
        labels = np.array([w.labels() for w in worlds])
        fixed = labels == np.arange(4)
        assert (fixed.sum(0) == count).all() and (fixed.sum(1) == count).all()
        assert (np.sort(labels, axis=1) == np.arange(4)).all()
        g, _, packet = inherit(2, 'fijo', 1)
        for w in worlds:
            c = express(g, w.birth(), packet, .5)
            for block in (0, 7):
                cue = cue_for(w, 3, bool(block))
                tr, = interactions(w, 3, [view(c, cue)], cue, bool(block))
                glyphs, _, rival = practice_input(w.address(), w.pod, 0, block, 3)
                correct = (tr['action'] == np.asarray(w.labels())[glyphs]).astype(int)
                np.testing.assert_array_equal(tr['reward'], correct - (rival < .55).astype(int))


def test_exam_and_online_update_match_native_game_with_identical_truth(monkeypatch):
    w = World(38, 0, 2, 'una')
    monkeypatch.setattr(World, 'labels', lambda w: tuple(context(w.address(), w.pod)[2][w.rule]))
    g, _, packet = inherit(1, 'por_tasa', 1)
    group = [express(g, w.birth(), packet, a) for a in ALPHAS]
    for time in (0, 4, 16, 96):
        native = exam(w.glyph(), 'clara', 0, time, w.rule, group)
        for got, ref in zip(examine(w, time, group), native, strict=True):
            assert got == {key: ref[key] for key in got}
    cue = cue_for(w, 4)
    models = [view(c, cue) for c in group]
    for got, ref in zip(interactions(w, 4, models, cue),
                        train_arrows(w.glyph(), 0, 4, w.rule, cue, models), strict=True):
        assert got.keys() == ref.keys()
        for key in ref:
            np.testing.assert_array_equal(got[key], ref[key])


def test_area_prices_each_support_game_and_separates_effects():
    raw = dict(records=[[dict(score=x) for x in (0, 50, 100)*3] for _ in CUTS])
    vals, adults = read_values(raw, (1., 0.))
    assert adults == []
    vals = dict(zip(ARMS, vals, strict=True))
    assert vals['corto'][0] == (4*50 + 92*100)/96
    assert vals['espera'][0] == (16*50 + 80*100)/96
    assert vals['largo'][0] == 16*50/96
    assert vals['corto'][3] == 100 and vals['espera'][3] == 50
    assert vals['corto'][0]-vals['largo'][0] == pytest.approx(
        (vals['corto'][0]-vals['espera'][0])+(vals['espera'][0]-vals['largo'][0]))


def test_adult_education_and_routes_hold_start_and_age_fixed():
    w = World(40, 1, 0, 'rotadas')
    g, parent, packet = inherit(2, 'reciente', 0)
    origin = digest(parent)
    group, changed = adult_twins(w, g, parent, packet)
    assert digest(group[0].sealed()) == digest(group[2].sealed())
    assert digest(group[1].sealed()) == digest(group[3].sealed())
    for a, b in zip(group[0].member.body.heads, group[1].member.body.heads, strict=True):
        assert a.routes.keys() == b.routes.keys() and len(set(b.routes.values())) == 1
        assert a.live.keys() == b.live.keys() and a.cold.keys() == b.cold.keys()
    raw = simulate(w, g, parent, packet)
    assert digest(parent) == origin and raw['changed'] == changed
    assert all(readout == raw['records'][0][2] for readout in raw['records'][0][9:])
    assert [s['phenotype']['member']['age'] for s in raw['end']] == [96]*3+[92]*3+[80]*3+[576]*4
    assert [event['revisiones'] for event in raw['events']] == [1]*9+[6, 6, 1, 1]


def test_checkpoints_survive_restart_and_recover_orphan(tmp_path):
    w = World(41, 0, 3, 'dos')
    g, parent, packet = inherit(2, 'por_tasa', 0)
    def run():
        return simulate(w, g, parent, packet)
    first, signature = checkpoint(tmp_path, 'vida', 'prueba', None, run)
    def forbid():
        pytest.fail('se repitió una vida con recibo válido')
    cached, same = checkpoint(tmp_path, 'vida', 'prueba', None, forbid)
    assert same == signature and digest(first) == digest(cached)
    (tmp_path/'vida.recibo.json').unlink()
    replay, same = checkpoint(tmp_path, 'vida', 'prueba', None, run)
    assert same == signature and digest(first) == digest(replay)
    with pytest.raises(ValueError, match='recibo'):
        checkpoint(tmp_path, 'vida', 'otro contrato', None, forbid)
