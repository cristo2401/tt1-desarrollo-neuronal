import numpy as np
import pytest
from arena70 import Arena, Layout, Observation, FOOD
from learner71 import Life, FourScores, COMPASS, RESERVOIR, discounted, distribution
from world71 import PublicReader, roster, batch, seed, scenarios, view_seats, Opponent
from game71 import play, points
from base71 import digest, save_json, load_json, worker_lock
from lives71 import learn_block
from stats71 import gain
from audits71 import gradients, continuations


def test_minigame_and_trajectory():
    assert gradients()["max_error_minigame"] < 1e-8


def test_public_history_and_occlusion():
    layout=scenarios("test",0,"privado",1)
    a, b=Arena(layout),Arena(Layout.unpack(layout.pack()))
    delta=np.indices((9,9))-a.pos[0,0,:,None,None]
    far=(abs(delta).max(0)>2)&~layout.walls[0]
    cell=tuple(np.argwhere(far)[0])
    b.food[(0,*cell)] ^= True
    aview,bview=a.observe()[0],b.observe()[0]
    ra,rb=PublicReader(1),PublicReader(1)
    assert np.array_equal(ra.read(aview),rb.read(bview))
    manipulated=aview.tiles.copy()
    manipulated[0,1,2] ^= FOOD
    alt=PublicReader(1)
    # A visible resource directly north can change the directional readout.
    empty=aview.tiles.copy() & np.uint8(255-FOOD)
    north=empty.copy()
    north[:,1,2]|=FOOD
    def obs(t): return Observation(t,0,40,np.array([-1]),np.array([0]))
    assert not np.array_equal(alt.read(obs(empty)),PublicReader(1).read(obs(north)))
    assert set(vars(aview))=={"tiles","step","horizon","previous_action","reward"}


def test_frozen_noop_and_return():
    assert continuations()["equal_fields"]
    assert np.array_equal(discounted(np.array([1,0])),[1.,0.])
    assert gain([25.,25.,25.,25.])==0.


def test_choice_probabilities_and_free_scores():
    assert np.allclose(distribution(np.zeros((3,2)),COMPASS),.25)
    assert np.allclose(distribution(np.zeros((5,4)),np.eye(4)).sum(1),1)
    assert np.array_equal(points([-1,0,1]),[0.,50.,100.])


@pytest.mark.parametrize("cap",[1,2])
def test_resident_archive_and_fixed_anatomy(cap):
    model=Life("dinamico",cap,"test-cap","brujula")
    for e in range(12):
        model.update(play(model,"ronda_N","test",cap,"train",1,episode=e))
    before=model.snapshot()
    model.update(play(model,"ronda_S","test",cap,"train",1,episode=12),structure=False)
    assert len(model.memory)==RESERVOIR and model.seen==13*40
    for a,b in zip(model.body.snapshot(),before["body"],strict=True):
        for k in ("routes","cold","serial","touched"):
            assert a[k]==b[k]
        assert set(a["live"])==set(b["live"]) and len(a["live"])<=cap
    clone=Life.restore(model.snapshot())
    clone.body.heads[0].common[0]+=1
    assert not np.array_equal(model.body.heads[0].common,clone.body.heads[0].common)


def test_judge_seats_pair_and_role_balance():
    for panel in ("piloto","principal","replica"):
        roles=[roster(panel,i) for i in range(8)]
        assert len({tuple(r.values()) for r in roles})==8
        assert all(len(set(r.values()))==3 for r in roles)
    a,seats,*keys=batch("test",1,"juez",3)
    assert np.array_equal(seats,[0,1,0,1,0,1])
    assert np.array_equal(a.layout.walls[::2],a.layout.walls[1::2])
    assert len(set(keys[0]))==6 and not set(keys[0])&set(keys[1])
    extra=scenarios("test",1,"otro",2,"pilares")
    assert extra.walls[:,4,[3,5]].all()


def test_reanudacion_y_bloqueo(tmp_path):
    m=Life("dinamico",1,"id")
    kw=("azar","test",0,"educacion",0,4,"full")
    y=learn_block(tmp_path,"uno",Life.restore(m.snapshot()),*kw)
    z=learn_block(tmp_path,"uno",Life.restore(m.snapshot()),*kw)
    assert digest(y.snapshot())==digest(z.snapshot())
    with worker_lock(tmp_path/"l"):
        with pytest.raises(RuntimeError):
            with worker_lock(tmp_path/"l"):
                pass
    path=tmp_path/"bloques/uno.json"
    text=path.read_text().replace('"age":4','"age":5',1)
    path.write_text(text)
    with pytest.raises((ValueError,RuntimeError)):
        load_json(path)


def test_probe_invariance_and_addressed_training():
    m=Life("banco",2,"id","brujula")
    snap=digest(m.snapshot())
    a=play(m,"patrulla_N","test",1,"sonda",16)
    b=play(m,"patrulla_N","test",1,"sonda",8)
    assert np.array_equal(a[:16],b)
    assert digest(m.snapshot())==snap
    assert seed("test",1,"map","sonda",0)!=seed("test",1,"map","enseñanza",0)
