import numpy as np
import pytest

from base61 import BUDGETS
from anatomy53 import CODES
from engram61 import GRID, Writer, encode, decode, quantize, dequantize, arm_menu
from grade61 import balanced_scores
from lesions import excise, read_student
from life53 import Learner, evaluate_weights
from recover61 import implant, run_steps
from refine61 import METHODS, write_packet, read_packet
from stats61 import hit, life_means


def patient(full_replay=True):
    rng = np.random.default_rng(3728)
    m = Learner("paired",2)
    for bit,h in enumerate(m.body.heads):
        h.common = rng.normal(size=8)
        h.live = {1:rng.normal(size=8),2:rng.normal(size=8)}
        h.cold = {3:rng.normal(size=8).tobytes()}
        h.routes = {0:3,1:3,2:1,3:2}
        h.touched = {1:3,2:2,3:4}
        h.serial = 4
    if full_replay:
        m.rows = [(x,np.where(rng.normal(size=2)>0,1.,-1.),0) for x in GRID for _ in range(6)]
    else:
        m.rows = [(GRID[0],np.array([1.,-1.]),2)]*48
    m.total=48
    return m


@pytest.mark.parametrize("budget",BUDGETS)
def test_numeric_payloads(budget):
    rng = np.random.default_rng(budget)
    for w in (np.zeros((2,8)),rng.normal(size=(2,8)),np.full((2,8),-1.)):
        packet = quantize(w,budget)
        assert len(packet) <= budget
        recovered = dequantize(packet,budget)
        assert recovered.shape==(2,8) and np.isfinite(recovered).all()
        if budget==128:
            np.testing.assert_array_equal(recovered,w)


@pytest.mark.parametrize("full_replay",[True,False])
def test_one_serialized_packet_is_sufficient(full_replay):
    m = patient(full_replay)
    writer = Writer.before_lesion(m,3,0,0)
    original = writer.local.copy()
    packets = [(name,limit,*encode(writer,name,limit)) for name,limit in arm_menu()
               if name not in ("replay","replay_fit","scratch")]
    excise(m,3)
    pupil = read_student(m.snapshot())
    for name,limit,raw,used in packets:
        assert 4<=used<=len(raw)==4+limit
        w,mask = decode(raw,pupil)
        assert mask==3 and np.isfinite(w).all()
        if (name,limit)==("direct",128):
            np.testing.assert_array_equal(w,original)
        if (name,limit)==("grid",128):
            np.testing.assert_allclose(w,original,rtol=0,atol=1e-14)
        if not full_replay and name in ("ridge","lstsq","hard"):
            np.testing.assert_array_equal(w,0.)


def test_true_archived_lesion_can_regrow_without_losing_neighbors():
    m=patient()
    expected=[m.readout(t) for t in range(8)]
    w=Writer.before_lesion(m,3,0,0)
    packet=encode(w,"direct",128)[0]
    excise(m,3)
    values,mask=decode(packet,m)
    implant(m,values,0,mask)
    assert m.body.heads[0].routes[0]==4 and 3 not in m.body.heads[0].touched
    assert len(m.body.heads[0].live)==2 and len(m.body.heads[0].cold)==1
    np.testing.assert_array_equal([m.readout(t) for t in range(8)],expected)


@pytest.mark.parametrize("arity",[2,3,4])
def test_class_scores_match_native_including_ties(arity):
    rng=np.random.default_rng(arity)
    w=np.stack([np.zeros((2,8)),np.ones((2,8)),rng.normal(size=(2,8))])
    y=np.arange(8)%arity
    np.testing.assert_allclose(balanced_scores(w,GRID,y,arity),
                               [evaluate_weights(v,GRID,y,arity) for v in w],atol=1e-14)


def test_minibatch_dynamics_match_both_native_heads():
    m=patient()
    w=Writer.before_lesion(m,3,0,0)
    excise(m,3)
    implant(m,w.local,0,3)
    head=m.body.heads[0]
    tag=0
    shared=np.stack([h.common for h in m.body.heads])[None]
    local=np.stack([h.weights(head.routes[tag]) for h in m.body.heads])[None]
    serves=np.array([[head.routes.get(t)==head.routes[tag] for t in range(8)]])
    rest=np.zeros((1,8,2,8))
    for t in (2,3):
        rest[0,t]=np.stack([h.weights(h.routes[t]) for h in m.body.heads])
    rx,ry,tags=map(np.array,zip(*m.rows))
    rng=np.random.default_rng(61)
    x=GRID[rng.integers(8,size=(12,16))]
    y=CODES[3][rng.integers(3,size=(12,16))]
    draw=rng.integers(48,size=(12,8))
    series,_=run_steps((shared,local,rest,serves,np.arange(8)[None]),rx,ry,tags,draw,x,y,None)
    for s,ix in enumerate(draw):
        m.body.update(tag,x[s],y[s],rx[ix],ry[ix],tags[ix],np.eye(16))
        np.testing.assert_allclose(series[0,s+1],m.readout(tag),rtol=0,atol=3e-14)


@pytest.mark.parametrize("method",METHODS[1:])
def test_refinement_spends_exactly_eight_bytes(method):
    m=patient()
    writer=Writer.before_lesion(m,3,0,0)
    packet=write_packet(writer,method)
    excise(m,3)
    decoded,mask=read_packet(packet,m)
    assert len(packet)==12 and mask==3 and decoded.shape==(2,8)
    if method=="fixed1":
        np.testing.assert_allclose(decoded*15,np.rint(decoded*15),atol=1e-14)


def test_recovery_and_censoring_are_distinct_at_last_step():
    curve=np.zeros((3,13));curve[0,0]=.7;curve[1,-1]=.7
    cost,hit_mask=hit(curve,.7)
    np.testing.assert_array_equal(cost,[0,192,192])
    np.testing.assert_array_equal(hit_mask,[True,True,False])
    assert life_means(np.array([0,0,1]),np.array([0,2,4])).mean()==2.5
