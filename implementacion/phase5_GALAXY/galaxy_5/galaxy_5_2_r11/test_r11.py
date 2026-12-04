import numpy as np
import pytest

from active_r10 import LabelOracle, acquire
from adn_r9 import Observations
from arena_r10 import draw_pool
from arena_r11 import REGIMES, design, environment, rng, roles
from controller import BoundedMenu
from decision_r11 import QuerySession, preview_rows
from organism import Action, Organism
from organism_r10 import ActiveDevelopmentController
from policy_r8 import public_features
from report_r11 import guard
from stop_r11 import StoppingController
from streams import CAL_IDS, EVAL_IDS, FIT_IDS, RULES, stream_hash


@pytest.fixture(scope="module")
def acquisition():
    return ActiveDevelopmentController.load()


def sensory():
    z = np.array([np.linspace(-1.,-.8,48),np.linspace(.8,1.,48)])
    return dict(G=z,S=z)


def example():
    gen = rng("native test")
    x,p = draw_pool(sensory(),"M",gen)
    y = np.where(np.isin(p,[0,2,5,7]),1.,-1.)
    m = Organism(2,"dynamic")
    for i in range(3):
        m.apply(Action("grow",i,0,"park") if i==2 else Action("grow",i),i,i)
        m.live[i] = gen.normal(0,.5,8)
    return m,x,y,(x[:9],y[:9],np.arange(9)%3)


class ConstantModel:
    def __init__(self,gain):
        self.value = gain
    def predict(self,x):
        return np.full(len(x),100*self.value)


@pytest.mark.parametrize("query",["learned","coverage"])
def test_full_acquisition_and_native_action_equal_r10(acquisition,query):
    m,x,y,mem = example()
    old,history = acquisition.propose(m,3,7,mem,x,LabelOracle(y).request,query)
    new = QuerySession(acquisition,m,3,7,mem,x,LabelOracle(y).request,query)
    for k in (8,12,16):
        new.advance(k)
        assert new.support.indices==history.indices[:k]
        assert new.support.labels==history.labels[:k]
    assert new.assess().action==old
    sup = new.support.presented(x)
    actions = [new.actions[i%len(new.actions)] for i in range(4)]
    _,expected,_ = public_features(BoundedMenu(m,actions),Observations(7,sup,mem),3)
    np.testing.assert_array_equal(expected,preview_rows(m,actions,3,7,mem,*sup))


@pytest.mark.parametrize(("g8","g12","expected"),[(0.,0.,8),(.03,0.,12),(.03,.03,16)])
def test_no_suffix_requested_after_stopping(acquisition,g8,g12,expected):
    m,x,y,mem = example()
    start = m.snapshot()
    gate = StoppingController(acquisition,{"trees":{k:dict(kind="trees",model=ConstantModel(v)) for k,v in ((8,g8),(12,g12))}})
    oracle = LabelOracle(y)
    def bounded(ix):
        assert len(oracle.ordered)+len(ix)<=expected
        return oracle.request(ix)
    a = gate.propose(m,3,7,mem,x,bounded,"trees",scale=1.)
    assert len(a.indices)==expected and a.indices==oracle.ordered and m.snapshot()==start
    assert [p["n"] for p in a.trace]==list(range(8,expected+1,4))
    assert a.previews==4*len(a.trace)
    alternate = -y
    alternate[a.indices] = y[a.indices]
    b = gate.propose(m,3,7,mem,x,LabelOracle(alternate).request,"trees",scale=1.)
    assert a==b


@pytest.mark.parametrize("n",[8,12,16])
def test_fixed_budgets_and_checks(acquisition,n):
    m,x,y,mem = example()
    policy = StoppingController(acquisition,{})
    oracle = LabelOracle(y)
    c = policy.propose(m,3,7,mem,x,oracle.request,f"fixed{n}")
    assert len(oracle.ordered)==len(set(oracle.ordered))==n and c.previews==4
    assert c.labels==y[oracle.ordered].tolist()


def test_first_visit_forced_build_requires_no_extra_labels(acquisition):
    _,x,y,_ = example()
    m = Organism(1,"dynamic")
    empty = np.empty((0,8)),np.empty(0),np.empty(0,dtype=int)
    result = StoppingController(acquisition,{}).propose(m,0,0,empty,x,LabelOracle(y).request,"trees",scale=1.)
    assert result.action.op=="grow" and len(result.indices)==8


def test_finite_signed_replies_and_invalid_sizes(acquisition):
    m,x,y,mem = example()
    q = QuerySession(acquisition,m,3,7,mem,x,lambda _:np.zeros(4))
    with pytest.raises(ValueError):
        q.advance(8)
    assert not q.support.indices
    q = QuerySession(acquisition,m,3,7,mem,x,LabelOracle(y).request)
    for n in (4,9,17):
        with pytest.raises(ValueError):
            q.advance(n)


def test_real_prefixes_are_balanced_halves(acquisition):
    m,x,y,mem = example()
    q = QuerySession(acquisition,m,3,7,mem,x,LabelOracle(y).request)
    q.advance(8)
    px,py = q.support.presented(x)
    action = q.actions[0]
    observed = preview_rows(m,[action],3,7,mem,px,py)
    clone = m.clone()
    clone.apply(action,7,3)
    clone.update(7,px[:4],py[:4],*mem)
    predicted = clone.predict(7,px[4:])
    assert observed[0,3]==np.mean((predicted>0)==(py[4:]>0))


def test_streams_and_partitions():
    assert not set(FIT_IDS+CAL_IDS)&set(EVAL_IDS) and not set(FIT_IDS)&set(CAL_IDS)
    rid = EVAL_IDS[0]
    banks = {key:sensory() for key in roles("AB",("pool","current","extra"))}
    e = {r:environment(rid,1,"EVAL",r,banks) for r in REGIMES}
    assert stream_hash([v.stream for v in e["main"]])==stream_hash([v.stream for v in e["biased"]])
    assert stream_hash([v.stream for v in e["main"]])!=stream_hash([v.stream for v in e["replica"]])
    for reg in REGIMES:
        seq,s,ids = design(rid,1,"EVAL",reg)
        seen,latent=set(),set()
        aliases=0
        for t in seq:
            aliases += int(t not in seen and ids[t] in latent)
            seen.add(t)
            latent.add(ids[t])
        assert aliases==2 and len(latent)==4 and len(seq)==12
        if reg=="two_six":
            assert all(rule.sum() in (2,6) for _,rule in s.values())
    for split in ("TRAIN","CAL"):
        with pytest.raises(ValueError):
            design(rid,0,split,"near")


def test_noninferiority_uses_the_correct_interval_end():
    d = dict(transfer={"ci":[-.019,.06]},retention={"ci":[-.021,.02]},
             acquire={"ci":[0.,.02]},avoidable={"ci":[-.03,.021]})
    assert guard(d)==dict(transfer=True,retention=False,acquisition=True,avoidable=False)
