import numpy as np
import pytest

from active_r10 import METHODS, Committee, LabelOracle, acquire, coefficient_bank, observed_cells
from arena_r10 import draw_pool, rng, spec, visits
from arena_r9 import features
from organism import Action, Organism
from stats_r10 import gate
from streams import CAL_IDS, EVAL_IDS, FIT_IDS, RULES, stream_hash
from teach_r10 import query_target


def toy_bank():
    bank = np.stack((np.full(64,-.92),np.full(64,.92)))
    return {"G":bank,"S":bank}


def committee():
    x,_ = draw_pool(toy_bank(),"M",rng("test pool"))
    g = rng("test weights")
    enc = [(g.normal(size=(48,16)),np.zeros(48),g.normal(size=(24,48)),np.zeros(24))]
    nets = [(g.normal(size=(32,16)),np.zeros(32),g.normal(size=(1,32)),np.zeros(1))]
    return Committee(x,[np.eye(8)[2],-np.eye(8)[2],np.eye(8)[3]],enc), nets


@pytest.mark.parametrize("method",METHODS)
def test_exactly_four_batches_with_common_seed(method):
    c,nets = committee()
    oracle = LabelOracle(np.where(c.x[:,3]>0,1,-1))
    batches = []
    def pay(ix):
        batches.append(list(ix))
        return oracle.request(ix)
    result = acquire(c,pay,method,nets)
    assert [len(b) for b in batches]==[4,4,4,4]
    assert batches[0]==[0,1,2,3] and result.indices==oracle.ordered and len(set(result.indices))==16
    if method=="uniform":
        assert result.indices==list(range(16))
    if method=="coverage":
        assert len(set(c.cells[result.indices]))==8
    x,y = result.presented(c.x)
    np.testing.assert_array_equal(y,np.where(x[:,3]>0,1,-1))


@pytest.mark.parametrize("invalid",[[4,4],[0],[65],[-1],[3.2],list(range(4,17))])
def test_rejected_query_does_not_spend(invalid):
    oracle = LabelOracle(np.ones(64))
    oracle.request(range(4))
    with pytest.raises(ValueError):
        oracle.request(invalid)
    assert oracle.ordered==list(range(4))


@pytest.mark.parametrize("method",METHODS)
def test_unrequested_labels_cannot_change_history(method):
    c,nets = committee()
    truth = np.where(c.x[:,1]*c.x[:,2]>0,1,-1)
    before = acquire(c,LabelOracle(truth).request,method,nets)
    other = -truth
    other[before.indices] = truth[before.indices]
    after = acquire(c,LabelOracle(other).request,method,nets)
    assert before==after


def test_no_trained_pair_falls_back_to_coverage():
    c,nets = committee()
    empty = Committee(c.x,[],c.encoders)
    result = [acquire(empty,LabelOracle(np.ones(64)).request,m,nets).indices for m in METHODS if m!="uniform"]
    assert all(r==result[0] for r in result)


def test_cold_branch_is_represented_using_current_common_weights():
    m = Organism(1,"dynamic")
    m.apply(Action("grow",0),0,0)
    m.live[0] = np.arange(8,dtype=float)
    m.apply(Action("grow",1,0,"park"),1,1)
    m.common = np.ones(8)
    weights = coefficient_bank(m)
    np.testing.assert_equal(weights[0],1+np.arange(8))
    np.testing.assert_equal(weights[1],m.common)


def test_training_target_rewards_a_distinguishing_label():
    votes = np.zeros((64,2),dtype=bool)
    votes[50,1] = True
    labels = np.ones(64)*-1
    gain = query_target(votes,labels,np.arange(4),np.array([True,False]))
    assert gain[50]>gain[0]
    np.testing.assert_allclose(gain,query_target(votes[:,::-1],labels,np.arange(4),np.array([False,True])))


def test_missing_witness_has_identical_observable_labels():
    bank = toy_bank()
    x,latent = draw_pool(bank,"M",rng("blocked"),"missing",3)
    assert 3 not in latent
    np.testing.assert_array_equal(latent,observed_cells(x))


def test_partition_streams_and_replicate():
    assert not (set(FIT_IDS)&set(CAL_IDS) or set(FIT_IDS+CAL_IDS)&set(EVAL_IDS))
    oriented = [{tuple(y) for rule in table for y in (rule,1-rule)} for table in RULES.values()]
    assert sum(map(len,oriented))==len(set.union(*oriented))
    rid = EVAL_IDS[0]
    bank = {c+"_"+r:toy_bank() for c in "AB" for r in ("pool","current","extra")}
    p,s,b = [visits(rid,0,"EVAL",reg,bank) for reg in ("primary","skew","replica")]
    assert stream_hash([v.stream for v in p])==stream_hash([v.stream for v in s])
    assert stream_hash([v.stream for v in p])!=stream_hash([v.stream for v in b])
    assert not np.array_equal(p[0].pool_x,s[0].pool_x)
    assert all(len(v.stream.memory[1])<=48 and len(v.stream.current_y)==12 for v in p+b)
    for reg in ("primary","replica","skew","neighbors"):
        seq,specs,origins = spec(rid,0,"EVAL",reg)
        assert len(seq)==12 and len(set(seq))==6 and len(set(origins.values()))==4
        assert len({tuple(rule) for family,rule in specs.values()})==4


def test_joint_gate_needs_conservation_and_positive_lower_bound():
    weak = dict(transfer=dict(mean=.04,ci=[-.001,.06]),retention=dict(ci=[-.021,0]),acquire=dict(ci=[-.02,0]))
    assert gate(weak,.02)==dict(transfer=False,retention=False,acquire=True)
