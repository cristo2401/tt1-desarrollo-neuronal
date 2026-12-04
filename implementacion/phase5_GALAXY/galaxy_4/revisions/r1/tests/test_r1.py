import copy
from collections import Counter

import pytest
import torch
from galaxy35.common import initialize
from galaxy4r1.programs import Genome,row_for,verified,check,mutate,root
from galaxy4r1.runtime import Carrier
from galaxy4r1.catalog import design,query,seeds
from galaxy4r1.search import allocation,promotion,FACTORS
from galaxy4r1.probes import memory_probe
from galaxy4r1.experiment import data_for
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.generation import Gene,GeneKind as K,ProgramGenome
from neurodev_galaxy2.r2_api import Layout
from neurodev_galaxy2.twins import module_sha256
from audit_only.fixtures import witness


@pytest.fixture(autouse=True)
def setup():initialize()


@pytest.mark.parametrize('layout',['SET','SEQUENCE','GRID'])
def test_round_trip_and_static_surface(layout):
    g=witness('hidden_projection',layout);r=row_for(g,lineage='technical',origin='unit')
    assert Genome.from_dict(g.to_dict())==g
    assert verified(r).cost.resident_parameters==768
    assert verified(r).cost.forward_non_mac_flops_per_example==64
    old=Genome.legacy(g.base)
    assert verified(row_for(old,lineage='x',origin='unit')).program_sha256!=r['program_sha256']
    with pytest.raises(ValueError):check(r,1536)


def test_invalid_serialization_and_physics_identity():
    g=witness('hidden_projection','SET');r=row_for(g,lineage='t',origin='unit')
    bad=copy.deepcopy(r);bad['cost']['resident_parameters']+=1
    with pytest.raises(ValueError):verified(bad)
    bad=copy.deepcopy(r);bad['builder']['edges']=[['SIGMOID']]
    with pytest.raises(ValueError):verified(bad)
    with pytest.raises(ValueError):Genome(g.base,(('TANH','TANH','TANH'),))
    with pytest.raises(ValueError):Genome.from_dict({**g.to_dict(),'extra':1})
    with pytest.raises(ValueError):Genome(ProgramGenome(Layout.SET,SearchStratum.STATELESS,(Gene(K.TANH),)),(('RELU',),))


@pytest.mark.parametrize('layout',['SET','SEQUENCE','GRID'])
def test_shared_base_root_with_independent_inner_rng(layout):
    for i in range(32):
        a=root(torch.Generator().manual_seed(i),layout,SearchStratum.CROSS_CALL_STATE,768,'G0')
        b=root(torch.Generator().manual_seed(i),layout,SearchStratum.CROSS_CALL_STATE,768,'G1',inner_rng=torch.Generator().manual_seed(i+100))
        assert a.base==b.base
        common=root(torch.Generator().manual_seed(i),layout,SearchStratum.CROSS_CALL_STATE,768,'G1',common=True)
        assert common==a


@pytest.mark.parametrize('grammar',['G0','G1'])
@pytest.mark.parametrize('mutation',['M0','M1'])
def test_mutation_replay_probabilities_and_bounds(grammar,mutation):
    g=Genome.legacy(witness('residual','SET').base)
    a=torch.Generator().manual_seed(441);b=torch.Generator().manual_seed(441)
    for i in range(500):
        x,t=mutate(g,a,grammar,mutation);y,u=mutate(g,b,grammar,mutation)
        assert x==y and t==u and 0<t['trajectory_probability']<=1
        assert 1<=len(x.base.genes)<=16 and max(map(len,x.edges))<=2
        if grammar=='G0':assert not any(x.edges)
        g=x


@pytest.mark.parametrize('mutation,expected',[('M0',.4),('M1',.25)])
def test_nominal_delete_weight(mutation,expected):
    g=Genome.legacy(witness('residual','SET').base);rng=torch.Generator().manual_seed(91)
    count=sum(mutate(g,rng,'G0',mutation)[1]['family']=='DELETE' for _ in range(10000))
    assert abs(count/10000-expected)<.02


def test_allocation_and_small_valid_sets():
    assert len(FACTORS)==8
    a=allocation('F0');b=allocation('F1')
    assert a['attempts']*64+4*(256-64)+(512-256)==3072
    assert b['attempts']*256+4*(512-256)==3072
    items=[{'index':i,'inner':float(i)} for i in range(16)]
    out=promotion(items,torch.Generator().manual_seed(14))
    assert len(out)==4 and [r['index'] for r in out[:3]]==[15,14,13]
    assert out[-1]['audit_probability']==1/13
    assert len(promotion(items[:2],torch.Generator().manual_seed(1)))==2
    assert promotion([],torch.Generator().manual_seed(1))==[]


def test_partition_and_exogenous_seeds():
    assert [len(design(s)) for s in ('B','C','D')]==[12,12,24]
    assert len({b['id'] for s in ('B','C','D') for b in design(s)})==48
    b=design('B')[0]
    q=query(b);other=query(b,site='POST_BODY')
    assert seeds(q)==seeds(other)
    different=query(design('C')[0]);assert seeds(q)!=seeds(different)
    d=data_for(q)
    assert set(d)=={'a_train','a_qual','b_train','b_qual'}
    assert len({p.sha256 for p in d.values()})==4


def test_state_probe_does_not_confuse_P_with_Q():
    b=design('B')[1];q=query(b,mechanism='SET_EPISODIC');q['layout']='SET'
    d=data_for(q,outer=True)
    m=Carrier(31,layout='SET').install('P',row_for(witness('state','SET'),lineage='technical',origin='unit'),seed=32)
    m.install('Q',None,seed=33,static_count=768)
    with torch.no_grad():m.gates['P'].fill_(.3);m.gates['Q'].fill_(.2)
    before=module_sha256(m);p=memory_probe(m,d['b_eval'],slot='Q');all_=memory_probe(m,d['b_eval'],slot=None)
    assert p['natural_reset_rms']==0 and not p['state_present']
    assert all_['natural_reset_rms']>0 and all_['state_present']
    assert module_sha256(m)==before and p['updates']==0


@pytest.mark.parametrize('kind,offset',[(K.SHIFT,-1),(K.SHIFT,1),(K.SHIFT_Y,-1),(K.SHIFT_Y,1)])
def test_grid_shift_zero_boundaries(kind,offset):
    from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter
    base=ProgramGenome(Layout.GRID,SearchStratum.STATELESS,(Gene(kind,offset),))
    row=row_for(Genome.legacy(base),lineage='technical',origin='unit');m=BatchedCheckInterpreter(verified(row))
    x=torch.arange(8*48,dtype=torch.float32).reshape(1,8,48);grid=x.reshape(1,2,4,48);expected=torch.zeros_like(grid)
    dy=offset if kind==K.SHIFT_Y else 0;dx=offset if kind==K.SHIFT else 0
    for y in range(2):
        for xx in range(4):
            sy,sx=y-dy,xx-dx
            if 0<=sy<2 and 0<=sx<4:expected[:,y,xx]=grid[:,sy,sx]
    assert torch.equal(m(x,{}).output,expected.reshape_as(x))


def test_statistics_are_block_level_and_fixed():
    from audit_only.analysis import paired_summary
    rows=[{'block':f'{l}{i}','layout':l,'delta_pp':1.} for l in ('SET','SEQUENCE','GRID') for i in range(4)]
    r=paired_summary(rows,confidence=1-.05/3)
    assert r['n_blocks']==12 and r['mean_pp']==1 and r['ci_pp']==[1,1]


def test_resume_at_completed_horizon_does_not_train_extra_update(tmp_path,monkeypatch):
    import galaxy4r1.experiment as experiment
    from neurodev_galaxy2.durability import load_checkpoint
    b=design('B')[0];q=query(b);parent=Carrier(44,layout=q['layout'])
    monkeypatch.setattr(experiment,'parent_for',lambda q,device:copy.deepcopy(parent).to(device))
    monkeypatch.setattr(experiment,'guard',lambda *_:None)
    path=tmp_path/'fit'
    r=experiment.arm(q,None,path,total=512,stop=64)
    before=load_checkpoint(path/'checkpoint.json',device=torch.device('cpu'))
    # Simulate a crash after durable checkpoint but before result commit; preserve the old record.
    (path/'result_64.json').rename(path/'recovered_old_result.json')
    r2=experiment.arm(q,None,path,total=512,stop=64)
    after=load_checkpoint(path/'checkpoint.json',device=torch.device('cpu'))
    assert r2['updates']==64 and before['update']==after['update']==64
    assert before['horizons']==after['horizons']
    assert r2['training']['status']=='RECOVERED_COMPLETED_HORIZON'
