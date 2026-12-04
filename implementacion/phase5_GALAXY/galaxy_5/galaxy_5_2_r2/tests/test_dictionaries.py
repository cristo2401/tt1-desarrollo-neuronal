import copy
import numpy as np
import pytest
import torch
from galaxy50.runtime import Organism,fingerprint
from galaxy52.runtime import restore
from galaxy52.training import measure,forward_episode
from galaxy4r1.programs import Genome,row_for,verified
from neurodev_galaxy2.generation import Gene,GeneKind,ProgramGenome
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.r2_api import Layout
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter
from galaxy52r2.common import initialize_worker,seed
from galaxy52r2.data import paired,panel
from galaxy52r2.training import fit
from galaxy52r2.library import tokens,from_tokens,portable,macro,expand,validate,learn,decorate
from galaxy52r2.factory import stratified,menu
from galaxy52r2.features import probe,NAMES
from galaxy52r2.models import scaler,standardized,codes,knn,ridge,train,calibrate
from galaxy52r2.statistics import interval,stratified as stratified_ci
from galaxy52r2.experiment import select

@pytest.fixture(autouse=True)
def initialize():initialize_worker('cuda' if torch.cuda.is_initialized() else 'cpu')

def genome(layout='SET',width=8):
    seq=[Gene(GeneKind.SHIFT_Y,1)] if layout=='GRID' else []
    seq += [Gene(GeneKind.LINEAR,width),Gene(GeneKind.TANH),Gene(GeneKind.WRITE_STATE),Gene(GeneKind.ADD_STATE)]
    return Genome.legacy(ProgramGenome(Layout(layout),SearchStratum.CROSS_CALL_STATE,tuple(seq)))

def action(layout='SET'):
    r=row_for(genome(layout),lineage='TECH_ONLY',origin={})
    return dict(id=r['program_sha256'],program=r)

def model(layout='SET'):
    m=Organism(7,layout);m.add_task('B','A');m.install('Q1',action(layout)['program'],seed=9)
    m.configure('isolate','B','Q1');return m

@pytest.mark.parametrize('layout',['SET','GRID'])
@pytest.mark.parametrize('delay',[1,2,4])
def test_pairs_and_interventions(layout,delay):
    q=dict(id='TECH_PAIRS',layout=layout);p=paired(q,'inner',32,delay)
    assert torch.equal(p.x[::2,1:],p.x[1::2,1:])
    assert torch.equal(p.y[::2,-1],1-p.y[1::2,-1])
    assert (p.y[:,:-1]==-1).all()
    m=model(layout)
    with torch.no_grad():m.routes['B']['Q1'].fill_(.5)
    fp=fingerprint(m);r=measure(m,'B',p,interventions=True)
    assert r['reset_exact_chance'] and r['sham_exact'] and r['swap_exact']
    assert r['donor_target_correct']==r['intact']['final_correct']
    assert fingerprint(m)==fp

@pytest.mark.parametrize('layout',['SET','GRID'])
def test_panel_role_and_independence(layout):
    q=dict(id='TECH_SPLIT',layout=layout)
    assert panel(q,'B','train').sha256!=panel(q,'B','inner').sha256
    with pytest.raises(ValueError):panel(q,'B','outer')

@pytest.mark.parametrize('layout',['SET','GRID'])
def test_macro_expansion_hash_cost_outputs_gradients(layout):
    g=genome(layout);seq=tokens(g);start=1 if layout=='GRID' else 0
    m=macro(layout,seq[start:start+3]);registry={m['id']:m}
    spell=[{'literal':t} for t in seq[:start]]+[{'macro':m['id']}]+[{'literal':t} for t in seq[start+3:]]
    rebuilt=expand(layout,spell,registry)
    a=row_for(g,lineage='TECH',origin={});b=row_for(rebuilt,lineage='TECH',origin={})
    assert a['program_sha256']==b['program_sha256'] and a['cost']==b['cost']
    aa=BatchedCheckInterpreter(verified(a),initialization_seed=16)
    bb=BatchedCheckInterpreter(verified(b),initialization_seed=16)
    x=torch.randn(5,8,48,requires_grad=True);y=x.detach().clone().requires_grad_()
    sa=sb={}
    for i in range(3):
        za=aa(x,sa);zb=bb(y,sb);sa,sb=za.next_state,zb.next_state
        assert torch.equal(za.output,zb.output)
        assert all(torch.equal(sa[k],sb[k]) for k in sa)
    za.output.square().sum().backward();zb.output.square().sum().backward()
    assert torch.equal(x.grad,y.grad)
    for pa,pb in zip(aa.parameters(),bb.parameters()):assert torch.equal(pa.grad,pb.grad)

def test_macro_guard_identity_and_layout():
    m=macro('SET',tokens(genome())[:3]);validate(m)
    wrong=copy.deepcopy(m);wrong['tokens'][1]['gene']['kind']='RELU'
    with pytest.raises(ValueError):validate(wrong)
    with pytest.raises(ValueError):expand('GRID',[{'macro':m['id']}],{m['id']:m})
    with pytest.raises(ValueError):expand('SET',[{'secret':'x'}],{})

@pytest.mark.parametrize('kind',['ADD_SKIP','MULTIPLY_SKIP','PAIR_DOT'])
def test_external_references_are_rejected(kind):
    seq=[dict(gene=dict(kind=kind,value=1),edge=[])]
    assert not portable(seq)
    with pytest.raises(ValueError):macro('SET',seq)

def test_pair_register_must_be_local():
    assert not portable([dict(gene=dict(kind='PAIR_APPLY',value=0),edge=[])])
    seq=[dict(gene=dict(kind='TANH',value=0),edge=[]),dict(gene=dict(kind='PAIR_DOT',value=1),edge=[]),
         dict(gene=dict(kind='PAIR_NORMALIZE',value=0),edge=[]),dict(gene=dict(kind='PAIR_APPLY',value=0),edge=[])]
    assert portable(seq);macro('GRID',seq)

def test_library_learns_fragments_and_rejects_eval():
    examples=[]
    for width in (4,8,12,16,24):
        r=row_for(genome('SET',width),lineage='TECH',origin={})
        examples.append(dict(id=r['program_sha256'],program=r,utility=.9))
    records=[dict(query=dict(id='TECH_TRAIN',layout='SET',stage='TRAIN'),examples=examples)]
    lib=learn(records);assert lib['families']['SET']['macros']
    for m in lib['families']['SET']['macros']:
        assert m['support']>=3 and len(m['tokens'])<len(genome().base.genes)
        validate(m)
    records[0]['query']['stage']='EVAL'
    with pytest.raises(ValueError):learn(records)

def test_shuffled_control_preserves_block_multiset():
    m=macro('SET',tokens(genome())[1:]);m['score']=1.
    lib=dict(version='TECH',families={'SET':dict(macros=[m])})
    a,ta=decorate(genome(),lib,torch.Generator().manual_seed(7))
    b,tb=decorate(genome(),lib,torch.Generator().manual_seed(7),shuffle=True)
    assert ta['source_macro_ids']==tb['source_macro_ids'] and ta['start']==tb['start'] and ta['removed']==tb['removed']
    for ma,mb in zip(ta['expanded_macro_ids'],tb['expanded_macro_ids']):
        ka=sorted(str(t) for t in ta['registry'][ma]['tokens'])
        kb=sorted(str(t) for t in tb['registry'][mb]['tokens']);assert ka==kb

def test_probe_is_deterministic_and_label_free():
    a=action('GRID');b=probe(a['program']);c=probe(a['program'])
    assert b==c and not b['labels_used'] and len(b['vector'])==len(NAMES)
    assert all(np.isfinite(b['vector']))

def test_stratified_probabilities_and_short_live_pool():
    bank=[dict(id=str(i),features=dict(live=i<2)) for i in range(12)]
    ids,p=stratified(bank,6,3,torch.Generator().manual_seed(4))
    assert len(set(ids))==6 and 0 in ids and 1 in ids
    assert p['0']==1. and p['2']==.4
    assert abs(sum(p.values())-6)<1e-9

@pytest.mark.parametrize('method',['DIRECT','SPARSE','RIDGE'])
def test_retrieval_has_exploration_and_exact_probabilities(method):
    bank=[dict(id=str(i),features=dict(live=False)) for i in range(12)]
    m=menu(dict(id='TECH_MENU'),bank,method,list(range(12)))
    assert len(set(m['ids']))==7
    assert all(m['inclusion_probabilities'][str(i)]==1 for i in range(8,12))
    assert all(m['inclusion_probabilities'][str(i)]==.25 for i in range(8))
    assert abs(sum(m['inclusion_probabilities'].values())-6)<1e-9

def test_models_math_and_sparse_support():
    rng=np.random.default_rng(42);x=rng.normal(size=(40,12));s=scaler(x)
    z=standardized(x,s);atoms=rng.normal(size=(64,12));atoms/=np.linalg.norm(atoms,axis=1)[:,None]
    code,_=codes(z,atoms);assert (np.abs(code)>1e-10).sum(1).max()<=4
    y=x[:,0];r=ridge(z,y,.1);assert np.mean((z@r['coef']+r['intercept']-y)**2)<.01
    assert np.allclose(knn(z,z,y,1),y)
    with pytest.raises(ValueError):train([dict(query=dict(stage='EVAL'))],[])
    with pytest.raises(ValueError):calibrate({},[dict(query=dict(stage='TRAIN'))])

def test_selection_cannot_see_other_menus():
    actions={h:dict(program=None) for h in ('NOOP','a','b')}
    results={h:dict(status='COMPLETE',utility=v) for h,v in [('NOOP',.5),('a',.6),('b',.99)]}
    assert select(['NOOP','a'],results,actions)=='a'

def test_neutrality_and_rollback():
    m=Organism(5,'SET');m.add_task('B','A');x=paired(dict(id='TECH_NEUTRAL',layout='SET'),'train',16).x
    z=forward_episode(m,x);m.install('Q1',action()['program'],seed=7)
    assert torch.equal(z,forward_episode(m,x))
    fp=fingerprint(m);archive=m.remove('Q1');m.reactivate('Q1',archive);assert fingerprint(m)==fp

def test_mixed_delay_resume_exact(tmp_path):
    q=dict(id='TECH_RESUME',layout='SET');m=model();a=copy.deepcopy(m);b=copy.deepcopy(m)
    p=paired(q,'train',32);alt=paired(q,'train',32,2);inner={1:paired(q,'inner',16),2:paired(q,'inner',16,2)}
    kw=dict(updates=12,stream=17,alternate=alt)
    r=fit(a,'B',p,inner,directory=tmp_path/'full',**kw)
    fit(b,'B',p,inner,directory=tmp_path/'resume',pause=5,**kw)
    b=copy.deepcopy(m);s=fit(b,'B',p,inner,directory=tmp_path/'resume',**kw)
    assert fingerprint(a)==fingerprint(b) and r['curves']==s['curves']
    c,_=restore(tmp_path/'resume/checkpoint.json');assert fingerprint(c)==fingerprint(b)
    with pytest.raises(ValueError):fit(copy.deepcopy(m),'B',p,inner,directory=tmp_path/'resume',updates=13,stream=17,alternate=alt)

def test_exact_counts_and_bootstrap():
    assert interval([0]*16,2048,tag='TECH')['ci']==[0.,0.]
    assert stratified_ci({'SET':[1024]*16,'GRID':[0]*16},2048,tag='TECH')['mean']==.25
    with pytest.raises(TypeError):interval([.1],1024,tag='TECH')

def test_dictionary_fit_calibrate_roundtrip(tmp_path,monkeypatch):
    from galaxy52r2 import models
    cfg=models.settings();cfg.update(atoms=8,dictionary_epochs=3)
    monkeypatch.setattr(models,'ART',tmp_path)
    monkeypatch.setattr(models,'settings',lambda:dict(cfg))
    rng=np.random.default_rng(8);experience=[];banks=[];cal=[]
    for layout in ('SET','GRID'):
        rows=[]
        for i in range(36):
            f=rng.normal(size=len(NAMES)).tolist();a=action(layout)
            rows.append(dict(**a,features=dict(vector=f),utility=float(.5+.2*np.tanh(f[0]))))
            rows[-1]['id']=str(i)
        q=dict(id='TECH_META_'+layout,stage='TRAIN',layout=layout)
        experience.append(dict(query=q,examples=rows));banks.append(dict(query=q,bank=rows))
        cal.append(dict(query=dict(id='TECH_CAL_'+layout,stage='CAL',layout=layout),examples=rows[:8]))
    fitted=models.train(experience,banks);ready=models.calibrate(fitted,cal)
    for method in ('DIRECT','SPARSE','RIDGE'):
        p=models.predictions(ready,'SET',experience[0]['examples'],method)
        assert len(p)==36 and np.isfinite(p).all()
    from neurodev_galaxy2.durability import load_json
    assert load_json(tmp_path/'learned/final.json')==ready

def test_factory_excludes_seen_physical_programs(tmp_path,monkeypatch):
    from galaxy52r2 import factory
    cfg=factory.settings();cfg.update(bank_size=8,bank_attempts=256)
    monkeypatch.setattr(factory,'settings',lambda:dict(cfg))
    monkeypatch.setattr(factory,'ART',tmp_path)
    monkeypatch.setattr(factory,'probe',lambda row:dict(vector=[0.]*len(NAMES),live=False))
    q=dict(id='TECH_FACTORY',stage='CAL',layout='SET')
    a=factory.generate(q,'RAW');seen={r['id'] for r in a['bank']}
    b=factory.generate(q,'RAW',forbidden=seen)
    assert not seen.intersection(r['id'] for r in b['bank'])
    assert b['rejected']['seen_training_or_calibration']>=8

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_cuda_parity():
    m=model();x=paired(dict(id='TECH_CUDA',layout='SET'),'inner',8,2).x
    with torch.no_grad():m.routes['B']['Q1'].fill_(.4)
    z=forward_episode(m,x).detach()
    zz=forward_episode(copy.deepcopy(m).cuda(),x.cuda()).detach().cpu()
    assert torch.allclose(z,zz,atol=2e-6,rtol=2e-5)
