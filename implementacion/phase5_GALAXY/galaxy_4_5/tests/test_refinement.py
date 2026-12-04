import copy
import pytest
import torch
from neurodev_galaxy2.durability import load_json,load_checkpoint
from neurodev_galaxy2.twins import module_sha256
from galaxy4r1.runtime import Carrier,assert_neutral_episode
from galaxy4dna.construction import enumerate_actions,program_features
from galaxy35.training import fit
from galaxy45.common import settings,design,seed,initialize_worker,put
from galaxy45.construction import fresh_root,full_features,decode_features,converted,menu_for,validate,features,physical_key,admissible
from galaxy45.experiment import panels,install
from galaxy45.learning import Refiner,fit_model,load_model,ranks


@pytest.fixture(autouse=True)
def init():initialize_worker('cpu')


@pytest.fixture
def q():return {'id':'G45_TECH_ONLY','split':'technical','layout':'GRID','mechanism':'GRID_EPISODIC','replica':0}


@pytest.fixture
def parent(q,tmp_path,monkeypatch):
    import galaxy45.construction as c
    monkeypatch.setattr(c,'ART',tmp_path)
    return {'query':q,'P':fresh_root(q,'P'),'source':fresh_root(q,'Q'),'parent_hash':'f'*64,'context':[.1]*118}


def test_disjoint_design():
    ds=[design(k) for k in ('train','development','calibration','evaluation')]
    assert [len(x) for x in ds]==[48,12,12,48]
    assert len({q['id'] for rows in ds for q in rows})==120
    assert len({seed(q['id'],'A_data') for rows in ds for q in rows})==120
    assert not settings()['historical_reserves_open'] and not settings()['galaxy5_open']


@pytest.mark.parametrize('layout',['GRID','SEQUENCE','SET'])
def test_full_encoding_roundtrip(layout,q):
    source=fresh_root({**q,'layout':layout},'Q');menu=enumerate_actions(source)
    for a in menu['actions'][1::4]:
        row=a['program'];v=full_features(row);assert len(v)==48
        decoded=decode_features(v,row['genome']['layout'],row['genome']['stratum'])
        assert decoded.to_dict()==row['genome']


def test_old_collision_removed(parent):
    rows=[a['program'] for a in menu_for(parent)['actions'][1::4]];old={};found=False
    for r in rows:
        key=tuple(program_features(r))
        if key in old and old[key]['genome']!=r['genome']:
            assert full_features(old[key])!=full_features(r);found=True
        old[key]=r
    # Exact encoding property does not depend on this specific random menu containing an old collision.
    r=copy.deepcopy(parent['source']);v=full_features(r);r['genome']['genes'][0]['value']+=1
    assert full_features(r)!=v


def test_metadata_not_features(parent):
    r=copy.deepcopy(parent['source']);before=full_features(r)
    r['program_sha256']='secret';r['origin']={'future_result':.9};r['lineage']='other'
    assert full_features(r)==before


def test_two_edits_trace_and_no_third(parent):
    first=next(a for a in menu_for(parent)['actions'] if len(a['edits'])==1)
    second=next(a for a in menu_for(parent,first)['actions'] if len(a['edits'])==2)
    validate(parent,first);validate(parent,second)
    bad=copy.deepcopy(second);bad['edits'].append(first['edits'][0])
    with pytest.raises(ValueError,match='edit budget'):validate(parent,bad)


def test_trace_hash_and_stale_parent_rejected(parent):
    a=copy.deepcopy(menu_for(parent)['actions'][1]);a['parent_hash']='bad'
    with pytest.raises(ValueError,match='stale'):validate(parent,a)
    a=copy.deepcopy(menu_for(parent)['actions'][1]);a['id']='bad'
    with pytest.raises(ValueError,match='physical'):validate(parent,a)


def test_physical_cache_not_trace_identity(parent):
    a=menu_for(parent)['actions'][1];b=copy.deepcopy(a);b['edits']=[{'invented':'metadata'}]
    assert physical_key(a)==physical_key(b)
    with pytest.raises((ValueError,KeyError,TypeError)):validate(parent,b)


def test_feature_ablations(parent):
    a=menu_for(parent)['actions'][1];obs=[.2]*12;other=[.3]*12
    for kind in ('FULL','COMPACT','BLIND','NO_RECEIVER'):assert len(features(parent,a,a,obs,kind))==208
    assert features(parent,a,a,obs,'BLIND')==features(parent,a,a,other,'BLIND')
    assert features(parent,a,a,obs,'FULL')!=features(parent,a,a,other,'FULL')
    modified=copy.deepcopy(parent);modified['P']=modified['source'];modified['context']=[.8]*118
    assert features(parent,a,a,obs,'NO_RECEIVER')==features(modified,a,a,obs,'NO_RECEIVER')


def test_fixed_site_plasticity(parent):
    actions=menu_for(parent)['actions'];ids=admissible(actions,True)
    assert 0 in ids
    assert all(actions[i]['site']=='PRE_BODY' and actions[i]['plasticity']=='ALL' for i in ids)


def test_panels_outer_separate(q):
    d=panels(q);e=panels(q,True)
    assert set(d)=={'a_train','a_qual','b_train','b_qual'}
    assert e['a_eval'].sha256 not in {d['a_train'].sha256,d['a_qual'].sha256}
    assert e['b_eval'].sha256 not in {d['b_train'].sha256,d['b_qual'].sha256}
    assert seed(q['id'],'B_schedule','probe')!=seed(q['id'],'B_schedule','final')


def test_neutral_freeze_exact_resume(parent,q,tmp_path):
    a=next(a for a in menu_for(parent)['actions'] if a['action']=='ADD_Q' and a['plasticity']=='Q_ONLY')
    p=Carrier(7501,layout=q['layout']).install('P',parent['P'],seed=7502);before=module_sha256(p)
    m=install(p,a,q);x=torch.randn(4,8,48);assert_neutral_episode(p,m,(x,x*.5))
    cfg={**settings(),'checkpoint_interval':2,'curve_interval':2};d=panels(q);full=copy.deepcopy(m)
    fit(full,d['b_train'],d['b_qual'],updates=4,seed=91,directory=tmp_path/'full',cfg=cfg)
    fit(m,d['b_train'],d['b_qual'],updates=4,seed=91,directory=tmp_path/'part',cfg=cfg,pause_after=2)
    resumed=install(p,a,q);fit(resumed,d['b_train'],d['b_qual'],updates=4,seed=91,directory=tmp_path/'part',cfg=cfg)
    assert module_sha256(full)==module_sha256(resumed) and module_sha256(p)==before
    for n,v in p.state_dict().items():
        if n.startswith(('head.','slots.P.')) or n=='gates.P':assert torch.equal(v,full.state_dict()[n])


def test_refiner_resume_exact(tmp_path,monkeypatch):
    import galaxy45.learning as l
    monkeypatch.setattr(l,'settings',lambda:{**settings(),'fit_steps':50})
    rows=[{'features':[i/10]*208,'target':i/100} for i in range(8)]
    monkeypatch.setattr(l,'ART',tmp_path/'full');a=l.fit_model('FULL',4501,rows,'cpu',lambda:None)
    monkeypatch.setattr(l,'ART',tmp_path/'part')
    def stop():raise TimeoutError('technical interruption')
    with pytest.raises(TimeoutError):l.fit_model('FULL',4501,rows,'cpu',stop)
    b=l.fit_model('FULL',4501,rows,'cpu',lambda:None)
    assert module_sha256(a)==module_sha256(b)
    assert module_sha256(l.load_model('FULL',4501))==module_sha256(b)


def test_argmax_selector_and_conservation(monkeypatch):
    import galaxy45.worker as w
    a={'id':'first'};b={'id':'second'};n={'id':'noop'}
    values={'first':(.7,.4),'second':(.69,.9),'noop':(.68,.8)}
    monkeypatch.setattr(w,'result',lambda q,a,*args:{'failure':None,'id':a['id']})
    monkeypatch.setattr(w,'metric',lambda r,h,name='B':values[r['id']][0 if name=='B' else 1])
    assert w.choose_final({},a,b,n,64)==a
    assert w.choose_final({},a,b,n,64,True)==b


def test_control_has_no_response_argument():
    import inspect
    from galaxy45.learning import inherited_choice
    assert 'response' not in inspect.signature(inherited_choice).parameters
    from galaxy45.worker import initial_plans
    assert 'result(' not in inspect.getsource(initial_plans)


def test_end_to_end_arm_cache_stale_rejection(q,tmp_path,monkeypatch):
    import galaxy45.experiment as e
    import galaxy45.construction as c
    monkeypatch.setattr(e,'ART',tmp_path);monkeypatch.setattr(c,'ART',tmp_path)
    p=e.parent_job(q);assert p['qualified'];a=c.menu_for(p)['actions'][1]
    r=e.arm_job((q,a,'probe',64,None));assert not r['failure'] and r['updates']==64
    assert r==e.arm_job((q,a,'probe',64,None))
    bad=copy.deepcopy(a);bad['parent_hash']='bad'
    with pytest.raises(ValueError):e.arm_job((q,bad,'probe',64,None))


def test_tie_ranks():assert ranks([.2,.1,.1,.4]).tolist()==[2.,.5,.5,3.]


def test_same_capacity():
    counts=[sum(p.numel() for p in Refiner(i).parameters()) for i in (1,2,3)]
    assert len(set(counts))==1 and counts[0]==15489


def test_actual_exploration_gradient():
    logits=torch.tensor([.1,-.5,.7],requires_grad=True);rewards=torch.tensor([-1.,.3,.9]);p=.8*torch.softmax(logits,0)+.2/3
    exact=torch.autograd.grad((p*rewards).sum(),logits,retain_graph=True)[0]
    observed=torch.autograd.grad((p.detach()*(rewards-.2)*p.log()).sum(),logits)[0]
    assert torch.allclose(exact,observed,atol=1e-7)


def test_mini_campaign_and_optional_reward(q,tmp_path,monkeypatch):
    import galaxy45.experiment as e
    import galaxy45.construction as c
    import galaxy45.learning as l
    import galaxy45.worker as w
    import galaxy45.reward as rl
    for mod in (e,c,l,w,rl):monkeypatch.setattr(mod,'ART',tmp_path)
    cfg={**settings(),'fit_steps':2,'successors_per_initial':1,'rl_episodes':2,'rl_batch':1}
    for mod in (l,w,rl):monkeypatch.setattr(mod,'settings',lambda:cfg)
    monkeypatch.setattr(w,'TECH',tmp_path/'tech');put(tmp_path/'tech/benchmark.json',{'selected':'cpu'})
    p=e.parent_job(q);assert p['qualified']
    monkeypatch.setattr(w,'material',lambda split,pool,stop:[p])
    class Pool:
        def map(self,fn,jobs):return list(map(fn,jobs))
    pool=Pool();w.train(pool,lambda:None);w.verify_models()
    rl.fit_reward(4501,'cpu',pool,lambda:None)
    state=load_checkpoint(l.model_path('FULL_RL',4501),device=torch.device('cpu'))
    assert state['episodes']==2 and len(state['history'])==2
    before=module_sha256(l.load_model('FULL_RL',4501))
    rl.fit_reward(4501,'cpu',pool,lambda:None)
    assert module_sha256(l.load_model('FULL_RL',4501))==before
    w.evaluate('development',pool,lambda:None)
    rows=load_json(tmp_path/'decisions_development.json')['rows']
    assert len([r for r in rows if r['method']=='FULL'])==3
    assert all(r['logical_probe_updates']==3*load_json(tmp_path/'horizon.json')['chosen'] for r in rows if r['method'] in ('FULL','BLIND','INDEPENDENT'))
    assert load_json(tmp_path/'complete_development.json')['complete']
