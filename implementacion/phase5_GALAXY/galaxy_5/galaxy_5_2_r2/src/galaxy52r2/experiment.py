from pathlib import Path
import torch
from galaxy50.runtime import Organism,snapshot,fingerprint
from galaxy52.runtime import restore
from neurodev_galaxy2.durability import load_json
from .common import ART,POLICIES,CONTINUOUS,FACTORIES,put,seed,settings,initialize_worker
from .data import panel
from .training import fit,evaluate,utility
from .factory import generate,menu
from .models import predictions

def parent_job(q):
    directory=ART/'parents'/q['id'];path=directory/'result.json'
    if path.exists():return load_json(path)
    m=Organism(seed(q['id'],'parent'),q['layout'])
    r=fit(m,'A',panel(q,'A','train'),{'1':panel(q,'A','inner')},updates=settings()['parent_updates'],
          stream=seed(q['id'],'A_stream'),directory=directory)
    return put(path,dict(query=q,fit=r,qualified=utility(r['curves'][-1]['metrics'])>=.85))

def initial(q,parent,action,task='B'):
    m,_=restore(parent);m.add_task(task,'A')
    if action['program'] is not None:
        m.install('Q1',action['program'],seed=seed(q['id'],'init',action['id']))
    m.configure('isolate',task,'Q1');return m

def candidate_job(q,parent,action):
    directory=ART/'candidates'/q['id']/action['id'];path=directory/'result.json'
    if path.exists():return load_json(path)
    m=initial(q,parent,action)
    try:
        r=fit(m,'B',panel(q,'B','train'),{d:panel(q,'B','inner',d) for d in (1,2)},
              updates=settings()['updates'],stream=seed(q['id'],'B_stream'),directory=directory,
              alternate=panel(q,'B','train',2))
        result=dict(status='COMPLETE',id=action['id'],fit=r,utility=utility(r['curves'][-1]['metrics']),
                    parameters=m.parameters_count())
    except FloatingPointError as e:
        result=dict(status='NONFINITE',id=action['id'],utility=0.,reason=str(e))
    return put(path,result)

def known_hashes(stages):
    h=set()
    for stage in stages:
        for p in sorted((ART/'banks'/stage).glob('*_RAW.json')):
            h.update(a['id'] for a in load_json(p)['bank'])
    return h

def bank_job(q,kind,library=None,forbidden=(),cache=None):
    path=ART/'banks'/q['stage']/f"{q['id']}_{kind}.json"
    if path.exists():return load_json(path)
    return put(path,generate(q,kind,library=library,forbidden=forbidden,cache=cache))

def experience_job(q):
    initialize_worker('cpu');path=ART/'experience'/f"{q['id']}.json"
    if path.exists():return load_json(path)
    if q['stage'] not in ('TRAIN','CAL'):raise ValueError('experience split')
    parent=parent_job(q);b=bank_job(q,'RAW',forbidden=known_hashes(['TRAIN']) if q['stage']=='CAL' else ())
    mm=menu(q,b['bank'],'BASE',training=True);by_id={a['id']:a for a in b['bank']}
    by_id['NOOP']=dict(id='NOOP',program=None)
    put(ART/'menus'/f"{q['id']}.json",mm)
    examples=[]
    for h in mm['ids']:
        a=by_id[h];r=candidate_job(q,parent['fit']['checkpoint'],a)
        examples.append({**a,'utility':r['utility'],'status':r['status']})
    return put(path,dict(query=q,parent=parent,examples=examples,menu=mm))

def select(ids,results,actions):
    viable=[h for h in ids if results[h]['status']=='COMPLETE']
    if 'NOOP' not in viable:raise RuntimeError('NOOP failed')
    cost=lambda h:0 if actions[h]['program'] is None else actions[h]['program']['cost']['resident_parameters']
    return min(viable,key=lambda h:(-results[h]['utility'],cost(h),h))

def continuation(q,action,result,name):
    directory=ART/'continuations'/q['id']/name;path=directory/'result.json'
    if path.exists():return load_json(path)
    m,_=restore(result['fit']['checkpoint'])
    inner={(t,d):panel(q,t,'inner',d) for t,d in (('A',1),('B',1),('B',2),('C',1))}
    acquired={f'{t}{d}':evaluate(m,t,{d:p}) for (t,d),p in inner.items() if t!='C'}
    m.add_task('C','A');m.configure('isolate','C')
    r=fit(m,'C',panel(q,'C','train'),{1:inner['C',1]},updates=settings()['subsequent_updates'],
          stream=seed(q['id'],'C_stream'),directory=directory/'fit')
    before={f'{t}{d}':evaluate(m,t,{d:p}) for (t,d),p in inner.items()}
    pruning=dict(attempted=False,removed=False)
    if 'Q1' in m.slots:
        fp=fingerprint(m);archive=m.remove('Q1')
        damaged={f'{t}{d}':evaluate(m,t,{d:p}) for (t,d),p in inner.items()}
        ok=[]
        for t,d in inner:
            b=before[f'{t}{d}'][str(d)]['intact'];a=damaged[f'{t}{d}'][str(d)]['intact']
            ok.append(a['accuracy']>=b['accuracy']-.005 and a['loss']<=b['loss']+.02)
        remove=all(ok);pruning=dict(attempted=True,removed=remove,before=before,damaged=damaged)
        if not remove:
            m.reactivate('Q1',archive);assert fingerprint(m)==fp,'rollback exactness'
    snapshot(directory/'final.json',m)
    return put(path,dict(query=q,policy=name,action=action['id'],acquired=acquired,fit=r,
                         pruning=pruning,final=str(directory/'final.json')))

def bridge(q,parent,action,name):
    directory=ART/'bridges'/q['id']/name;path=directory/'result.json'
    if path.exists():return load_json(path)
    m=initial(q,parent,action,task='O')
    r=fit(m,'O',panel(q,'O','train'),{1:panel(q,'O','inner')},updates=settings()['bridge_updates'],
          stream=seed(q['id'],'O_stream'),directory=directory)
    return put(path,dict(query=q,policy=name,action=action['id'],fit=r))

def evaluation_job(q):
    initialize_worker('cpu');path=ART/'contexts'/f"{q['id']}.json"
    if path.exists():return load_json(path)
    if q['stage']!='EVAL':raise ValueError('evaluation split')
    learned=load_json(ART/'learned/final.json');lib=load_json(ART/'learned/library.json')
    parent=parent_job(q);forbidden=known_hashes(['TRAIN','CAL']);cache={}
    banks={k:bank_job(q,k,lib,forbidden,cache) for k in FACTORIES}
    mm={};actions={'NOOP':dict(id='NOOP',program=None)}
    for b in banks.values():actions.update({a['id']:a for a in b['bank']})
    for policy in POLICIES:
        f,r=policy.split('_');bb=banks[f]['bank']
        pp=predictions(learned,q['layout'],bb,r) if r!='BASE' else None
        mm[policy]=menu(q,bb,r,pp,factory=f)
    put(ART/'menus'/f"{q['id']}.json",dict(query=q,menus=mm,learned_version=learned['version'],library_version=lib['version']))
    ids=sorted({h for v in mm.values() for h in v['ids']})
    results={h:candidate_job(q,parent['fit']['checkpoint'],actions[h]) for h in ids}
    selected={name:select(v['ids'],results,actions) for name,v in mm.items()}
    put(ART/'selections'/f"{q['id']}.json",dict(query=q,selected=selected))
    trajectories={name:continuation(q,actions[selected[name]],results[selected[name]],name) for name in CONTINUOUS}
    bridges={name:bridge(q,parent['fit']['checkpoint'],actions[selected[name]],name) for name in CONTINUOUS}
    bridges['NOOP']=bridge(q,parent['fit']['checkpoint'],actions['NOOP'],'NOOP')
    return put(path,dict(query=q,parent=parent,menus=mm,selected=selected,candidates=results,
                         continuations=trajectories,bridges=bridges))
