import copy
from collections import Counter
import numpy as np
import torch
from galaxy4r1.programs import Genome,root,row_for,check,mutate,UNARY
from galaxy4dna.construction import enumerate_actions
from galaxy45.construction import full_features,converted,physical_key,validate as old_validate
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.durability import load_json
from .common import ART,put,seed,digest,settings

def fresh_root(q,role):
    rng=torch.Generator().manual_seed(seed(q['id'],role))
    for attempt in range(2000):
        try:
            g=root(rng,q['layout'],SearchStratum.CROSS_CALL_STATE,768,'G0')
            r=row_for(g,lineage=q['id'],origin={'role':role,'attempt':attempt});check(r,768);return r
        except (ValueError,TypeError):continue
    raise RuntimeError('root attempts exhausted')

def encode(row):
    if row is None:return [0.]*80
    # Two fixed slots per locus; empty edges must not shift later attributes.
    inner=[]
    for edge in row['builder']['edges']:
        inner += [(UNARY.index(op)+1)/len(UNARY) for op in edge]+[0.]*(2-len(edge))
    return full_features(row)+inner+[0.]*(32-len(inner))

def menu(parent,first=None):
    source=parent['source'] if first is None or first['program'] is None else first['program']
    prefix=[] if first is None or first['program'] is None else first['edits']
    path=ART/'menus'/parent['query']['id']/(digest([source['program_sha256'],prefix])+'.json')
    if path.exists():return load_json(path)
    raw=enumerate_actions(source)
    raw['actions']=[converted(a,parent,prefix) for a in raw['actions'] if a['site']=='PRE_BODY' and a['plasticity']=='ALL']
    return put(path,raw)

def make_action(parent,row,trace):
    a={'action':'ADD_Q','program':row,'edit':None,'edits':[], 'trace46':trace,
       'root_hash':parent['source']['program_sha256'],'parent_hash':parent['parent_hash'],
       'site':'PRE_BODY','plasticity':'ALL'}
    a['id']=physical_key(a);return a

def validate(parent,a):
    if 'trace46' not in a:return old_validate(parent,a)
    if a['parent_hash']!=parent['parent_hash'] or a['root_hash']!=parent['source']['program_sha256']:
        raise ValueError('stale parent')
    if a['id']!=physical_key(a) or a['site']!='PRE_BODY' or a['plasticity']!='ALL':raise ValueError('action contract')
    # Replay exactly the declared pseudorandom construction, including rejected attempts.
    rng=torch.Generator().manual_seed(a['trace46']['seed'])
    g=Genome.from_dict(parent['source']['builder'])
    traces=[]
    for _ in range(2):g,t=mutate(g,rng,'G1','M1');traces.append(t)
    r=row_for(g,lineage=parent['query']['id'],origin={})
    if r['program_sha256']!=a['program']['program_sha256'] or traces!=a['trace46']['mutations']:
        raise ValueError('mutation replay mismatch')
    check(a['program'])

def pool(parent):
    q=parent['query'];path=ART/'pools'/(q['id']+'.json')
    if path.exists():return load_json(path)
    actions=menu(parent)['actions'];noop=actions[0];available=actions[1:]
    rng=torch.Generator().manual_seed(seed(q['id'],'local_sample'))
    ix=torch.randperm(len(available),generator=rng)[:8].tolist()
    local=[available[i] for i in ix]
    bank={};reject=Counter();attempts=[]
    for attempt in range(settings()['bank_attempts']):
        s=seed(q['id'],'diverse',attempt);rng=torch.Generator().manual_seed(s)
        try:
            g=Genome.from_dict(parent['source']['builder']);ts=[]
            for _ in range(2):g,t=mutate(g,rng,'G1','M1');ts.append(t)
            row=row_for(g,lineage=q['id'],origin={'attempt':attempt});check(row)
            if row['program_sha256'] in bank:reject['duplicate']+=1;continue
            a=make_action(parent,row,{'seed':s,'mutations':ts,'attempt':attempt});bank[row['program_sha256']]=a
        except (ValueError,TypeError) as e:reject[str(e)]+=1
        if len(bank)>=settings()['bank_size']:break
    ordered=[bank[h] for h in sorted(bank)]
    if min(len(local),len(ordered))<8:raise RuntimeError('insufficient distinct candidates')
    vectors=np.array([encode(a['program']) for a in ordered]);chosen=[0]
    for _ in range(7):
        distances=np.abs(vectors[:,None,:]-vectors[chosen][None,:,:]).mean(2).min(1)
        distances[chosen]=-1;chosen.append(int(distances.argmax()))
    return put(path,{'query':q,'LOCAL':local,'DIVERSE':[ordered[i] for i in chosen],'NOOP':noop,
        'bank':ordered,'attempts':attempt+1,'rejections':dict(reject),
        'local_conditional_probabilities':[1/(len(available)-j) for j in range(8)],
        'diverse_probability':'unknown after rejection/deduplication/greedy selection; no IPW',
        'selection':'outcome-blind farthest first; lexical physical hash tie break'})

def features(parent,a,r,n,kind):
    from galaxy45.experiment import response
    row=a['program'];c={} if row is None else row['cost']
    costs=[float(c.get(k,0))/scale for k,scale in (
        ('resident_parameters',3072),('forward_macs_per_example',50000),
        ('persistent_state_bytes_per_example',4096),('peak_activation_bytes_per_example',65536))]
    costs += [float(row is not None),float(bool(row and any(row['builder']['edges'])))]
    out=encode(row)+encode(parent['P'])+encode(parent['source'])+costs+parent['context'][:22]
    snap=response(r,n,256,a);curve=response(r,n,64,a)+response(r,n,128,a)
    func=r['functional']
    if kind=='BLIND':snap=[0.]*12
    if kind not in ('CURVE','FUNCTIONAL'):curve=[0.]*24
    if kind!='FUNCTIONAL':func=[0.]*4
    out+=snap+curve+func
    if len(out)!=308 or not np.isfinite(out).all():raise ValueError('feature contract')
    return out
