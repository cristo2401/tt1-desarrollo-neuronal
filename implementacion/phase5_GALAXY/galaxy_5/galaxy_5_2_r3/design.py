"""Immutable inputs, sampled blocks and counterfactual episodes for R3."""
from collections import Counter
from pathlib import Path
import hashlib
import random
import numpy as np
import torch
from galaxy4r1.programs import root, row_for, check
from galaxy52.data import Panel
from galaxy52r2.library import learn, tokens, from_tokens, portable
from galaxy52r2.features import probe
from galaxy52r2.data import paired, local, original
from galaxy35.common import put
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.durability import derived_seed, load_json
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter

ROOT = Path(__file__).resolve().parent
ART = ROOT / 'artifacts' / 'v2'
R2 = ROOT.parent / 'galaxy_5_2_r2'
FAMILIES = ('SET', 'GRID')
ROLES = ('raw', 'ordered', 'shuffled')
def seed(*parts):
    return derived_seed('GALAXY_52R3_20261129_V1', *parts)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def contexts(stage):
    return [dict(id=f'R3_{stage}_{rep}_{family}_{i:02d}', stage=stage, rep=rep,
                 layout=family, rule=i%2, channel=(i*7+3*rep)%40,
                 polarity=1 if (i//2)%2==0 else -1, noise=(.4,.65)[(i//2+rep)%2])
            for rep in range(3) for family in FAMILIES
            for i in range({'TRAIN':8, 'CAL':4, 'EVAL':8}[stage])]

def path_for(kind, q):
    return ART/kind/(q['id']+'.json')

def panel(q, task, role, delay=1, pairs=None):
    if task in ('A','C'): return local(q,task,role)
    if task=='O': return original(q,role)
    n=pairs or {'train':256,'inner':128,'outer':512}[role]
    p=paired(q,role,n,delay)
    x=p.x.clone()
    # Move the entire cue channel (blank on later calls) so no second copy survives.
    channel=q['channel']
    if channel: x[:,:,:,[0,channel]]=x[:,:,:,[channel,0]].clone()
    x.mul_(q['noise']/.5)
    x[:,:,:,47]=p.x[:,:,:,47]
    pattern=torch.ones(8)
    if q['layout']=='GRID':
        pattern=torch.tensor(([1]*4+[-1]*4) if q['rule']==0 else [1,1,-1,-1]*2)
    elif q['rule']==1:
        pattern=torch.zeros(8); pattern[[1,6]]=1
    sign=(2*p.y[:,-1]-1)*q['polarity']
    x[:,0,:,channel]=sign[:,None]*pattern
    return Panel(x,p.y,True,role)

def libraries():
    files=sorted((R2/'artifacts/experience').glob('*TRAIN*.json'))
    manifest=load_json(R2/'auditor_artifacts/delivery_manifest.json')['files']
    assert len(files)==24 and all(sha(p)==manifest[str(p)] for p in files)
    groups=[[] for _ in range(3)]; owner={}
    for family in FAMILIES:
        paths=[p for p in files if f'_{family}_' in p.name]
        random.Random(seed('discovery',family)).shuffle(paths)
        for i,p in enumerate(paths):
            exp=load_json(p); rep=i%3
            exp['examples']=[e for e in exp['examples'] if e['program'] is not None and
                             owner.setdefault(e['id'],rep)==rep]
            groups[rep].append(exp)
    for q in discovery_contexts():
        experience=load_json(path_for('discovery_experience',q))
        rep=q['rep']
        selected=[e for e in experience['examples'] if owner.setdefault(e['id'],rep)==rep]
        groups[rep].append(dict(query={**q,'stage':'TRAIN'},examples=selected))
    for rep,group in enumerate(groups):
        lib=learn(group)
        for family in FAMILIES:
            assert usable(lib,family), (rep,family,'no eligible learned macros')
        put(ART/'libraries'/f'{rep}.json',lib)
    put(ART/'sources.json',dict(hashes=sorted(owner),experience={p.name:sha(p) for p in files}))

def discovery_contexts():
    return [dict(q,id=q['id'].replace('TRAIN','DISCOVERY'),stage='DISCOVERY') for q in contexts('TRAIN')]

def usable(lib,family):
    return [m for m in lib['families'][family]['macros'] if
            len({str(t) for t in m['tokens']})>1 and all(t['gene']['kind']!='LINEAR' for t in m['tokens'])]

def bank_job(args):
    q,forbidden=args; path=path_for('banks',q)
    if path.exists():return load_json(path)
    macros=usable(load_json(ART/'libraries'/f"{q['rep']}.json"),q['layout'])
    generator=torch.Generator().manual_seed(seed(q['id'],'root'))
    rand=random.Random(seed(q['id'],'opportunities'))
    reject=Counter(); triples=[]; seen=set()
    for attempt in range(6000):
        base=root(generator,q['layout'],SearchStratum.CROSS_CALL_STATE,768,'G1')
        parent=tokens(base); site=rand.randrange(len(parent)+1)
        m=rand.choices(macros,weights=[v['score'] for v in macros])[0]
        ordered=m['tokens']; shuffled=rand.sample(ordered,len(ordered))
        if shuffled==ordered or not portable(shuffled):
            reject['shuffle']+=1;continue
        try:
            rows=[]
            for insert in ([],ordered,shuffled):
                program=from_tokens(q['layout'],parent[:site]+insert+parent[site:])
                row=row_for(program,lineage=q['id'],origin={'site':site,'attempt':attempt})
                check(row); rows.append(row)
            hashes={r['program_sha256'] for r in rows}
            if hashes.intersection(seen|forbidden):reject['duplicate_or_prior']+=1;continue
            init=seed(q['id'],'triplet',len(triples))
            modules=[BatchedCheckInterpreter(check(r),initialization_seed=init) for r in rows]
            weights=modules[0].state_dict()
            if any(weights.keys()!=m1.state_dict().keys() or
                   any(not torch.equal(w,m1.state_dict()[k]) for k,w in weights.items()) for m1 in modules[1:]):
                reject['weight_mismatch']+=1;continue
            behaviors=[probe(r) for r in rows]
        except (TypeError,ValueError,FloatingPointError) as err:
            reject[type(err).__name__]+=1;continue
        triples.append(dict(site=site,fraction=site/len(parent),macro=m['id'],init=init,
                            arms=[dict(row=r,signature=b['vector'],live=b['live']) for r,b in zip(rows,behaviors)]))
        seen.update(hashes)
        if len(triples)==12:break
    if len(triples)!=12:raise RuntimeError((q['id'],reject))
    return put(path,dict(query=q,triples=triples,rejects=dict(reject),attempts=attempt+1))
