from collections import Counter
from itertools import product

import torch
from galaxy35r1.catalog import temporal_probe
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.generation import GeneKind
from .common import ART,LAYOUTS,put,seed
from .programs import root,row_for,check,verified


def design(stage):
    if stage not in ('B','C','D'):raise ValueError('stage')
    return [{'id':f'{stage}_{layout}_{pool}_{i}','stage':stage,'layout':layout,
             'pool_type':('mixed','matched')[pool],'root':i,
             'p_category':('stateless','read_only','temporal')[(i+li+pool)%3],
             'p_parameters':(768,1536)[(i+li+pool)%2],
             'target':None if pool==0 else (768,1536)[(i+li)%2]}
            for li,layout in enumerate(LAYOUTS) for pool,i in product(range(2),range(4 if stage=='D' else 2))]


def prepare(stage):
    path=ART/f'catalog_{stage}.json'
    if stage=='D':
        from .common import require
        require('C')
        if not (ART/'chosen_correction.json').exists():raise RuntimeError('D correction must be frozen')
    if path.exists():return load_json(path)
    blocks=[];seen=set();rejections=Counter()
    for b in design(stage):
        rng=torch.Generator().manual_seed(seed('parent_root',b['id']))
        cat=b['p_category'];stratum=SearchStratum.STATELESS if cat=='stateless' else SearchStratum.CROSS_CALL_STATE
        for attempt in range(50000):
            try:
                g=root(rng,b['layout'],stratum,b['p_parameters'],'G0')
                if len(g.base.genes)<4:raise ValueError('short root')
                kinds={g.kind for g in g.base.genes}
                writes=GeneKind.WRITE_STATE in kinds;reads=bool(kinds&{GeneKind.ADD_STATE,GeneKind.MULTIPLY_STATE})
                if cat=='read_only' and(writes or not reads):raise ValueError('read category')
                if cat=='temporal' and not writes:raise ValueError('write category')
                row=row_for(g,lineage=b['id'],origin='new_outcome_blind_parent')
                check(row,b['p_parameters'])
                if row['program_sha256'] in seen:raise ValueError('duplicate root within stage')
                probe=temporal_probe(verified(row))
                if cat=='temporal' and not probe['temporal_transport']:raise ValueError('no temporal transport')
                if cat=='read_only' and min(x['injected_reset_rms'] for x in probe['measurements'])<1e-4:raise ValueError('no state sensitivity')
            except(ValueError,TypeError,FloatingPointError) as e:
                rejections[str(e)]+=1;continue
            row.update(proposal_index=attempt,temporal_probe=probe)
            blocks.append({**b,'P':row});seen.add(row['program_sha256']);break
        else:raise RuntimeError('outcome-blind parent factory exhausted')
    return put(path,{'stage':stage,'blocks':blocks,'rejections':dict(rejections),'outcomes_used':False})


def query(block,init=0,*,mechanism=None,site='PRE_BODY',role='discovery'):
    from .common import settings
    return {'block':block['id'],'stage':block['stage'],'layout':block['layout'],
            'mechanism':mechanism or settings()['pilot_mechanisms'][block['layout']][block['root']%2],
            'init':init,'q_site':site,'role':role}


def key(q,parent=False):
    return '__'.join(str(q[n]) for n in ('block','role','mechanism','init')+(() if parent else ('q_site',)))


def seeds(q):
    shared=(q['block'],q['role'],q['mechanism'])
    return {'data':seed(*shared,'data'),'host':seed(*shared,q['init'],'host'),
            'A':seed(*shared,q['init'],'A'),'B':seed(*shared,q['init'],'B')}


def prepare_bank():
    path=ART/'bank_B.json'
    if path.exists():return load_json(path)
    blocks=prepare('B')['blocks'];rows=[]
    for b in blocks:
        seen={'G0':set(),'G1':set()}
        for grammar,i in product(('G0','G1'),range(16)):
            rng=torch.Generator().manual_seed(seed('B',b['id'],'base_candidate',i))
            inner_rng=torch.Generator().manual_seed(seed('B',b['id'],'inner_candidate',i))
            record={'block':b['id'],'grammar':grammar,'index':i,'program':None,'reason':None,
                    'canonical_probability':None,'outcomes_used':False}
            try:
                g=root(rng,b['layout'],SearchStratum.CROSS_CALL_STATE,b['target'],grammar,inner_rng=inner_rng)
                row=row_for(g,lineage=b['id'],origin={'role':'B_bank','index':i,'grammar':grammar})
                check(row,b['target'])
                if row['program_sha256'] in seen[grammar]:raise ValueError('duplicate consumes attempt')
                seen[grammar].add(row['program_sha256']);record['program']=row
            except(ValueError,TypeError,FloatingPointError) as e:record['reason']=str(e)
            rows.append(record)
    return put(path,{'blocks':blocks,'attempts':rows,'outcomes_used':False,'attempt_count':384})
