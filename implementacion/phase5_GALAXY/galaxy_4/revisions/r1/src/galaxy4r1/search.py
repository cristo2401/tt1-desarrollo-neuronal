"""Bounded G/M/F intervention; the policy receives only train and inner outcomes."""
from itertools import product
import time

import torch
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.durability import load_json,worker_lock
from .common import ART,initialize_worker,put,seed
from .catalog import query
from .programs import Genome,root,mutate,row_for,check
from .probes import descriptor
from .experiment import arm,parent_job

FACTORS=tuple(''.join(v) for v in product(('G0','G1'),('M0','M1'),('F0','F1')))


def allocation(funnel):
    if funnel=='F0':return {'attempts':32,'short':64,'promote':256,'final':512,'budget':3072}
    if funnel=='F1':return {'attempts':8,'short':256,'promote':512,'final':512,'budget':3072}
    raise ValueError('funnel')


def promotion(items,rng):
    top=sorted(items,key=lambda x:(-x['inner'],x['index']))[:3]
    rest=[x for x in items if x not in top]
    if rest:
        i=int(torch.randint(len(rest),(),generator=rng));top.append({**rest[i],'audit_probability':1/len(rest)})
    return top


def search_job(payload):
    block,factor,method,device=payload;initialize_worker(device)
    if factor not in FACTORS or method not in ('walk','uniform','map'):raise ValueError('search treatment')
    grammar,mutation,funnel=factor[:2],factor[2:4],factor[4:]
    plan=allocation(funnel);directory=ART/'search'/block['id']/method/factor
    with worker_lock(directory/'.search.lock'):
        if(directory/'selection.json').exists():return load_json(directory/'selection.json')
        started=time.perf_counter()
        q=query(block);parent=parent_job((block,q,device))
        if not parent['qualified']:
            return put(directory/'selection.json',{'block':block['id'],'factor':factor,'method':method,'champion':None,
                       'nonchampion':None,'reason':'unqualified_parent','attempts':0,'valid':0,'updates':0,'qualified_parent':False})
        noop=arm(q,None,ART/'search'/block['id']/'NOOP',device,total=512)
        if noop['failure']:raise RuntimeError('NOOP failed: cannot interpret search')
        rng=torch.Generator().manual_seed(seed('search_proposals',block['id'],method))
        valid=[];seen=set();cells={};records=[];updates=0;last=None
        for i in range(plan['attempts']):
            path=directory/f'attempt_{i:03d}';source=None;trace=None;prob=None
            use_root=method=='uniform' or last is None
            if method=='map' and last is not None:use_root=bool(torch.rand((),generator=rng)<.2)
            if use_root:
                if i==0:
                    initial=torch.Generator().manual_seed(seed('common_root',block['id']))
                    g=root(initial,block['layout'],SearchStratum.CROSS_CALL_STATE,block['target'],grammar,common=True)
                else:g=root(rng,block['layout'],SearchStratum.CROSS_CALL_STATE,block['target'],grammar)
            else:
                source=last;parent_probability=1.
                if method=='map':
                    keys=sorted(cells);source=cells[keys[int(torch.randint(len(keys),(),generator=rng))]];parent_probability=1/len(keys)
                g,trace=mutate(Genome.from_dict(source['program']['builder']),rng,grammar,mutation)
                prob=trace['trajectory_probability']*parent_probability*(.8 if method=='map' else 1.)
            record={'index':i,'builder':g.to_dict(),'parent_sha256':None if source is None else source['program']['program_sha256'],
                    'mutation':trace,'trajectory_probability':prob,'canonical_probability':None,'reason':None,'program':None}
            if(path/'proposal.json').exists():
                stored=load_json(path/'proposal.json')
                for k in ('builder','parent_sha256','mutation','trajectory_probability'):
                    if stored[k]!=record[k]:raise ValueError('deterministic search replay diverged')
                record=stored
            else:
                try:
                    row=row_for(g,lineage=block['id'],origin={'factor':factor,'method':method,'index':i})
                    check(row,block['target'])
                    if row['program_sha256'] in seen:raise ValueError('duplicate consumes attempt')
                    record['descriptor']=descriptor(row);record['program']=row
                except(ValueError,TypeError,FloatingPointError) as e:record['reason']=str(e)
                put(path/'proposal.json',record)
            records.append({'index':i,'reason':record['reason'],'mutation':trace,'builder':g.to_dict()})
            if record['reason'] is not None:continue
            row=record['program'];seen.add(row['program_sha256'])
            r=arm(q,row,path/'fit',device,total=512,stop=plan['short']);updates+=r.get('updates',plan['short'])
            if r['failure']:continue
            item={'index':i,'program':row,'inner':r['horizons'][str(plan['short'])]['inner']['accuracy']}
            valid.append(item);last=item;cell=tuple(record['descriptor']['cell'])
            incumbent=cells.get(cell)
            def quality(x):return (x['inner'],-x['program']['cost']['forward_macs_per_example'],x['program']['program_sha256'])
            if incumbent is None or quality(item)>quality(incumbent):cells[cell]=item
        promoted=promotion(valid,torch.Generator().manual_seed(seed('promotion',block['id'],method,funnel)))
        long=[]
        for item in promoted:
            p=directory/f"attempt_{item['index']:03d}"/'fit'
            r=arm(q,item['program'],p,device,total=512,stop=plan['promote'])
            updates+=max(0,r.get('updates',plan['promote'])-plan['short'])
            if not r['failure']:long.append({**item,'long_inner':r['horizons'][str(plan['promote'])]['inner']['accuracy']})
        champion=min(long,key=lambda x:(-x['long_inner'],x['index'])) if long else None
        if champion and funnel=='F0':
            p=directory/f"attempt_{champion['index']:03d}"/'fit';r=arm(q,champion['program'],p,device,total=512)
            updates+=max(0,r.get('updates',512)-256)
            champion=None if r['failure'] else {**champion,'final_inner':r['horizons']['512']['inner']['accuracy']}
        elif champion:champion={**champion,'final_inner':champion['long_inner']}
        rest=[x for x in valid if champion is None or x['index']!=champion['index']]
        nonchampion=None
        if rest:
            rr=torch.Generator().manual_seed(seed('nonchampion',block['id'],method,factor))
            nonchampion={**rest[int(torch.randint(len(rest),(),generator=rr))],'selection_probability':1/len(rest)}
        if updates>3072:raise AssertionError('candidate budget exceeded')
        measured_seconds=0.
        for p in directory.glob('attempt_*/fit'):
            records_available=[(h,p/f'result_{h}.json') for h in (64,256,512) if(p/f'result_{h}.json').exists()]
            if records_available:
                latest=load_json(max(records_available)[1]);measured_seconds+=latest.get('seconds',0.)
        return put(directory/'selection.json',{'block':block['id'],'factor':factor,'method':method,
                    'champion':champion,'nonchampion':nonchampion,'attempts':plan['attempts'],'valid':len(valid),
                    'updates':updates,'reserved_updates':3072,'promoted':[x['index'] for x in promoted],
                    'measured_training_seconds':measured_seconds,'wall_seconds_this_invocation':time.perf_counter()-started,
                    'records':records,'cells':{str(k):v['index'] for k,v in cells.items()},
                    'generator_state':rng.get_state().tolist(),'qualified_parent':True,'outer_labels_used':False})
