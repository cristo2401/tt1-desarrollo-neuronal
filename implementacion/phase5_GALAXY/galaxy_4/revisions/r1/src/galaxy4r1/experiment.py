from __future__ import annotations

import copy
from pathlib import Path

import torch
from galaxy2_r14.core import LinearAnchor
from galaxy35.training import fit,measure
from neurodev_galaxy2.arena import Mechanism,MechanisticDataset,ArenaSplit
from neurodev_galaxy2.durability import derived_seed,load_json,load_checkpoint,save_checkpoint,worker_lock
from neurodev_galaxy2.twins import module_sha256
from .common import ART,initialize_worker,put,seed,settings,guard
from .catalog import key,seeds
from .programs import verified,check
from .runtime import Carrier,restore,assert_neutral_episode


def data_for(q,*,outer=False):
    s=seeds(q)['data'];cfg=settings();anchor=derived_seed(s,'anchor');layout=q['layout']
    d={role:LinearAnchor(anchor,role,n,layout) for role,n in
       [('a_train',cfg['pretrain_train_examples']),('a_qual',cfg['qualification_examples'])]+
       ([('a_eval',cfg['evaluation_examples'])] if outer else [])}
    roles=[('b_train',ArenaSplit.SEARCH_TRAIN),('b_qual',ArenaSplit.SEARCH_INNER)]+([('b_eval',ArenaSplit.POSTFREEZE_ECOLOGY)] if outer else [])
    for role,split in roles:
        d[role]=MechanisticDataset(Mechanism(q['mechanism']),split,seed=derived_seed(s,'B'),
                                   examples=cfg['adaptation_train_examples'] if role=='b_train' else cfg['evaluation_examples'])
    return d


def parent_path(q):return ART/'parents'/key(q,parent=True)


def parent_job(payload):
    block,q,device=payload;initialize_worker(device);guard(device);directory=parent_path(q)
    if(directory/'result.json').exists():
        r=load_json(directory/'result.json')
        if r['P_hash']!=block['P']['program_sha256']:raise ValueError('cached parent changed')
        return r
    with worker_lock(directory/'.lock'):
        if(directory/'result.json').exists():return load_json(directory/'result.json')
        s=seeds(q);data=data_for(q)
        model=Carrier(s['host'],layout=q['layout']).install('P',block['P'],seed=seed('P',block['P']['program_sha256'],q['init']))
        r={'query':q,'P_hash':block['P']['program_sha256'],'qualified':False,'failure':None}
        try:
            r['training']=fit(model,data['a_train'],data['a_qual'],updates=256,seed=s['A'],directory=directory,device=device,cfg=settings())
            r['qualification']=measure(model,data['a_qual'],torch.device(device));r['qualified']=r['qualification']['accuracy']>=.85
            r['checkpoint_hash']=module_sha256(model);r['panels']={k:v.manifest() for k,v in data.items()}
        except FloatingPointError as e:r['failure']=str(e)
        return put(directory/'result.json',r)


def parent_for(q,device):
    d=parent_path(q);r=load_json(d/'result.json')
    if not r['qualified']:raise ValueError('unqualified parent')
    m,s=restore(d/'checkpoint.json',device)
    if s['update']!=256 or set(m.slots)!= {'P'}:raise ValueError('parent identity')
    return m


def arm(q,row,directory,device='cpu',*,static_count=None,total=1024,stop=None):
    directory=Path(directory);stop=total if stop is None else stop
    if total not in (256,512,1024) or not 0<stop<=total:raise ValueError('horizon')
    horizons=[h for h in (64,256,512,1024) if h<=total]
    identity={'query':q,'program':row,'static_count':static_count,'total':total,'device':device}
    out=directory/f'result_{stop}.json'
    if out.exists():
        r=load_json(out)
        if r['identity']!=identity:raise ValueError('cached arm identity changed')
        return r
    with worker_lock(directory/'.lock'):
        put(directory/'identity.json',identity)
        if out.exists():
            r=load_json(out)
            if r['identity']!=identity:raise ValueError('cached arm identity changed')
            return r
        guard(device);parent=parent_for(q,device);data=data_for(q);model=copy.deepcopy(parent);model.q_site=q['q_site']
        if row is not None:
            check(row);model.install('Q',row if static_count is None else None,
                seed=seed('Q',q['block'],q['role'],row['program_sha256'],q['init']),static_count=static_count)
        elif static_count is not None:raise ValueError('static control needs a source identity')
        r={'identity':identity,'parent_hash':module_sha256(parent),'failure':None}
        try:
            x=data['b_train'].device_tensors(torch.device(device))[0][:32]
            calls=(x.reshape(-1,2,8,48)[:,0],x.reshape(-1,2,8,48)[:,1]) if data['b_train'].mechanism.episodic else (x[:16],x[16:])
            r['neutrality']=assert_neutral_episode(parent,model,calls)
            checkpoint=directory/'checkpoint.json'
            saved=load_checkpoint(checkpoint,device=torch.device('cpu')) if checkpoint.exists() else None
            if saved is not None and saved['update']>=stop:
                if not(directory/f'horizon_{stop}.json').exists() and saved['update']==stop:
                    save_checkpoint(directory/f'horizon_{stop}.json',saved)
                s=load_checkpoint(directory/f'horizon_{stop}.json',device=torch.device('cpu'))
                if s['update']!=stop:raise ValueError('recovered horizon mismatch')
                r['training']={'status':'RECOVERED_COMPLETED_HORIZON','update':stop}
            else:
                r['training']=fit(model,data['b_train'],data['b_qual'],updates=total,seed=seeds(q)['B'],directory=directory,
                                  device=device,cfg=settings(),horizons=horizons,pause_after=stop if stop<total else None)
                s=load_checkpoint(checkpoint,device=torch.device('cpu'))
            r.update(horizons=s['horizons'],updates=s['update'],seconds=s['seconds'],examples=s['examples'],writes=s['writes'])
        except FloatingPointError as e:r['failure']=str(e)
        if module_sha256(parent)!=r['parent_hash']:raise AssertionError('parent mutated')
        return put(out,r)


def arm_job(payload):
    q,row,directory,device,count,total,stop=payload;initialize_worker(device)
    return arm(q,row,directory,device,static_count=count,total=total,stop=stop)


def control_specs(row):
    c=verified(row).cost
    return {'PARAM':c.resident_parameters,'MAC':c.forward_macs_per_example//8 if c.forward_macs_per_example%8==0 else None}
