from __future__ import annotations

import concurrent.futures as cf
import multiprocessing as mp
import time

from neurodev_galaxy2.durability import load_json
from galaxy35.common import resource_guard

from .common import ART, METHODS, put, session, verify, require_gate, initialize_worker
from .catalog import queries, query_key
from .experiment import parent_job, arm, arm_job, transfer_specs
from .factory import search_job
from .analysis import analyze


def discovery_noop(payload):
    block,device=payload
    initialize_worker(device)
    q=queries(block,discovery=True)[0]
    parent=parent_job((block,q,device))
    if not parent['qualified']: return {'skipped':'unqualified'}
    return arm(q,None,ART/'factory'/block['id']/'NOOP',device,exterior=False)


def dispatch(fn,tasks,workers,stop,label):
    if not tasks:return True
    with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        pending={};iterator=iter(tasks);done=0;exhausted=False
        while pending or not exhausted:
            if stop():exhausted=True
            while not exhausted and len(pending)<workers:
                resource_guard(ART)
                try:t=next(iterator)
                except StopIteration:exhausted=True;break
                pending[pool.submit(fn,t)]=t
            if not pending:break
            ready,_=cf.wait(pending,timeout=1,return_when=cf.FIRST_COMPLETED)
            for fut in ready:
                fut.result();del pending[fut];done+=1
                if done==1 or done%12==0 or done==len(tasks):
                    print(f'{label} {done}/{len(tasks)}',flush=True)
        return done==len(tasks)


def bridge(stage='pilot',seconds=7200):
    verify()
    if stage not in ('pilot','development'):raise ValueError('stage')
    if stage=='development':require_gate('pilot')
    catalog=load_json(ART/'catalog.json')
    blocks=[b for b in catalog['blocks'] if stage!='pilot' or b['pilot']]
    bench=load_json(ART/'hardware_benchmark.json')
    device,workers=bench['selected']['device'],bench['selected']['workers']
    with session(stage,seconds) as stop:
        parent_tasks={}
        for b in blocks:
            for q in queries(b)+queries(b,discovery=True):
                k=query_key(q,parent=True)
                if not (ART/'parents'/k/'result.json').exists():parent_tasks[k]=(b,q,device)
        if not dispatch(parent_job,list(parent_tasks.values()),workers,stop,'parents'):return {'status':'PAUSED'}
        tasks=[(b,device) for b in blocks if not (ART/'factory'/b['id']/'NOOP/result.json').exists()]
        if not dispatch(discovery_noop,tasks,workers,stop,'search NOOP'):return {'status':'PAUSED'}
        tasks=[(b,m,device) for b in blocks for m in METHODS if not (ART/'factory'/b['id']/m/'selection.json').exists()]
        if not dispatch(search_job,tasks,workers,stop,'factory'):return {'status':'PAUSED'}
        tasks=[];all_refs=[]
        for b in blocks:
            selections=[]
            for m in METHODS:selections+=load_json(ART/'factory'/b['id']/m/'selection.json')['selected']
            specs,refs=transfer_specs(b,selections);all_refs+=refs
            for q,row,path,count in specs:
                from pathlib import Path
                parent=load_json(ART/'parents'/query_key(q,parent=True)/'result.json')
                if parent['qualified'] and not (Path(path)/'result.json').exists():
                    tasks.append((q,row,path,device,count))
        put(ART/f'{stage}_references.json',{'references':all_refs})
        if not dispatch(arm_job,tasks,workers,stop,'transfer twins'):return {'status':'PAUSED'}
        put(ART/f'{stage}_completed.json',{'blocks':[b['id'] for b in blocks],'device':device})
        return analyze(blocks,stage)
