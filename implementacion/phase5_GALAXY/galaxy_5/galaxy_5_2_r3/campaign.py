import concurrent.futures as cf
import multiprocessing as mp
import os, sys, time
from functools import partial
import numpy as np
import torch
from neurodev_galaxy2.durability import worker_lock
from design import ROOT,R2,ART,contexts,put,seed,load_json,path_for,sha,bank_job,libraries
from phenotype import parent_job,long_job,audit_job
from screen import screen_job
from selector import train_and_choose

def init():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False

def parallel(fn,items):
    with cf.ProcessPoolExecutor(12,mp_context=mp.get_context('spawn'),initializer=init) as executor:
        for i,_ in enumerate(executor.map(fn,items),1):
            if i%12==0:print(fn.__name__,i,'/',len(items),flush=True)

def files_digest(paths):
    return {str(p):sha(p) for p in sorted(paths)}

def freeze():
    prev=load_json(R2/'artifacts/freeze.json')
    assert all(sha(p)==h for p,h in prev['files'].items())
    paths=list(ROOT.glob('*.py'))+[ROOT/'PROTOCOL.md',ROOT/'run.sh']
    return put(ART/'protocol_seal.json',dict(files=files_digest(paths),dependencies=prev['files'],
        python=sys.version,torch=str(torch.__version__),numpy=np.__version__,cuda=torch.version.cuda,
        benchmark=sha(ART/'benchmark.json')))

def check_seal(name):
    r=load_json(ART/(name+'.json'))
    for group in ('files','dependencies'):
        for p,h in r.get(group,{}).items():assert sha(p)==h,p

def benchmark():
    from design import panel
    from galaxy4r1.programs import root,row_for
    from neurodev_galaxy2.contracts import SearchStratum
    from galaxy50.runtime import Organism
    from screen import assay
    if (ART/'benchmark.json').exists():return load_json(ART/'benchmark.json')
    q=dict(id='TECH_ONLY_R3',layout='GRID',rule=0,polarity=1,channel=2,noise=.5)
    gen=torch.Generator().manual_seed(32)
    rows=[]
    while len(rows)<6:
        try: rows.append(row_for(root(gen,'GRID',SearchStratum.CROSS_CALL_STATE,768,'G1'),lineage='TECH',origin={}))
        except ValueError:continue
    bank=dict(triples=[dict(init=97,arms=[dict(row=r) for r in rows[i:i+3]]) for i in (0,3)])
    times={};results={}
    for dev in (('cpu','cuda') if torch.cuda.is_available() else ('cpu',)):
        times[dev]=[]
        for i in range(3):
            m=Organism(17,'GRID');start=time.perf_counter()
            out=assay(q,bank,m,dev)
            if dev=='cuda':torch.cuda.synchronize()
            times[dev].append(time.perf_counter()-start)
        results[dev]=out
    if 'cuda' in results:
        assert np.max(np.abs(np.asarray(results['cpu']['correct'])-results['cuda']['correct']))<=2
        assert np.allclose(results['cpu']['responses'],results['cuda']['responses'],atol=2e-4,rtol=2e-4)
    return put(ART/'benchmark.json',dict(seconds=times,selected=min(times,key=lambda k:min(times[k][1:])),
             gpu=torch.cuda.get_device_name(0) if 'cuda' in results else None,
             parity_counts={k:v['correct'] for k,v in results.items()}))

def build():
    from design import discovery_contexts
    from discovery import pool,experience
    discovery=discovery_contexts()
    parallel(pool,discovery);parallel(parent_job,discovery)
    for q in discovery:experience(q,load_json(ART/'benchmark.json')['selected'])
    libraries()
    forbidden=set(load_json(ART/'sources.json')['hashes'])
    for stage in ('TRAIN','CAL','EVAL'):
        qs=contexts(stage)
        parallel(bank_job,[(q,forbidden) for q in qs])
        for q in qs:
            b=load_json(path_for('banks',q))
            forbidden.update(a['row']['program_sha256'] for t in b['triples'] for a in t['arms'])
        parallel(parent_job,qs)

def screen_all(role,device):
    stages=('EVAL',) if role=='outer' else ('TRAIN','CAL','EVAL')
    for stage in stages:
        for i,q in enumerate(contexts(stage),1):
            screen_job(q,role,device)
            if i%8==0:print('screen',role,stage,i,flush=True)
            if (ART/'STOP').exists():raise RuntimeError('STOP at context boundary')

def run():
    init();ART.mkdir(exist_ok=True,parents=True)
    with worker_lock(ART/'.lock'):
        if (ART/'complete.json').exists():
            check_seal('delivery');print('already completed');return
        bench=benchmark()
        if not (ART/'protocol_seal.json').exists():freeze()
        check_seal('protocol_seal')
        if not (ART/'choices_seal.json').exists():
            build();screen_all('inner',bench['selected']);train_and_choose()
            put(ART/'choices_seal.json',dict(files=files_digest(
                p for k in ('libraries','models','decisions','screen','banks') for p in (ART/k).glob('*.json'))))
        check_seal('choices_seal')
        if not (ART/'decision_seal.json').exists():
            parallel(long_job,contexts('EVAL'))
            put(ART/'decision_seal.json',dict(files=files_digest(
                [ART/'choices_seal.json']+list((ART/'fits').rglob('*pt'))+list((ART/'fits').rglob('*.json')))))
        check_seal('decision_seal')
        from controls import control_job
        screen_all('outer',bench['selected'])
        parallel(audit_job,contexts('EVAL'));parallel(control_job,contexts('EVAL'))
        from statistics_r3 import summarize
        summarize()
        check_seal('protocol_seal');check_seal('choices_seal');check_seal('decision_seal')
        targets=[p for p in ART.rglob('*') if p.is_file() and p.name not in ('.lock','delivery.json','complete.json')]
        put(ART/'delivery.json',dict(files=files_digest(targets)))
        check_seal('delivery')
        put(ART/'complete.json',dict(delivery_sha=sha(ART/'delivery.json'),contexts=48))

if __name__=='__main__':
    init()
    if sys.argv[1:] == ['bench']:ART.mkdir(exist_ok=True,parents=True);print(benchmark())
    else:run()
