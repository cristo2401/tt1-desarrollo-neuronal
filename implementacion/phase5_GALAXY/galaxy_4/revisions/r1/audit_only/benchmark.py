"""Fresh representative engineering workloads; never shared with the scientific search."""
import concurrent.futures as cf
import multiprocessing as mp
import time

import torch
from galaxy2_r14.core import panels
from galaxy35.training import fit
from galaxy4r1.common import ROOT,ART,initialize_worker,put,settings,seed,guard
from galaxy4r1.runtime import Carrier
from galaxy4r1.programs import row_for,Genome
from .fixtures import witness


def job(payload):
    run,i,device=payload;initialize_worker(device);guard(device)
    layout=('SET','SEQUENCE','GRID')[i%3]
    family=('hidden_projection','state','pairs','composition')[i%4]
    if family=='pairs' and layout=='SEQUENCE':layout='SET'
    g=witness(family,layout,i)
    if i%2==0:g=Genome.legacy(g.base)
    row=row_for(g,lineage='technical_only',origin='sealed_benchmark')
    model=Carrier(seed('technical','bench','host',i),layout=layout).install('Q',row,seed=seed('technical','bench','Q',i))
    d=panels(seed('technical','bench','data',i),settings()['pilot_mechanisms'][layout][i%2],settings())
    directory=ROOT/'technical_artifacts'/run/str(i)
    if(directory/'checkpoint.json').exists():raise RuntimeError('benchmark must not reuse completed fits')
    start=time.perf_counter()
    r=fit(model,d['b_train'],d['b_qual'],updates=256,seed=seed('technical','bench','fit',i),
          directory=directory,device=device,cfg=settings(),horizons=[64,256])
    return {'seconds':time.perf_counter()-start,'peak_cuda_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else 0,
            'bytes':sum(p.stat().st_size for p in directory.rglob('*') if p.is_file()),
            'updates':r['updates'],'family':family,'grammar':'G0' if i%2==0 else 'G1'}


def run():
    measurements=[];started=time.perf_counter()
    for device,workers in [('cpu',4),('cpu',8),('cpu',12),('cuda',1),('cuda',2)]:
        label=f'{device}_{workers}';guard(device)
        with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
            pool.map # each warm run is consumed to ensure completion
            warm=list(pool.map(job,[(label+'_warm',i,device) for i in range(workers)]))
            start=time.perf_counter();rows=list(pool.map(job,[(label+'_measured',i,device) for i in range(12)]));elapsed=time.perf_counter()-start
        r={'device':device,'workers':workers,'seconds_for_12x256':elapsed,'updates_per_second':12*256/elapsed,
           'peak_cuda_bytes':max(x['peak_cuda_bytes'] for x in rows),'bytes_per_fit':sum(x['bytes'] for x in rows)/12,
           'cache_hits':0,'labels_used_for_choice':False,'measured_jobs':rows}
        measurements.append(r);print({k:v for k,v in r.items() if k!='measured_jobs'},flush=True)
    selected=max(measurements,key=lambda x:x['updates_per_second'])
    # Conservative whole-bank maximum, counting distinct PARAM and MAC before actual deduplication.
    maximum_updates=24*256+(768+1536+24)*1024
    estimated=maximum_updates/selected['updates_per_second']
    return put(ART/'hardware_benchmark.json',{'measurements':measurements,'selected':selected,'seconds':time.perf_counter()-started,
                'B_worst_case_updates':maximum_updates,'B_linear_estimated_seconds':estimated,
                'B_estimate_with_2x_margin_seconds':2*estimated,'fits_budget_with_margin':2*estimated<7200,
                'not_a_guarantee':True,'technical_sources_and_checkpoints_excluded_from_search':True})


if __name__=='__main__':run()
