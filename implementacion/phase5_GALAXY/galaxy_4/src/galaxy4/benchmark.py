from __future__ import annotations

import concurrent.futures as cf
import multiprocessing as mp
import time

import torch
from galaxy2_r14.core import panels
from galaxy35.training import fit
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.generation import ProgramGenome, Gene, GeneKind
from neurodev_galaxy2.r2_api import Layout

from .common import ART, initialize_worker, put, settings
from .runtime import PatchCarrier
from .programs import row_for


def technical_job(payload):
    name,i,device=payload
    initialize_worker(device)
    layout=('SET','SEQUENCE','GRID')[i%3]
    # Instrumentation-only motif, never exported into the search catalog.
    g=ProgramGenome(Layout(layout),SearchStratum.STATELESS,(Gene(GeneKind.LINEAR,8),Gene(GeneKind.TANH)))
    model=PatchCarrier(44080+i,layout=layout).install('P',row_for(g,lineage='technical_only'),seed=44090+i)
    data=panels(44070+i,settings()['pilot_mechanisms'][layout][i%2],settings())
    result=fit(model,data['b_train'],data['b_qual'],updates=256,seed=44060+i,
               directory=ART/'technical'/name/str(i),device=device,cfg=settings())
    return {'seconds':result['seconds'],'device':device,
            'peak_cuda':torch.cuda.max_memory_allocated() if device=='cuda' else 0}


def benchmark():
    measurements=[]
    for device,workers in [('cpu',4),('cpu',8),('cpu',12),('cuda',1),('cuda',2)]:
        if device=='cuda':
            if not torch.cuda.is_available():continue
            free,_=torch.cuda.mem_get_info()
            if free < 8*2**30:continue
        with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
            # Warm workers with a real full run; timings after this exclude process creation.
            warm=list(pool.map(technical_job,[(f'{device}_{workers}_warm',i,device) for i in range(workers)]))
            started=time.perf_counter()
            records=list(pool.map(technical_job,[(f'{device}_{workers}_measured',i,device) for i in range(12)]))
            elapsed=time.perf_counter()-started
        row={'device':device,'workers':workers,'seconds_for_12':elapsed,
             'arms_per_second':12/elapsed,'peak_cuda':max(r['peak_cuda'] for r in records),
             'warm_runs':len(warm),'labels_used_for_choice':False}
        measurements.append(row);print(row,flush=True)
    selected=max(measurements,key=lambda r:r['arms_per_second'])
    return put(ART/'hardware_benchmark.json',{'measurements':measurements,'selected':selected,
               'technical_data_excluded_from_science':True})
