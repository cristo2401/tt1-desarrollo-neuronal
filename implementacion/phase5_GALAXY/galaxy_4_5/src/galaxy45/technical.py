import time
import torch
from .common import TECH,put,seed,initialize
from .learning import Refiner


def benchmark():
    initialize();rows=[]
    for device in ('cpu','cuda'):
        if device=='cuda' and not torch.cuda.is_available():continue
        m=Refiner(seed('technical')).to(device);rng=torch.Generator().manual_seed(seed('benchmark'))
        x=torch.randn(960,208,generator=rng).to(device);y=torch.randn(960,generator=rng).to(device)
        opt=torch.optim.AdamW(m.parameters(),lr=.001,foreach=False)
        def step():
            opt.zero_grad(set_to_none=True);(m(x)-y).square().mean().backward();opt.step()
        for _ in range(25):step()
        if device=='cuda':torch.cuda.synchronize()
        start=time.perf_counter()
        for _ in range(400):step()
        if device=='cuda':torch.cuda.synchronize()
        sec=time.perf_counter()-start
        rows.append({'device':device,'seconds':sec,'steps':400,'parameters':sum(p.numel() for p in m.parameters()),
                     'updates_per_second':400/sec})
    return put(TECH/'benchmark.json',{'measurements':rows,'selected':min(rows,key=lambda r:r['seconds'])['device'],
        'technical_random_data_only':True,'organism_device':'cpu','organism_workers':12,
        'organism_basis':'same runtime R1 calibration 5360.65 CPU updates/s vs 361 CUDA with two workers; small graphs'})
