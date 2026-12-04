import time
import torch
from .learning import Predictor
from .common import TECH,seed,initialize,put

def benchmark():
    initialize();rows=[]
    for device in ('cpu','cuda'):
        if device=='cuda' and not torch.cuda.is_available():continue
        m=Predictor(0).to(device);rng=torch.Generator().manual_seed(seed('technical_benchmark'))
        x=torch.randn(816,308,generator=rng).to(device);y=torch.randn(816,generator=rng).to(device)
        opt=torch.optim.AdamW(m.parameters(),lr=.001,foreach=False)
        def step():opt.zero_grad(set_to_none=True);(m(x)-y).square().mean().backward();opt.step()
        for _ in range(25):step()
        if device=='cuda':torch.cuda.synchronize()
        start=time.perf_counter()
        for _ in range(400):step()
        if device=='cuda':torch.cuda.synchronize()
        sec=time.perf_counter()-start
        rows.append({'device':device,'seconds':sec,'steps':400,'steps_per_second':400/sec})
    return put(TECH/'benchmark.json',{'rows':rows,'selected':min(rows,key=lambda r:r['seconds'])['device'],
        'technical_random_only':True,'organism_workers':12,'organism_device':'cpu',
        'basis':'same tiny carrier and interpreter as GALAXY.4.5; existing CPU throughput calibration'})
