import time
import torch
from .common import initialize, TECH, put, seed
from .learning import Predictor


def benchmark():
    initialize(); rows = []
    for device in ('cpu', 'cuda'):
        if device == 'cuda' and not torch.cuda.is_available():
            continue
        m = Predictor(0).to(device)
        rng = torch.Generator().manual_seed(seed('technical_benchmark'))
        x = torch.randn(800, 322, generator=rng).to(device)
        y = torch.randn(800, generator=rng).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=.001, foreach=False)
        def step():
            opt.zero_grad(set_to_none=True); (m(x)-y).square().mean().backward(); opt.step()
        for _ in range(25):
            step()
        if device == 'cuda':
            torch.cuda.synchronize()
        began = time.perf_counter()
        for _ in range(300):
            step()
        if device == 'cuda':
            torch.cuda.synchronize()
        seconds = time.perf_counter()-began
        rows.append({'device': device, 'seconds': seconds, 'steps': 300})
    return put(TECH/'benchmark.json', {'rows': rows, 'selected': min(rows, key=lambda r: r['seconds'])['device'],
        'organism_workers': 12, 'organism_device': 'cpu', 'technical_random_only': True,
        'organism_basis': 'same small interpreter/carrier; inherited CPU parallel calibration'})
