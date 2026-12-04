import time
import torch
from .common import initialize, TECH, put, seed
from .data import initial, fresh_root


def benchmark():
    initialize(); rows = []
    q = {'id': 'R2_technical_benchmark', 'layout': 'GRID', 'mechanism': 'GRID_MULTISCALE', 'split': 'technical'}
    p = fresh_root(q, 'P'); rng = torch.Generator().manual_seed(seed('benchmark'))
    inputs = torch.randn(32, 8, 48, generator=rng); labels = torch.randint(2, (32,), generator=rng)
    for device in ('cpu', 'cuda'):
        if device == 'cuda' and not torch.cuda.is_available():
            continue
        m = initial(q, p).to(device); x = inputs.to(device); y = labels.to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=.0007, foreach=False)
        def step():
            opt.zero_grad(set_to_none=True); z, _, _ = m(x, {})
            torch.nn.functional.cross_entropy(z, y).backward(); opt.step()
        for _ in range(20):
            step()
        if device == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(200):
            step()
        if device == 'cuda':
            torch.cuda.synchronize()
        rows.append({'device': device, 'seconds': time.perf_counter()-start, 'steps': 200})
    return put(TECH/'benchmark.json', {'rows': rows, 'fastest_single_stream': min(rows, key=lambda r: r['seconds'])['device'],
        'selected': 'cpu', 'workers': 12, 'reason': 'small independent carriers, CPU parallelism; no new predictor training',
        'technical_random_only': True})
