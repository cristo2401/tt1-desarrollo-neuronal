import time
import torch
from galaxy35.common import initialize
from .common import TECH, put, seed
from .learning import Policy


def benchmark():
    initialize()
    rows = []
    for device in ('cpu', 'cuda'):
        if device == 'cuda' and not torch.cuda.is_available():
            continue
        model = Policy(78, 118, seed('technical', 'controller')).to(device)
        model.freeze_prior()
        rng = torch.Generator().manual_seed(seed('technical', 'benchmark'))
        a = torch.randn(408, 78, generator=rng).to(device)
        c = torch.randn(408, 118, generator=rng).to(device)
        y = torch.randn(408, generator=rng).to(device)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001, foreach=False)
        def step():
            optimizer.zero_grad(set_to_none=True)
            (model(a, c)-y).square().mean().backward(); optimizer.step()
        for _ in range(25):
            step()
        if device == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(400):
            step()
        if device == 'cuda':
            torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        rows.append({'device': device, 'seconds': elapsed, 'steps': 400, 'steps_per_second': 400/elapsed,
                     'parameter_count': sum(p.numel() for p in model.parameters())})
    return put(TECH/'benchmark.json', {'measurements': rows, 'selected': min(rows,key=lambda x:x['seconds'])['device'],
        'organism_device': 'cpu', 'organism_workers': 12,
        'organism_basis': 'R1 same-day 5360.65 CPU updates/s versus 361 CUDA with 2 workers',
        'technical_synthetic_data_only': True, 'accuracy_not_used': True})
