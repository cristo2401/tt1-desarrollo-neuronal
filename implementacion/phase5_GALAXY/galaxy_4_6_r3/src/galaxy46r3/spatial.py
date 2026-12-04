"""Generic, label-free positional probes. No target channels or human motifs."""
import math
import torch
from galaxy4r1.programs import verified
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter
from neurodev_galaxy2.twins import module_sha256


def descriptor(row):
    rng = torch.Generator().manual_seed(462017)
    x = torch.randn(4, 8, 48, generator=rng)
    y = torch.randn(4, 8, 48, generator=rng)
    perturb = x.repeat(8, 1, 1)
    direction = torch.randn(48, generator=rng) * .1
    for t in range(8):
        perturb[t*4:(t+1)*4, t] += direction
    axes = [x.reshape(4, 2, 4, 48).flip(d).reshape_as(x) for d in (1, 2)]
    values = []
    for initialization in (462011, 462012, 462013):
        m = BatchedCheckInterpreter(verified(row), initialization_seed=initialization)
        before = module_sha256(m)
        with torch.no_grad():
            out = m(x, {}).output
            pooled = out.mean(1)
            response = m(perturb, {}).output.mean(1).reshape(8, 4, 48)-pooled
            position = float((response-response.mean(0)).square().mean().sqrt())/.1
            axis = [float((m(a, {}).output.mean(1)-pooled).square().mean().sqrt()) for a in axes]
            nonlinear = float((m(x+y, {}).output-m(x, {}).output-m(y, {}).output+m(torch.zeros_like(x), {}).output).square().mean().sqrt())
            rms = float(out.square().mean().sqrt())
        m.zero_grad(set_to_none=True)
        contrast = m(axes[0], {}).output.mean(1)-m(x, {}).output.mean(1)
        contrast2 = m(axes[1], {}).output.mean(1)-m(x, {}).output.mean(1)
        loss = contrast.square().mean()+contrast2.square().mean()
        grad = 0.
        if list(m.parameters()) and loss.requires_grad:
            loss.backward()
            grad = sum(float(p.grad.square().sum()) for p in m.parameters() if p.grad is not None)**.5
        v = [*axis, position, nonlinear, rms, grad]
        if not all(math.isfinite(z) for z in v):
            raise FloatingPointError('nonfinite spatial descriptor')
        if module_sha256(m) != before:
            raise AssertionError('spatial descriptor changed model')
        values.append(v)
    mean = torch.tensor(values, dtype=torch.float64).mean(0).tolist()
    eligible = all(max(v[:2]) > 1e-5 and v[2] > 1e-5 and v[5] > 1e-9 and 1e-4 < v[4] < 100 for v in values)
    axis = 0 if mean[0] > 2*mean[1] else 1 if mean[1] > 2*mean[0] else 2
    cell = [axis, 0 if mean[3] < 1e-5 else 1 if mean[3] < .1 else 2,
            0 if mean[2] < .01 else 1 if mean[2] < .1 else 2]
    quality = -abs(math.log(max(mean[4], 1e-12)))-.1*abs(math.log(max(mean[2], 1e-12)))
    return {'eligible': eligible, 'cell': cell, 'quality': quality,
            'initializations': values, 'mean': mean, 'labels_used': False}


def round_robin(ordered, candidates, field, cell_fn, size):
    cells = {}
    for i in candidates:
        cells.setdefault(tuple(cell_fn(ordered[i][field])), []).append(i)
    for group in cells.values():
        group.sort(key=lambda i: (-ordered[i][field]['quality'], ordered[i]['id']))
    chosen = []
    while len(chosen) < size and any(cells.values()):
        for c in sorted(cells):
            if cells[c]:
                chosen.append(cells[c].pop(0))
                if len(chosen) == size:
                    break
    return chosen


def indices(ordered, kind):
    context = round_robin(ordered, range(len(ordered)), 'behavior', lambda b: b['cell'][1:], len(ordered))
    if kind == 'CONTEXT':
        return context[:8]
    if kind != 'SPATIAL':
        raise ValueError(kind)
    chosen = round_robin(ordered, [i for i, a in enumerate(ordered) if a['spatial']['eligible']],
                         'spatial', lambda b: b['cell'], 6)
    chosen += [i for i in context if i not in chosen][:8-len(chosen)]
    if len(set(chosen)) != 8:
        raise ValueError('archive size')
    return chosen

