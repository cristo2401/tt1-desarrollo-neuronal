"""Label-free, generic dataflow and empirical behavior descriptors."""
import math
import torch
from galaxy4r1.programs import verified
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter
from neurodev_galaxy2.twins import module_sha256


def state_path(row):
    p = verified(row).physical_program
    dependencies, writes = {}, {}
    for node in p.nodes:
        op = node.op.value
        deps = set().union(*(dependencies[i] for i in node.inputs)) if node.inputs else set()
        if op == 'INPUT':
            deps.add('input')
        elif op == 'STATE_READ':
            deps.add('state:' + node.attr('slot'))
        elif op == 'STATE_WRITE':
            writes[node.attr('slot')] = deps
        dependencies[node.name] = deps
    live = sorted(s for s, ds in writes.items()
                  if 'input' in ds and 'state:' + s in dependencies[p.output])
    return {'declared': len(p.states), 'written': len(writes),
            'input_state_output_slots': live, 'structural_live': bool(live)}


def descriptor(row):
    path = state_path(row)
    rng = torch.Generator().manual_seed(461017)
    x = torch.randn(8, 8, 48, generator=rng)
    y = torch.randn(8, 8, 48, generator=rng)
    changed = x.clone(); changed[:, 0] += .1
    values = []
    for initialization in (461011, 461012, 461013):
        m = BatchedCheckInterpreter(verified(row), initialization_seed=initialization)
        before = module_sha256(m)
        with torch.no_grad():
            a, b = m(x, {}), m(changed, {})
            alt = m(x.roll(1, 0), {})
            natural = m(y, a.next_state).output
            permuted = m(y, alt.next_state).output
            rms = float(a.output.square().mean().sqrt())
            residual = float((a.output-x).square().mean().sqrt())
            d = (a.output-b.output).square().mean((0, 2)).sqrt()
            span = float(d[1:].sum()/d.sum().clamp_min(1e-12))
            sensitivity = float((a.output-b.output).square().mean().sqrt())/.1
            order = float((m(x.flip(1), {}).output.mean(1)-a.output.mean(1)).square().mean().sqrt())
            state_effect = float((natural-permuted).square().mean().sqrt())
            write = sum(float((a.next_state[k]-alt.next_state[k]).square().mean())
                        for k in a.next_state) ** .5
        out = m(x, {}).output
        parameters = list(m.parameters())
        grad = 0.
        if parameters and out.requires_grad:
            out.square().mean().backward()
            grad = sum(float(p.grad.square().sum()) for p in parameters if p.grad is not None) ** .5
        v = [rms, residual, span, sensitivity, order, state_effect, write, grad]
        if not all(math.isfinite(z) for z in v):
            raise FloatingPointError('nonfinite functional descriptor')
        if module_sha256(m) != before:
            raise AssertionError('descriptor changed weights')
        values.append(v)
    mean = torch.tensor(values, dtype=torch.float64).mean(0).tolist()
    live = path['structural_live'] and all(v[5] > 1e-6 and v[6] > 1e-6 for v in values)
    trainable = all(v[7] > 1e-8 for v in values)
    bounded = lambda x: x/(1+x)
    vector = [bounded(mean[0]), bounded(mean[1]), mean[2], bounded(mean[3]),
              bounded(mean[4]), bounded(mean[5]), bounded(mean[6]), bounded(mean[7]),
              float(live), float(trainable)]
    # Quality does not grow without limit with response/gradient magnitudes.
    quality = float(trainable) - abs(math.log(max(mean[0], 1e-12))) - .1*abs(math.log(max(mean[3], 1e-12)))
    cell = [int(live), min(2, int(3*mean[2])), 0 if mean[4] < 1e-6 else 1 if mean[4] < .1 else 2]
    return {'vector': vector, 'path': path, 'live': bool(live), 'cell': cell,
            'quality': quality, 'initializations': values, 'labels_used': False}


def functional_indices(ordered, size=8):
    cells = {}
    for i, a in enumerate(ordered):
        b = a['behavior']; cells.setdefault(tuple(b['cell']), []).append(i)
    for cell, indices in cells.items():
        indices.sort(key=lambda i: (-ordered[i]['behavior']['quality'], ordered[i]['id']))
    chosen = []
    # Alternate live/non-live groups, not a task-specific memory reward.
    groups = {g: sorted(c for c in cells if c[0] == g) for g in (0, 1)}
    cursors = {0: 0, 1: 0}
    while len(chosen) < size:
        progress = False
        for g in (0, 1):
            available = [c for c in groups[g] if cells[c]]
            if not available:
                continue
            c = available[cursors[g] % len(available)]; cursors[g] += 1
            chosen.append(cells[c].pop(0)); progress = True
            if len(chosen) == size:
                break
        if not progress:
            raise ValueError('insufficient functional candidates')
    return chosen

