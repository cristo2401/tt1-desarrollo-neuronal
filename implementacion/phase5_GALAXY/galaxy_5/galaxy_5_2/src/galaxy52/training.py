import os, time
from pathlib import Path
import torch
from torch.nn import functional as F
from galaxy50.runtime import fingerprint, task_context
from neurodev_galaxy2.durability import load_checkpoint, save_checkpoint
from .common import settings, seed, capture_rng, restore_rng, resource_guard, ART

def guard():
    ART.mkdir(parents=True, exist_ok=True)
    resource_guard(ART)
    if (ART/'STOP').exists() or time.time() > float(os.getenv('GALAXY52_DEADLINE', 'inf')):
        raise RuntimeError('paused at durable boundary; resume unchanged')

def transform_state(state, mode, indices=None):
    if mode == 'reset':
        return {}
    if mode in ('intact', 'sham'):
        return {group: {k: v.clone() for k, v in values.items()} for group, values in state.items()}
    if mode in ('swap', 'permute'):
        return {group: {k: v[indices] for k, v in values.items()} for group, values in state.items()}
    raise ValueError('state intervention')

def forward_episode(m, x, *, reset=False):
    state, logits = {}, []
    for t in range(x.shape[1]):
        z, state, _ = m(x[:, t], {} if reset else state)
        logits.append(z)
    return torch.stack(logits, 1)

@torch.inference_mode()
def measure(m, task, p, *, interventions=False):
    dev = next(m.parameters()).device
    x, y = p.tensors(dev)
    records = {}
    before = fingerprint(m)
    with task_context(m, task):
        modes = ('intact', 'reset', 'permute', 'swap', 'sham') if interventions and p.paired else ('intact', 'reset') if interventions else ('intact',)
        totals = {mode: dict(correct=0, final_correct=0, n=0, final_n=0, loss_sum=0.) for mode in modes}
        predictions = {mode: [] for mode in modes}
        # Even chunks preserve counterfactual twin adjacency.
        for start in range(0, len(x), 128):
            xx, yy = x[start:start+128], y[start:start+128]
            state, prefix = {}, []
            for t in range(xx.shape[1]-1):
                z, state, _ = m(xx[:, t], state); prefix.append(z)
            n = len(xx)
            gen = torch.Generator().manual_seed(seed('intervention', p.sha256, start))
            perm = torch.randperm(n, generator=gen).to(dev)
            swap = (torch.arange(n, device=dev) ^ 1)
            for mode in modes:
                if mode == 'reset':
                    zz = forward_episode(m, xx, reset=True)
                else:
                    ss = transform_state(state, mode, swap if mode == 'swap' else perm)
                    z, _, _ = m(xx[:, -1], ss)
                    zz = torch.stack(prefix+[z], 1)
                mask = yy >= 0
                r = totals[mode]
                r['correct'] += int((zz.argmax(-1)[mask] == yy[mask]).sum())
                r['n'] += int(mask.sum())
                r['final_correct'] += int((zz[:, -1].argmax(-1) == yy[:, -1]).sum())
                r['final_n'] += n
                r['loss_sum'] += float(F.cross_entropy(zz[mask], yy[mask], reduction='sum'))
                predictions[mode].append(zz[:, -1].cpu())
        for mode, r in totals.items():
            records[mode] = {**r, 'accuracy': r['correct']/r['n'],
                             'final_accuracy': r['final_correct']/r['final_n'], 'loss': r['loss_sum']/r['n']}
        if p.paired and interventions:
            z = {k: torch.cat(v) for k, v in predictions.items()}
            records['sham_exact'] = torch.equal(z['sham'], z['intact'])
            records['swap_exact'] = torch.equal(z['swap'], z['intact'][torch.arange(len(x)) ^ 1])
            records['reset_exact_chance'] = records['reset']['correct']*2 == records['reset']['n']
            records['donor_target_correct'] = int((z['swap'].argmax(-1) == 1-p.y[:, -1]).sum())
    assert fingerprint(m) == before, 'inference changed model'
    return records

def fit(m, task, p, inner, *, updates, stream, directory, reset=False, curriculum=None,
        horizons=(), device='cpu', pause=None):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    m.to(device); m.active_task = task
    cfg = settings(); x, y = p.tensors(device)
    alt = curriculum.tensors(device) if curriculum is not None else None
    rng = torch.Generator().manual_seed(stream)
    schedule = torch.randint(len(x), (updates, cfg['batch_size']), generator=rng)
    pars = [v for v in m.parameters() if v.requires_grad]
    opt = torch.optim.AdamW(pars, lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'], foreach=False)
    ident = dict(initial=fingerprint(m), task=task, panel=p.sha256, inner=inner.sha256,
                 updates=updates, stream=stream, reset=reset, curriculum=curriculum.sha256 if curriculum else None,
                 horizons=list(horizons), device=str(device), settings=cfg)
    path = directory/'checkpoint.json'
    start, elapsed, curves, presentations = 0, 0., [], 0
    if path.exists():
        ck = load_checkpoint(path, device=torch.device(device))
        if ck['identity'] != ident:
            raise ValueError('resume identity changed')
        m.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); restore_rng(ck['rng'])
        start, elapsed, curves, presentations = (ck[k] for k in ('update', 'seconds', 'curves', 'presentations'))
    else:
        curves.append(dict(update=0, metrics=measure(m, task, inner)))
    began = time.perf_counter()
    for step in range(start+1, updates+1):
        m.train(); opt.zero_grad(set_to_none=True)
        # Predefined curriculum: first 512 delay-one updates, then alternate 1 and 2.
        xx, yy = alt if alt is not None and step > 512 and step % 2 == 0 else (x, y)
        ids = schedule[step-1].to(device)
        zz = forward_episode(m, xx[ids], reset=reset)
        target = yy[ids]; mask = target >= 0
        loss = F.cross_entropy(zz[mask], target[mask])
        if not torch.isfinite(loss):
            raise FloatingPointError('loss')
        loss.backward()
        try:
            torch.nn.utils.clip_grad_norm_(pars, cfg['gradient_clip'], foreach=False, error_if_nonfinite=True)
        except RuntimeError as e:
            if 'non-finite' not in str(e): raise
            raise FloatingPointError('gradient') from e
        opt.step(); presentations += len(ids)*xx.shape[1]
        if not all(torch.isfinite(v).all() for v in pars):
            raise FloatingPointError('weights')
        if step in horizons or step == updates:
            curves.append(dict(update=step, metrics=measure(m, task, inner)))
        if step % cfg['checkpoint_interval'] == 0 or step == updates or step == pause:
            ck = dict(identity=ident, description=m.description(), model=m.state_dict(),
                      optimizer=opt.state_dict(), rng=capture_rng(), update=step,
                      seconds=elapsed+time.perf_counter()-began, curves=curves,
                      presentations=presentations, state={}, episode_boundary=True)
            save_checkpoint(path, ck)
            if step in horizons:
                save_checkpoint(directory/f'horizon_{step}.json', ck)
            guard()
        if step == pause:
            return dict(status='PAUSED', update=step)
    return dict(status='COMPLETE', updates=updates, checkpoint=str(path), curves=curves,
                seconds=elapsed if start == updates else ck['seconds'], presentations=presentations,
                fingerprint=fingerprint(m))
