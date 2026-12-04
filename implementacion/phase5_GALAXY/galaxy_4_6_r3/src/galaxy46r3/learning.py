"""Fit only train contexts; normalized targets never use external panels."""
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from galaxy46r1.learning import Predictor, pair_indices
from galaxy46r2.learning import verify_models as verify_legacy, OLD
from neurodev_galaxy2.durability import load_json, load_checkpoint, save_checkpoint
from neurodev_galaxy2.provenance import file_sha256
from .common import ART, TECH, put, seed, digest, settings
from .factory import pool, actions
from .experiment import value
from .features import matrix

SEEDS = (46301, 46302, 46303)
KINDS = ('MSE', 'RANK', 'RESIDUAL', 'RIDGE')

class Residual(nn.Module):
    def __init__(self, s):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed('residual', s))
            self.net = nn.Sequential(nn.Linear(333, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 2))
    def forward(self, x, family):
        return self.net(x).gather(1, family[:, None]).squeeze(1)

def model(kind, s):
    return Residual(s) if kind == 'RESIDUAL' else Predictor(s)

def path_for(kind, s):
    return ART/'models'/kind/str(s)/'checkpoint.json'

def training_rows(parents):
    rows = []
    for p in parents:
        q = p['query']
        if q['split'] != 'train': raise ValueError('training split required')
        aa = actions(pool(p)); xx = matrix(p, aa, True); baseline = value(q, aa[0], 'final')
        for a, x in zip(aa, xx):
            final, probe = value(q, a, 'final'), value(q, a, 'probe')
            rows.append({'x': x.tolist(), 'y': 10*(final-baseline), 'residual': 10*(final-probe),
                'probe': probe, 'family': int(q['layout'] == 'GRID'), 'context': q['id'], 'action': a['id']})
    return rows

def neural_fit(rows, kind, s, device, steps=600, stop=None, directory=None, pause=None):
    path = path_for(kind, s) if directory is None else Path(directory)/'checkpoint.json'
    dim = 333 if kind == 'RESIDUAL' else 322
    x = torch.tensor([r['x'][:dim] for r in rows], device=device)
    y = torch.tensor([r['residual' if kind == 'RESIDUAL' else 'y'] for r in rows], device=device)
    family = torch.tensor([r['family'] for r in rows], device=device)
    mean = x.mean(0); std = x.std(0).clamp_min(.001); x = (x-mean)/std
    counts = {c: sum(r['context'] == c for r in rows) for c in {r['context'] for r in rows}}
    rw = torch.tensor([1/counts[r['context']] for r in rows], device=device); rw /= rw.sum()
    if kind == 'RANK':
        pairs, signs, pw = pair_indices(rows)
        pairs = torch.tensor(pairs, device=device); signs = torch.tensor(signs, device=device)
        pw = torch.tensor(pw, device=device); pw /= pw.sum()
    m = model(kind, s).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=.001, weight_decay=.0001, foreach=False)
    identity = {'kind': kind, 'seed': s, 'rows': digest(rows), 'steps': steps, 'device': device}
    start = 0; elapsed = 0.
    if path.exists():
        ck = load_checkpoint(path, device=torch.device(device))
        if ck['identity'] != identity: raise ValueError('model resume identity')
        m.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer'])
        start, elapsed = ck['step'], ck['seconds']
        torch.set_rng_state(ck['rng'].cpu())
        if ck['cuda_rng']: torch.cuda.set_rng_state_all([v.cpu() for v in ck['cuda_rng']])
    began = time.perf_counter()
    for step in range(start+1, steps+1):
        opt.zero_grad(set_to_none=True)
        pred = m(x, family) if kind == 'RESIDUAL' else m(x)
        if kind == 'RANK':
            loss = (F.softplus(-signs*(pred[pairs[:, 0]]-pred[pairs[:, 1]]))*pw).sum()
        elif kind == 'RESIDUAL':
            loss = (F.huber_loss(pred, y, reduction='none', delta=1.)*rw).sum()
        else:
            loss = ((pred-y).square()*rw).sum()
        if not torch.isfinite(loss): raise FloatingPointError('predictor loss')
        loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 3., error_if_nonfinite=True); opt.step()
        if step % 25 == 0 or step == steps or step == pause:
            save_checkpoint(path, {'identity': identity, 'model': m.state_dict(), 'optimizer': opt.state_dict(),
                'step': step, 'mean': mean, 'std': std, 'seconds': elapsed+time.perf_counter()-began,
                'loss': float(loss.detach()), 'rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []})
            if stop is not None: stop()
        if step == pause: break
    return {'kind': kind, 'seed': s, 'rows': len(rows), 'contexts': len(counts),
            'parameters': sum(p.numel() for p in m.parameters())}

def ridge_fit(rows, s):
    path = path_for('RIDGE', s)
    identity = {'seed': s, 'rows': digest(rows), 'lambda': 1., 'bootstrap': 'context'}
    if path.exists():
        ck = load_checkpoint(path, device=torch.device('cpu'))
        if ck['identity'] != identity: raise ValueError('ridge identity')
        return ck['record']
    x = torch.tensor([r['x'][240:] for r in rows], dtype=torch.float64)
    y = torch.tensor([r['residual'] for r in rows], dtype=torch.float64)
    mean = x.mean(0); std = x.std(0).clamp_min(.001)
    x = torch.cat([torch.ones(len(x), 1), (x-mean)/std], 1)
    weights = []
    rng = np.random.default_rng(seed('ridge_bootstrap', s))
    for family in (0, 1):
        contexts = sorted({r['context'] for r in rows if r['family'] == family})
        sampled = rng.choice(contexts, len(contexts), replace=True)
        ids = [i for c in sampled for i, r in enumerate(rows) if r['context'] == c]
        xx, yy = x[ids], y[ids]; penalty = torch.eye(x.shape[1], dtype=x.dtype); penalty[0, 0] = 0
        weights.append(torch.linalg.solve(xx.T@xx/len(ids)+penalty, xx.T@yy/len(ids)))
    record = {'kind': 'RIDGE', 'seed': s, 'rows': len(rows), 'parameters': 2*x.shape[1]}
    save_checkpoint(path, {'identity': identity, 'weights': torch.stack(weights), 'mean': mean,
        'std': std, 'record': record})
    return record

def fit_models(parents, check_stop):
    if (ART/'model_seal.json').exists(): return verify_models()
    rows = training_rows(parents); put(ART/'training_rows.json', {'rows': rows, 'outer_used': False})
    device = load_json(TECH/'benchmark.json')['selected']; records = []
    for kind in KINDS:
        for s in SEEDS:
            records.append(ridge_fit(rows, s) if kind == 'RIDGE' else
                           neural_fit(rows, kind, s, device, settings()['model_steps'], check_stop))
            print(f'model {kind}/{s} complete', flush=True)
    files = {}
    for k in KINDS:
        for s in SEEDS:
            p = path_for(k, s)
            for f in (p, p.parent/load_json(p)['blob']): files[str(f)] = file_sha256(f)
    return put(ART/'model_seal.json', {'files': files, 'records': records,
        'created_unix': time.time(), 'calibration_used': False, 'evaluation_used': False})

def verify_models():
    seal = load_json(ART/'model_seal.json')
    for p, h in seal['files'].items():
        if file_sha256(Path(p)) != h: raise ValueError('model seal changed')
    return seal

def predictions(parent, aa, kind):
    xx = matrix(parent, aa, True); values = []; fam = int(parent['query']['layout'] == 'GRID')
    for s in SEEDS:
        ck = load_checkpoint(path_for(kind, s), device=torch.device('cpu'))
        if kind == 'RIDGE':
            x = torch.tensor(xx[:, 240:], dtype=torch.float64)
            x = torch.cat([torch.ones(len(x), 1), (x-ck['mean'])/ck['std']], 1)
            pred = x@ck['weights'][fam]
        else:
            x = torch.tensor(xx[:, :333 if kind == 'RESIDUAL' else 322]); m = model(kind, s)
            m.load_state_dict(ck['model']); m.eval()
            with torch.no_grad():
                x = (x-ck['mean'])/ck['std']
                pred = m(x, torch.full((len(x),), fam, dtype=torch.long)) if kind == 'RESIDUAL' else m(x)
        pred = pred.detach().numpy()/10
        if kind in ('RESIDUAL', 'RIDGE'): pred += xx[:, -5]
        values.append(pred)
    return np.asarray(values)
