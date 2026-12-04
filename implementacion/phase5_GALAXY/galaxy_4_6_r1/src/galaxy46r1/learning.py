import time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from galaxy46.construction import features as inherited_features
from neurodev_galaxy2.durability import load_json, load_checkpoint, save_checkpoint
from neurodev_galaxy2.provenance import file_sha256
from .common import ART, TECH, seed, digest, put
from .experiment import result, value, memory_vector
from .factory import FACTORIES

SEEDS = (46101, 46102, 46103)
KINDS = ('MSE', 'RANK')


class Predictor(nn.Module):
    def __init__(self, s):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed('predictor', s))
            self.net = nn.Sequential(nn.Linear(322, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def features(parent, action, noop):
    q = parent['query']; r = result(q, action, 'probe'); n = result(q, noop, 'probe')
    x = inherited_features(parent, action, r, n, 'FUNCTIONAL')
    x += [0.]*10 if action['program'] is None else action['behavior']['vector']
    x += memory_vector(r['memory'])
    if len(x) != 322 or not torch.isfinite(torch.tensor(x)).all():
        raise ValueError('features contract')
    return x


def training_rows(parents):
    rows = []
    for p in parents:
        q = p['query']; pool = load_json(ART/'pools'/(q['id']+'.json')); noop = pool['NOOP']
        baseline = value(q, noop, 'final')
        unique = {a['id']: a for a in [noop]+[a for f in FACTORIES for a in pool[f]]}
        for a in unique.values():
            rows.append({'x': features(p, a, noop), 'y': 10*(value(q, a, 'final')-baseline),
                         'context': q['id'], 'action': a['id']})
    return rows


def pair_indices(rows):
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r['context'], []).append(i)
    pairs, signs, weights = [], [], []
    for indices in groups.values():
        local = [(i, j) for k, i in enumerate(indices) for j in indices[k+1:]
                 if abs(rows[i]['y']-rows[j]['y']) > .05]
        for i, j in local:
            pairs.append([i, j]); signs.append(1. if rows[i]['y'] > rows[j]['y'] else -1.)
            weights.append(1/len(local))
    if not pairs:
        raise ValueError('no informative same-context pairs')
    return pairs, signs, weights


def path_for(kind, s):
    return ART/'models'/kind/str(s)/'checkpoint.json'


def fit_models(parents, check_stop):
    rows = training_rows(parents); device = load_json(TECH/'benchmark.json')['selected']
    x = torch.tensor([r['x'] for r in rows], device=device)
    y = torch.tensor([r['y'] for r in rows], device=device)
    mean = x.mean(0); std = x.std(0).clamp_min(.001); x = (x-mean)/std
    pairs, signs, pw = pair_indices(rows)
    pairs = torch.tensor(pairs, device=device); signs = torch.tensor(signs, device=device)
    pw = torch.tensor(pw, device=device); pw /= pw.sum()
    counts = {c: sum(r['context'] == c for r in rows) for c in {r['context'] for r in rows}}
    rw = torch.tensor([1/counts[r['context']] for r in rows], device=device); rw /= rw.sum()
    records = []
    for kind in KINDS:
        for s in SEEDS:
            m = Predictor(s).to(device); opt = torch.optim.AdamW(m.parameters(), lr=.001, weight_decay=.0001, foreach=False)
            path = path_for(kind, s); identity = {'kind': kind, 'seed': s, 'rows': digest(rows), 'steps': 600, 'device': device}
            start = 0; elapsed = 0.
            if path.exists():
                ck = load_checkpoint(path, device=torch.device(device))
                if ck['identity'] != identity:
                    raise ValueError('predictor checkpoint identity')
                m.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer'])
                start = ck['step']; elapsed = ck['seconds']
            began = time.perf_counter()
            for step in range(start+1, 601):
                opt.zero_grad(set_to_none=True); pred = m(x)
                if kind == 'MSE':
                    loss = ((pred-y).square()*rw).sum()
                else:
                    delta = pred[pairs[:, 0]]-pred[pairs[:, 1]]
                    loss = (F.softplus(-signs*delta)*pw).sum()
                if not torch.isfinite(loss):
                    raise FloatingPointError('predictor loss')
                loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 3., error_if_nonfinite=True); opt.step()
                if step % 25 == 0:
                    save_checkpoint(path, {'identity': identity, 'model': m.state_dict(), 'optimizer': opt.state_dict(),
                        'step': step, 'mean': mean, 'std': std, 'seconds': elapsed+time.perf_counter()-began,
                        'loss': float(loss.detach()), 'rng': torch.get_rng_state()})
                    check_stop()
            records.append({'kind': kind, 'seed': s, 'rows': len(rows), 'pairs': len(pairs),
                            'contexts': len(counts), 'parameters': sum(v.numel() for v in m.parameters())})
    files = {}
    for k in KINDS:
        for s in SEEDS:
            p = path_for(k, s)
            for f in (p, p.parent/load_json(p)['blob']):
                files[str(f)] = file_sha256(f)
    return put(ART/'model_seal.json', {'files': files, 'records': records, 'evaluation_seen': False})


def verify_models():
    seal = load_json(ART/'model_seal.json')
    for p, h in seal['files'].items():
        if file_sha256(Path(p)) != h:
            raise ValueError('sealed model changed')
    return seal


def scores(parent, actions, noop, kind):
    x = torch.tensor([features(parent, a, noop) for a in actions]); values = []
    for s in SEEDS:
        ck = load_checkpoint(path_for(kind, s), device=torch.device('cpu'))
        m = Predictor(s); m.load_state_dict(ck['model'])
        with torch.no_grad():
            values.append(m((x-ck['mean'])/ck['std']))
    return torch.stack(values).mean(0).tolist()
