"""Sealed human/architecture controls. Never imported or mounted by search."""
import copy
import torch
from torch import nn
from galaxy35.training import fit, measure
from galaxy4r1.runtime import restore, assert_neutral_episode
from galaxy46.diagnostics import human_witness
from neurodev_galaxy2.durability import load_json, worker_lock
from neurodev_galaxy2.twins import module_sha256
from .common import ART, OUT, initialize_worker, seed, settings, put
from .data import panels


class Expert(nn.Module):
    def __init__(self, kind, s):
        super().__init__(); self.kind = kind; self.s = s; self.gates = nn.ParameterDict()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(s)
            if kind == 'ORDERED_MLP':
                self.body = nn.Sequential(nn.Linear(384, 8), nn.Tanh(), nn.Linear(8, 2))
            elif kind == 'TINY_CNN':
                self.body = nn.Sequential(nn.Conv2d(48, 4, (1, 3), padding=(0, 1)), nn.Tanh(), nn.Flatten(), nn.Linear(32, 2))
            else:
                raise ValueError(kind)

    def description(self):
        return {'kind': self.kind, 'seed': self.s}

    def forward(self, x, state=None):
        value = x.flatten(1) if self.kind == 'ORDERED_MLP' else x.reshape(-1, 2, 4, 48).permute(0, 3, 1, 2)
        return self.body(value), {}, 0


def job(payload):
    q, kind = payload; initialize_worker('cpu')
    folder = OUT/'controls'/q['id']/kind; out = folder/'result.json'
    if out.exists():
        return load_json(out)
    with worker_lock(folder/'.lock'):
        d = panels(q, outer=True); neutral = None
        if kind == 'DSL_WITNESS':
            parent, _ = restore(ART/'parents'/q['id']/'checkpoint.json'); m = copy.deepcopy(parent)
            m.q_site = 'PRE_BODY'; row = human_witness(q)
            m.install('Q', row, seed=seed(q['id'], 'Q', row['program_sha256']))
            x = d['b_train'].device_tensors(torch.device('cpu'))[0][:16]
            neutral = assert_neutral_episode(parent, m, (x[:8], x[8:]))
            a_seconds = 0.; a_updates = 0
        else:
            m = Expert(kind, seed(q['id'], kind, 'init'))
            tr = fit(m, d['a_train'], d['a_qual'], updates=256, seed=seed(q['id'], 'A_schedule'),
                     directory=folder/'A', cfg=settings())
            a_seconds, a_updates = tr['seconds'], 256
        a_before = measure(m, d['a_eval'], torch.device('cpu'))
        initial = module_sha256(m)
        tr = fit(m, d['b_train'], d['b_qual'], updates=1024, seed=seed(q['id'], 'B_schedule', 'final'),
            directory=folder/'B', cfg=settings(), horizons=[256, 1024], outer_panels={'A_inner': d['a_qual']})
        return put(out, {'query': q, 'kind': kind, 'parameters': sum(p.numel() for p in m.parameters()),
            'A_before': a_before['accuracy'], 'A': measure(m, d['a_eval'], torch.device('cpu'))['accuracy'],
            'B': measure(m, d['b_eval'], torch.device('cpu'))['accuracy'],
            'B_inner': measure(m, d['b_qual'], torch.device('cpu'))['accuracy'],
            'B_train': measure(m, d['b_train'], torch.device('cpu'))['accuracy'],
            'updates': a_updates+1024, 'seconds': a_seconds+tr['seconds'], 'neutrality': neutral,
            'initial_hash': initial, 'final_hash': module_sha256(m), 'search_access': False,
            'panels': {k: p.manifest() for k, p in d.items()}})
