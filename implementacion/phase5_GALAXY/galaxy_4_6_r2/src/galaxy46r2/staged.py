"""One immutable 512-step tape; prefixes and promotion decisions are sealed."""
import copy
import torch
from galaxy35.training import fit, measure
from galaxy4r1.runtime import restore, assert_neutral_episode
from neurodev_galaxy2.durability import load_json, load_checkpoint, worker_lock
from neurodev_galaxy2.twins import module_sha256
from .common import ART, seed, settings, put, initialize_worker
from .data import panels
from .factory import validate
from .experiment import path_for


def result(q, a, h):
    return load_json(path_for(q, a, 'tape')[0]/f'result_{h}.json')


def stage_job(payload):
    q, a, h = payload; initialize_worker('cpu')
    if h not in (128, 256, 512):
        raise ValueError('invalid prefix')
    p = load_json(ART/'parents'/q['id']/'result.json'); validate(p, a)
    directory, identity = path_for(q, a, 'tape'); out = directory/f'result_{h}.json'
    if out.exists():
        return load_json(out)
    with worker_lock(directory/'.lock'):
        parent, _ = restore(ART/'parents'/q['id']/'checkpoint.json')
        m = copy.deepcopy(parent); m.q_site = a['site']; d = panels(q)
        if a['program'] is not None:
            m.install('Q', a['program'], seed=seed(q['id'], 'Q', a['program']['program_sha256']))
        r = {'identity': identity, 'action': a, 'failure': None, 'parent_hash': module_sha256(parent),
             'resident_parameters': sum(v.numel() for v in m.parameters())}
        x = d['b_train'].device_tensors(torch.device('cpu'))[0][:16]
        r['neutrality'] = assert_neutral_episode(parent, m, (x[:8], x[8:]))
        try:
            if not (directory/f'horizon_{h}.json').exists():
                fit(m, d['b_train'], d['b_qual'], updates=512, seed=seed(q['id'], 'B_schedule', 'tape'),
                    directory=directory, cfg=settings(), horizons=[64, 128, 256, 512],
                    outer_panels={'A_inner': d['a_qual']}, pause_after=h if h < 512 else None)
            ck = load_checkpoint(directory/f'horizon_{h}.json', device=torch.device('cpu'))
            m.load_state_dict(ck['model'])
            r.update(seconds=ck['seconds'], updates=h, examples=ck['examples'], horizons=ck['horizons'],
                     model_hash=module_sha256(m), writes=ck['writes'], memory={'applicable': False})
            if h == 256:
                natural = [measure(m, d[k], torch.device('cpu')) for k in ('b_qual', 'a_qual')]
                gate = m.gates['Q'].detach().clone()
                with torch.no_grad():
                    m.gates['Q'].zero_()
                closed = [measure(m, d[k], torch.device('cpu')) for k in ('b_qual', 'a_qual')]
                with torch.no_grad():
                    m.gates['Q'].copy_(gate)
                r['functional'] = [u[k]-v[k] for u, v in zip(natural, closed) for k in ('accuracy', 'loss')]
                if module_sha256(m) != r['model_hash']:
                    raise AssertionError('functional probe mutated weights')
        except FloatingPointError as e:
            ck = load_checkpoint(directory/'checkpoint.json', device=torch.device('cpu')) if (directory/'checkpoint.json').exists() else {}
            r.update(failure=str(e), updates=ck.get('update', 0), seconds=ck.get('seconds', 0), horizons={},
                     memory={'applicable': False}, functional=[0.]*4, unsaved_updates_upper_bound=16)
        if module_sha256(parent) != r['parent_hash']:
            raise AssertionError('parent mutated')
        return put(out, r)
