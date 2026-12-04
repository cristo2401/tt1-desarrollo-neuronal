import copy
import torch
from galaxy35.training import fit, measure
from galaxy4r1.runtime import restore, assert_neutral_episode
from galaxy4r1.probes import memory_probe
from galaxy4dna.experiment import context_features
from galaxy45.construction import physical_key
from galaxy45.experiment import metric
from neurodev_galaxy2.durability import load_json, load_checkpoint, worker_lock
from neurodev_galaxy2.twins import module_sha256
from .common import ART, settings, seed, digest, put, initialize_worker
from .data import panels, fresh_root, initial
from .factory import validate


def parent_job(q):
    initialize_worker('cpu'); directory = ART/'parents'/q['id']; out = directory/'result.json'
    if out.exists():
        return load_json(out)
    with worker_lock(directory/'.lock'):
        p, source = fresh_root(q, 'P'), fresh_root(q, 'Q')
        m = initial(q, p); d = panels(q)
        tr = fit(m, d['a_train'], d['a_qual'], updates=256, seed=seed(q['id'], 'A_schedule'), directory=directory, cfg=settings())
        qual = measure(m, d['a_qual'], torch.device('cpu'))
        r = {'query': q, 'P': p, 'source': source, 'parent_hash': module_sha256(m),
             'qualified': qual['accuracy'] >= .85, 'qualification': qual, 'seconds': tr['seconds']}
        if r['qualified']:
            r['context'] = context_features(m, d, q, p, source)
        return put(out, r)


def path_for(q, a, phase, count=None):
    identity = {'query': q, 'action': physical_key(a), 'phase': phase, 'static_count': count}
    return ART/'arms'/q['id']/digest(identity), identity


def memory_vector(m):
    if not m.get('applicable'):
        return [0.]*4
    n = m['second_natural']['accuracy']
    return [n-m['second_reset']['accuracy'],
            n-sum(v['accuracy'] for v in m['second_permuted'])/len(m['second_permuted']),
            m['natural_reset_rms']/(1+m['natural_reset_rms']), float(m['state_present'])]


def arm_job(payload):
    q, a, phase, count = payload; initialize_worker('cpu')
    if phase not in ('probe', 'final'):
        raise ValueError('phase')
    total = 256 if phase == 'probe' else 1024
    p = load_json(ART/'parents'/q['id']/'result.json'); validate(p, a)
    if not p['qualified']:
        raise ValueError('unqualified parent')
    directory, identity = path_for(*payload); out = directory/'result.json'
    if out.exists():
        r = load_json(out)
        if r['identity'] != identity:
            raise ValueError('cache identity')
        return r
    with worker_lock(directory/'.lock'):
        parent, _ = restore(ART/'parents'/q['id']/'checkpoint.json'); before = module_sha256(parent)
        m = copy.deepcopy(parent); m.q_site = a['site']; d = panels(q)
        if a['program'] is not None:
            m.install('Q', a['program'] if count is None else None,
                seed=seed(q['id'], 'Q', a['program']['program_sha256']), static_count=count)
        r = {'identity': identity, 'action': a, 'failure': None, 'parent_hash': before,
             'resident_parameters': sum(v.numel() for v in m.parameters())}
        x = d['b_train'].device_tensors(torch.device('cpu'))[0][:32]
        calls = (x.reshape(-1, 2, 8, 48)[:, 0], x.reshape(-1, 2, 8, 48)[:, 1]) if d['b_train'].mechanism.episodic else (x[:16], x[16:])
        try:
            r['neutrality'] = assert_neutral_episode(parent, m, calls)
            tr = fit(m, d['b_train'], d['b_qual'], updates=total, seed=seed(q['id'], 'B_schedule', phase),
                directory=directory, cfg=settings(), horizons=[64, 128, 256] if phase == 'probe' else [1024],
                outer_panels={'A_inner': d['a_qual']})
            r.update(seconds=tr['seconds'], updates=total, examples=tr['examples'],
                     horizons=tr['horizons'], model_hash=module_sha256(m), writes=tr['writes'])
            r['memory'] = memory_probe(m, d['b_qual'], slot='Q')
            if phase == 'probe':
                natural = [measure(m, d[k], torch.device('cpu')) for k in ('b_qual', 'a_qual')]
                gate = m.gates['Q'].detach().clone()
                with torch.no_grad():
                    m.gates['Q'].zero_()
                closed = [measure(m, d[k], torch.device('cpu')) for k in ('b_qual', 'a_qual')]
                with torch.no_grad():
                    m.gates['Q'].copy_(gate)
                r['functional'] = [u[k]-v[k] for u, v in zip(natural, closed) for k in ('accuracy', 'loss')]
                if module_sha256(m) != r['model_hash']:
                    raise AssertionError('probe mutated model')
        except FloatingPointError as e:
            # Failed candidates remain failures; they are never resampled.
            ck = load_checkpoint(directory/'checkpoint.json', device=torch.device('cpu')) if (directory/'checkpoint.json').exists() else {}
            r.update(failure=str(e), seconds=ck.get('seconds', 0.), updates=ck.get('update', 0),
                     unsaved_updates_upper_bound=16, horizons={},
                     functional=[0.]*4, memory={'applicable': False, 'reason': 'failed'})
        if module_sha256(parent) != before:
            raise AssertionError('parent mutated')
        return put(out, r)


def result(q, a, phase, count=None):
    return load_json(path_for(q, a, phase, count)[0]/'result.json')


def value(q, a, phase):
    return metric(result(q, a, phase), 256 if phase == 'probe' else 1024)

