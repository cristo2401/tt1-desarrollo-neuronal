import copy
import time
from pathlib import Path
import torch
from galaxy2_r14.core import LinearAnchor
from galaxy35.training import fit, measure
from galaxy4r1.runtime import Carrier, restore, assert_neutral_episode
from neurodev_galaxy2.arena import Mechanism, MechanisticDataset, ArenaSplit
from neurodev_galaxy2.durability import load_json, worker_lock
from neurodev_galaxy2.twins import module_sha256
from .common import ART, seed, settings, put, digest, initialize_worker
from .construction import fresh_root, enumerate_actions, program_features, validate_action


def panels(q, outer=False):
    cfg = settings()
    d = {role: LinearAnchor(seed(q['id'], 'A_data'), role, n, q['layout']) for role, n in
         [('a_train', cfg['pretrain_train_examples']), ('a_qual', cfg['qualification_examples'])] +
         ([('a_eval', cfg['evaluation_examples'])] if outer else [])}
    roles = [('b_train', ArenaSplit.SEARCH_TRAIN), ('b_qual', ArenaSplit.SEARCH_INNER)]
    if outer:
        roles += [('b_eval', ArenaSplit.POSTFREEZE_ECOLOGY)]
    for role, split in roles:
        d[role] = MechanisticDataset(Mechanism(q['mechanism']), split,
            seed=seed(q['id'], 'B_data'), examples=cfg['adaptation_train_examples'] if role == 'b_train' else cfg['evaluation_examples'])
    return d


@torch.inference_mode()
def context_features(parent, data, q, p, source):
    before = module_sha256(parent)
    features = [float(q['layout'] == x) for x in ('SET', 'SEQUENCE', 'GRID')]
    features += [float(data['b_train'].mechanism.episodic)]
    for role in ('a_train', 'b_train'):
        panel = data[role]
        m = measure(parent, panel, torch.device('cpu'))
        x, y, _ = panel.device_tensors(torch.device('cpu'))
        x, y = x[:128], y[:128].float() * 2 - 1
        corr = (x * y[:, None, None]).mean(0)
        features += [m['accuracy'], min(m['loss'], 10) / 10, float(x.mean()), float(x.std()),
                     float(y.mean()), float(corr.abs().mean()), float(corr.abs().max()),
                     float((x[:, 1:] - x[:, :-1]).square().mean()),
                     float((x[1::2] - x[::2]).square().mean())]
    features += program_features(p) + program_features(source)
    if module_sha256(parent) != before:
        raise AssertionError('probe changed parent')
    return features


def parent_job(q):
    initialize_worker('cpu')
    directory = ART / 'parents' / q['id']
    record = directory / 'result.json'
    if record.exists():
        return load_json(record)
    with worker_lock(directory / '.lock'):
        p, source = fresh_root(q, 'P'), fresh_root(q, 'Q_source')
        model = Carrier(seed(q['id'], 'host'), layout=q['layout']).install('P', p, seed=seed(q['id'], 'P'))
        data = panels(q)
        training = fit(model, data['a_train'], data['a_qual'], updates=256,
                       seed=seed(q['id'], 'A_schedule'), directory=directory, cfg=settings())
        qualification = measure(model, data['a_qual'], torch.device('cpu'))
        r = {'query': q, 'P': p, 'source': source, 'qualification': qualification,
             'qualified': qualification['accuracy'] >= .85, 'parent_hash': module_sha256(model),
             'training_seconds': training['seconds'], 'panels': {k: v.manifest() for k, v in data.items()}}
        if r['qualified']:
            start = time.perf_counter()
            r['context'] = context_features(model, data, q, p, source)
            r['context_probe_seconds'] = time.perf_counter() - start
            start = time.perf_counter()
            r['menu'] = enumerate_actions(source)
            r['enumeration_seconds'] = time.perf_counter() - start
        return put(record, r)


def path_for(q, action, static_count=None):
    identity = {'query': q, 'action_id': action['id'], 'program': None if action['program'] is None else action['program']['program_sha256'],
                'static_count': static_count, 'updates': 256}
    return ART / 'arms' / q['id'] / digest(identity), identity


def install_action(parent, action, q, static_count=None):
    model = copy.deepcopy(parent)
    model.q_site = action['site']
    if action['action'] == 'ADD_Q':
        model.install('Q', action['program'] if static_count is None else None,
                      seed=seed(q['id'], 'Q', action['program']['program_sha256']), static_count=static_count)
        if action['plasticity'] == 'Q_ONLY':
            for name, p in model.named_parameters():
                p.requires_grad_(name.startswith('slots.Q.') or name == 'gates.Q')
    return model


def arm_job(payload):
    q, action, static_count = payload
    initialize_worker('cpu')
    directory, identity = path_for(q, action, static_count)
    record = directory / 'result.json'
    if record.exists():
        r = load_json(record)
        if r['identity'] != identity:
            raise ValueError('arm cache identity')
        return r
    with worker_lock(directory / '.lock'):
        parent_info = load_json(ART / 'parents' / q['id'] / 'result.json')
        if not parent_info['qualified']:
            raise ValueError('unqualified parent')
        validate_action(parent_info['source'], action)
        parent, _ = restore(ART / 'parents' / q['id'] / 'checkpoint.json')
        before = module_sha256(parent)
        model = install_action(parent, action, q, static_count)
        data = panels(q)
        r = {'identity': identity, 'action': action, 'parent_hash': before, 'failure': None,
             'resident_parameters': sum(p.numel() for p in model.parameters()),
             'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)}
        try:
            x = data['b_train'].device_tensors(torch.device('cpu'))[0][:32]
            calls = (x.reshape(-1, 2, 8, 48)[:, 0], x.reshape(-1, 2, 8, 48)[:, 1]) if data['b_train'].mechanism.episodic else (x[:16], x[16:])
            r['neutrality'] = assert_neutral_episode(parent, model, calls)
            tr = fit(model, data['b_train'], data['b_qual'], updates=256,
                     seed=seed(q['id'], 'B_schedule'), directory=directory, cfg=settings())
            r.update(seconds=tr['seconds'], updates=tr['updates'], examples=tr['examples'],
                     writes=tr['writes'], model_hash=module_sha256(model),
                     A=measure(model, data['a_qual'], torch.device('cpu')),
                     B=measure(model, data['b_qual'], torch.device('cpu')))
            if action['plasticity'] == 'Q_ONLY':
                for name, value in parent.state_dict().items():
                    if name.startswith('slots.P.') or name.startswith('head.') or name == 'gates.P':
                        if not torch.equal(value, model.state_dict()[name]):
                            raise AssertionError('frozen receiver changed')
        except FloatingPointError as e:
            r.update(failure=str(e), updates=0, seconds=0., A={'accuracy': 0.}, B={'accuracy': 0.})
        if module_sha256(parent) != before:
            raise AssertionError('parent changed')
        return put(record, r)
