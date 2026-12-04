from __future__ import annotations

import copy
from pathlib import Path

import torch
from galaxy2_r14.core import panels, verified_from
from galaxy35.training import fit, measure
from galaxy35.common import capture_rng, restore_rng
from neurodev_galaxy2.durability import load_json, load_checkpoint, worker_lock
from neurodev_galaxy2.twins import module_sha256

from .catalog import query_key, seeds
from .common import ART, initialize_worker, put, seed, settings
from .programs import check_resources
from .runtime import PatchCarrier, assert_neutral_episode, restore, use_probe


def data_for(q):
    return panels(seeds(q)['data'], q['mechanism'], settings())


def parent_job(payload):
    block, q, device = payload
    initialize_worker(device)
    directory = ART/'parents'/query_key(q, parent=True)
    if (directory/'result.json').exists():
        record = load_json(directory/'result.json')
        if record['P_hash'] != block['P']['program_sha256']:
            raise ValueError('parent changed')
        return record
    with worker_lock(directory/'.lock'):
        if (directory/'result.json').exists():
            record = load_json(directory/'result.json')
            if record['P_hash'] != block['P']['program_sha256']:
                raise ValueError('parent changed')
            return record
        s, data = seeds(q), data_for(q)
        model = PatchCarrier(s['host'], layout=q['layout'])
        model.install('P', block['P'], seed=seed('P', block['P']['program_sha256'], q['init']))
        record = {'query': {k: v for k, v in q.items() if k != 'q_site'},
                  'P_hash': block['P']['program_sha256'], 'qualified': False, 'failure': None}
        try:
            record['training'] = fit(model, data['a_train'], data['a_qual'], updates=256,
                                     seed=s['A'], directory=directory, device=device, cfg=settings())
            record['qualification'] = measure(model, data['a_qual'], torch.device(device))
            record['use'] = use_probe(model, data['a_qual'])
            record['qualified'] = record['qualification']['accuracy'] >= 0.85
            record['panels'] = {k: v.manifest() for k, v in data.items()}
            record['checkpoint_hash'] = module_sha256(model)
        except FloatingPointError as e:
            record['failure'] = str(e)
        return put(directory/'result.json', record)


def parent_for(q, device='cpu'):
    directory = ART/'parents'/query_key(q, parent=True)
    record = load_json(directory/'result.json')
    if not record['qualified']:
        raise ValueError('unqualified parent')
    model, saved = restore(directory/'checkpoint.json', device)
    if saved['update'] != 256 or set(model.slots) != {'P'}:
        raise ValueError('parent is not established')
    return model


def piece_seed(q, row):
    return seed('Q', q['block'], q['role'], row['program_sha256'], q['init'])


def make_arm(parent, q, row=None, static_count=None):
    model = copy.deepcopy(parent)
    model.q_site = q['q_site']
    if row is not None:
        check_resources(row)
        model.install('Q', row if static_count is None else None,
                      seed=piece_seed(q, row), static_count=static_count)
    return model


def arm(q, row, directory, device='cpu', *, static_count=None, stop=256, exterior=True):
    directory = Path(directory)
    name = 'result.json' if stop == 256 else f'short_{stop}.json'
    identity = {'query': q, 'program': row, 'static_count': static_count, 'exterior': exterior}
    if (directory/name).exists():
        record = load_json(directory/name)
        if record['identity'] != identity:
            raise ValueError('arm identity changed')
        return record
    with worker_lock(directory/'.lock'):
        if (directory/name).exists():
            record = load_json(directory/name)
            if record['identity'] != identity:
                raise ValueError('arm identity changed')
            return record
        parent, data = parent_for(q, device), data_for(q)
        record = {'identity': identity, 'failure': None, 'parent_hash': module_sha256(parent)}
        model = make_arm(parent, q, row, static_count)
        x = data['b_train'].device_tensors(torch.device(device))[0][:32]
        calls = (x.reshape(-1, 2, 8, 48)[:, 0], x.reshape(-1, 2, 8, 48)[:, 1]) if data['b_train'].mechanism.episodic else (x[:16], x[16:])
        try:
            record['neutrality'] = assert_neutral_episode(parent, model, calls)
            record['training'] = fit(model, data['b_train'], data['b_qual'], updates=256,
                                     seed=seeds(q)['B'], directory=directory, device=device,
                                     cfg=settings(), horizons=[64, 256],
                                     outer_panels={'A': data['a_eval'], 'B': data['b_eval']} if exterior else None,
                                     pause_after=stop if stop<256 else None)
            saved = load_checkpoint(directory/'checkpoint.json', device=torch.device('cpu'))
            record['horizons'] = saved['horizons']
            record['seconds'] = saved['seconds']
            record['updates'] = saved['update']
        except FloatingPointError as e:
            record['failure'] = str(e)
        if module_sha256(parent) != record['parent_hash']:
            raise AssertionError('shadow evaluation mutated parent')
        return put(directory/name, record)


def arm_job(payload):
    q, row, directory, device, count = payload
    initialize_worker(device)
    return arm(q, row, directory, device, static_count=count)


def control_specs(row):
    c = verified_from(row).cost
    return {'PARAM': c.resident_parameters,
            'MAC': c.forward_macs_per_example//8 if c.forward_macs_per_example%8 == 0 else None}


def transfer_specs(block, selections):
    from .catalog import queries
    jobs, refs = [], []
    for q in queries(block):
        base = ART/'contexts'/query_key(q)
        jobs.append((q, None, str(base/'NOOP'), None))
        for i, selected in enumerate(selections):
            row = selected['program']
            if row is None:
                refs.append({'query': q, 'index': i, 'selected': selected, 'missing': True})
                continue
            jobs.append((q, row, str(base/f'Q{i}'), None))
            controls = {}
            for label, count in control_specs(row).items():
                controls[label] = None if count is None else str(base/f'Q{i}_STATIC_{count}')
                if count is not None:
                    jobs.append((q, row, controls[label], count))
            refs.append({'query': q, 'index': i, 'selected': selected, 'missing': False,
                         'path': str(base/f'Q{i}'), 'controls': controls})
    # Exact resource/seed/source equality permits sharing PARAM/MAC for one Q only.
    return list({j[2]: j for j in jobs}.values()), refs


def receiver_features(parent, q):
    """Only 64 A_qual/B_train examples; no future candidate observation."""
    data = data_for(q)
    before, rng = module_sha256(parent), capture_rng()
    clone = copy.deepcopy(parent)
    device = next(clone.parameters()).device
    values, calls = [], 0
    try:
        for name in ('a_qual', 'b_train'):
            panel = data[name]
            x, y, _ = panel.device_tensors(device)
            x, y = x[:64], y[:64]
            with torch.no_grad():
                if panel.mechanism.episodic:
                    e = x.reshape(-1, 2, 8, 48)
                    z0, state, _ = clone(e[:,0], {})
                    z1, _, _ = clone(e[:,1], state)
                    z = torch.stack((z0,z1),1).flatten(0,1)
                else:
                    z, _, _ = clone(x,{})
                values += [float(x.mean()), float(x.square().mean().sqrt()),
                           float(z.mean()), float(z.square().mean().sqrt()),
                           float(torch.nn.functional.cross_entropy(z,y)),
                           float((z.argmax(-1)==y).float().mean()),
                           float(panel.mechanism.episodic)]
                # Preserve real token geometry without inventing a CNN over instructions.
                values += x.mean((0,2)).cpu().tolist()
                values += x.square().mean((0,2)).sqrt().cpu().tolist()
            calls += len(y)
        values += [float(parent.gates['P'].detach().tanh()), float(q['q_site']=='POST_BODY')]
    finally:
        restore_rng(rng)
    if module_sha256(parent) != before:
        raise AssertionError('receiver probe mutated parent')
    return {'values': values, 'organism_example_calls': calls, 'backwards': 0,
            'updates': 0, 'outer_panels_used': False}
