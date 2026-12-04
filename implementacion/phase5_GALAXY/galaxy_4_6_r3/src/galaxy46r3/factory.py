from collections import Counter
import numpy as np
import torch
from galaxy4r1.programs import Genome, root, row_for, check, mutate
from galaxy45.construction import physical_key
from galaxy46.construction import encode
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.durability import load_json
from .common import ART, put, seed, digest, settings
from .spatial import descriptor as spatial_descriptor, indices as spatial_indices
from galaxy4r1.programs import verified
from .behavior import descriptor, functional_indices

FACTORIES = ('FUNCTIONAL', 'SPATIAL')


def structural_group(row):
    p = verified(row).physical_program.to_dict()
    return digest({'layout': p['layout'], 'nodes': [(n['op'], n['inputs']) for n in p['nodes']],
                   'output': p['output']})


def partition(group):
    bucket = int(digest(['G46R3_GRAPH_SPLIT_V1', group]), 16) % 10
    return 'train' if bucket < 6 else 'calibration' if bucket < 8 else 'evaluation'


def actions(b):
    return [b['NOOP']]+b['FUNCTIONAL' if b['query']['layout'] == 'SET' else 'SPATIAL']



def make_action(parent, row, trace):
    site = 'PRE_BODY'
    a = {'action': 'NOOP' if row is None else 'ADD_Q', 'program': row,
         'edit': None, 'edits': [], 'trace_r1': trace,
         'root_hash': parent['source']['program_sha256'], 'parent_hash': parent['parent_hash'],
         'site': site, 'plasticity': 'ALL'}
    a['id'] = physical_key(a)
    return a


def construct(parent, attempt):
    q = parent['query']; s = seed(q['id'], 'functional_bank', attempt)
    rng = torch.Generator().manual_seed(s)
    depth = (1, 2, 4, 8)[int(torch.randint(4, (), generator=rng))]
    fresh = attempt % 4 == 0
    g = root(rng, q['layout'], SearchStratum.CROSS_CALL_STATE, 768, 'G1') if fresh else Genome.from_dict(parent['source']['builder'])
    traces = []
    for _ in range(depth):
        g, t = mutate(g, rng, 'G1', 'M1'); traces.append(t)
    row = row_for(g, lineage=q['id'], origin={'attempt': attempt, 'fresh': fresh, 'depth': depth})
    check(row)
    return row, {'attempt': attempt, 'seed': s, 'fresh': fresh, 'depth': depth, 'mutations': traces}


def validate(parent, a):
    expected = make_action(parent, a['program'], a['trace_r1'])
    for k in ('id', 'parent_hash', 'root_hash', 'site', 'plasticity', 'action'):
        if a[k] != expected[k]:
            raise ValueError(f'action contract: {k}')
    if a['program'] is None:
        if a['trace_r1'] is not None:
            raise ValueError('NOOP trace')
        return
    row, trace = construct(parent, a['trace_r1']['attempt'])
    if trace != a['trace_r1'] or row['program_sha256'] != a['program']['program_sha256']:
        raise ValueError('construction replay mismatch')
    check(a['program'])
    if partition(structural_group(a['program'])) != parent['query']['split']:
        raise ValueError('candidate group outside split')


def pool(parent):
    q = parent['query']; out = ART/'pools'/(q['id']+'.json')
    if out.exists():
        return load_json(out)
    bank = {}; rejected = Counter(); attempts = []
    target = settings()['bank_size']
    for attempt in range(settings()['bank_attempts']):
        try:
            row, trace = construct(parent, attempt)
            if row['program_sha256'] in bank:
                rejected['duplicate'] += 1
                attempts.append({'attempt': attempt, 'status': 'duplicate', 'hash': row['program_sha256']})
                continue
            group = structural_group(row)
            if partition(group) != q['split']:
                rejected['split_filter'] += 1
                continue
            b = descriptor(row)
            a = make_action(parent, row, trace); a['behavior'] = b; a['structural_group'] = group
            if target == 512:
                a['spatial'] = spatial_descriptor(row)
            bank[row['program_sha256']] = a
            attempts.append({'attempt': attempt, 'status': 'accepted', 'hash': row['program_sha256']})
        except (ValueError, TypeError, FloatingPointError) as e:
            rejected[type(e).__name__+':'+str(e)] += 1
            attempts.append({'attempt': attempt, 'status': 'rejected', 'reason': str(e)})
        if len(bank) == target:
            break
    ordered = [bank[h] for h in sorted(bank)]
    if len(ordered) != target:
        raise RuntimeError('bank did not fill; no silent smaller bank')
    rng = torch.Generator().manual_seed(seed(q['id'], 'uniform_bank'))
    uniform = torch.randperm(len(ordered), generator=rng)[:8].tolist()
    vectors = np.asarray([encode(a['program']) for a in ordered])
    genetic = [0]
    for _ in range(7):
        distance = np.abs(vectors[:, None, :]-vectors[genetic][None, :, :]).mean(2).min(1)
        distance[genetic] = -1
        genetic.append(int(distance.argmax()))
    functional = functional_indices(ordered)
    extra = {}
    if target == 512:
        extra = {name: [ordered[i] for i in spatial_indices(ordered, name)] for name in ('CONTEXT', 'SPATIAL')}
    return put(out, {**extra, 'query': q, 'NOOP': make_action(parent, None, None),
        'UNIFORM': [ordered[i] for i in uniform], 'GENETIC': [ordered[i] for i in genetic],
        'FUNCTIONAL': [ordered[i] for i in functional], 'bank': ordered,
        'attempts': attempts, 'rejections': dict(rejected),
        'uniform_conditional_probabilities': [1/(target-j) for j in range(8)],
        'other_propensities': 'unknown after rejection, deduplication and deterministic archive; no IPW'})
