"""Outer auditor. No decisions or training adaptation from these measurements."""
import time
import concurrent.futures as cf
import multiprocessing as mp
from collections import defaultdict
import numpy as np
import torch
from galaxy35.training import measure
from galaxy4r1.runtime import restore
from galaxy4r1.probes import memory_probe
from neurodev_galaxy2.durability import load_json, load_checkpoint
from neurodev_galaxy2.twins import module_sha256
from .common import ART, OUT, initialize_worker, put, verify, seed
from .data import panels
from .experiment import path_for, memory_vector
from .learning import verify_models
from .audit_controls import job as control_job


def key(q, a, count=None):
    return str(ART/'parents'/q['id'] if a is None else path_for(q, a, 'final', count)[0])


def measurement(payload):
    q, a, count = payload; initialize_worker('cpu'); folder = __import__('pathlib').Path(key(q, a, count))
    out = OUT/'measurements'/q['id']/(folder.name+'.json')
    if out.exists():
        return load_json(out)
    r = load_json(folder/'result.json')
    if r.get('failure'):
        return put(out, {'query': q, 'A': 0., 'B': 0., 'parameters': r['resident_parameters'],
                         'failure': r['failure'], 'source': str(folder)})
    m, _ = restore(folder/'checkpoint.json')
    expected = r['parent_hash'] if a is None else r['model_hash']
    if module_sha256(m) != expected:
        raise ValueError('final model hash mismatch')
    d = panels(q, outer=True)
    measured = {'query': q, 'A': measure(m, d['a_eval'], torch.device('cpu'))['accuracy'],
        'B': measure(m, d['b_eval'], torch.device('cpu'))['accuracy'],
        'parameters': sum(v.numel() for v in m.parameters()), 'failure': None, 'source': str(folder),
        'A_panel': d['a_eval'].manifest(), 'B_panel': d['b_eval'].manifest(),
        'memory_Q': memory_probe(m, d['b_eval'], slot='Q'),
        'memory_all': memory_probe(m, d['b_eval'], slot=None)}
    return put(out, measured)


def contrast(values, strata, label):
    x = np.asarray(values, dtype=float); strata = np.asarray(strata)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('invalid contrast')
    rng = np.random.default_rng(seed('audit_bootstrap', label)); draws, means = [], {}
    for s in sorted(set(strata)):
        g = x[strata == s]; draws.append(g[rng.integers(len(g), size=(10000, len(g)))].mean(1))
        means[s] = float(100*g.mean())
    return {'mean_pp': float(np.mean(list(means.values()))),
        'ci95_pp': (100*np.quantile(np.stack(draws).mean(0), [.025, .975])).tolist(),
        'by_family_pp': means, 'blocks': len(x), 'positive_blocks': int((x > 0).sum())}


def parallel(fn, jobs):
    jobs = list(jobs); rows = []
    with cf.ProcessPoolExecutor(max_workers=12, mp_context=mp.get_context('spawn')) as ex:
        for i, r in enumerate(ex.map(fn, jobs), 1):
            rows.append(r)
            if i % 64 == 0 or i == len(jobs):
                print(f'audit {fn.__name__} {i}/{len(jobs)}', flush=True)
    return rows


def analyze():
    verify('R2'); verify_models(); load_json(ART/'complete.json')
    if (OUT/'analysis.json').exists():
        return load_json(OUT/'analysis.json')
    began = time.perf_counter()
    ids = sum([load_json(ART/f'parents_{s}.json')['qualified_ids'] for s in ('replication', 'spatial')], [])
    ps = {i: load_json(ART/'parents'/i/'result.json') for i in ids}
    pools = {i: load_json(ART/'pools'/(i+'.json')) for i in ids}
    decisions = sum([load_json(ART/f'decisions_{s}.json')['rows'] for s in ('replication', 'spatial')], [])
    jobs = {}
    for i, p in ps.items():
        q = p['query']; b = pools[i]; jobs[key(q, None)] = (q, None, None)
        factories = ('FUNCTIONAL',) if q['split'] == 'replication' else ('UNIFORM', 'FUNCTIONAL', 'CONTEXT', 'SPATIAL')
        for a in [b['NOOP']]+[a for f in factories for a in b[f]]:
            jobs[key(q, a)] = (q, a, None)
    for r in decisions:
        q = ps[r['context']]['query']; a = r['action']
        if q['split'] == 'replication' and r['method'] == 'RANK' and a['program'] is not None:
            n = a['program']['cost']['resident_parameters']; jobs[key(q, a, n)] = (q, a, n)
    measured = dict(zip(jobs, parallel(measurement, jobs.values())))
    controls = parallel(control_job, [(p['query'], kind) for p in ps.values() if p['query']['split'] == 'spatial'
                                      for kind in ('DSL_WITNESS', 'ORDERED_MLP', 'TINY_CNN')])
    groups = {}
    for r in decisions:
        q = ps[r['context']]['query']; a = r['action']; name = r['factory']+'/'+r['method']
        groups[name, q['id']] = measured[key(q, a)]
        if q['split'] == 'replication' and r['method'] == 'RANK':
            n = None if a['program'] is None else a['program']['cost']['resident_parameters']
            groups['STATIC_RANK', q['id']] = measured[key(q, a, n)]
    for i, p in ps.items():
        q = p['query']; b = pools[i]
        groups['PARENT', i] = measured[key(q, None)]; groups['NOOP', i] = measured[key(q, b['NOOP'])]
        fs = ('FUNCTIONAL',) if q['split'] == 'replication' else ('UNIFORM', 'FUNCTIONAL', 'CONTEXT', 'SPATIAL')
        for f in fs:
            groups[f+'/ORACLE_OUTER', i] = max([measured[key(q, a)] for a in [b['NOOP']]+b[f]], key=lambda v: v['B'])
    for r in controls:
        groups[r['kind'], r['query']['id']] = r
    rows = [{'method': m, 'context': i, 'split': ps[i]['query']['split'], 'family': ps[i]['query']['mechanism'],
             **{k: v[k] for k in ('A', 'B', 'parameters')}} for (m, i), v in groups.items()]
    means = {}
    for split in ('replication', 'spatial'):
        means[split] = {}
        for name in sorted({r['method'] for r in rows if r['split'] == split}):
            rr = [r for r in rows if r['split'] == split and r['method'] == name]
            means[split][name] = {'blocks': len(rr), **{k: float(np.mean([r[k] for r in rr])) for k in ('A', 'B', 'parameters')},
                'by_family': {f: {k: float(np.mean([r[k] for r in rr if r['family'] == f])) for k in ('A', 'B', 'parameters')}
                              for f in sorted({r['family'] for r in rr})}}
    comparisons = {}
    def compare(split, a, b, family=None):
        common = [i for i in ids if ps[i]['query']['split'] == split and (family is None or ps[i]['query']['mechanism'] == family)
                  and (a, i) in groups and (b, i) in groups]
        label = split+'/'+(family or 'ALL')+'/'+a+' minus '+b
        comparisons[label] = {k: contrast([groups[a, i][k]-groups[b, i][k] for i in common],
            [ps[i]['query']['mechanism'] for i in common], [label, k]) for k in ('A', 'B')}
        return comparisons[label]['B']
    rep = compare('replication', 'FUNCTIONAL/RANK', 'FUNCTIONAL/BEST256')
    for a, b in [('FUNCTIONAL/MSE', 'FUNCTIONAL/BEST256'), ('FUNCTIONAL/RANK', 'FUNCTIONAL/MSE'),
                 ('FUNCTIONAL/RANK', 'NOOP'), ('FUNCTIONAL/RANK', 'STATIC_RANK'), ('FUNCTIONAL/RANK', 'FUNCTIONAL/ORACLE_OUTER')]:
        compare('replication', a, b)
    for f in ('GRID_MULTISCALE', 'GRID_LOCAL', 'GRID_DISTANT'):
        for a, b in [('SPATIAL/SHORT', 'UNIFORM/SHORT'), ('SPATIAL/SHORT', 'CONTEXT/SHORT'),
                     ('CONTEXT/SHORT', 'FUNCTIONAL/SHORT'), ('SPATIAL/HALVING', 'SPATIAL/SHORT'),
                     ('SPATIAL/EXPLORE', 'SPATIAL/SHORT'), ('SPATIAL/RANK', 'SPATIAL/SHORT'),
                     ('SPATIAL/MSE', 'SPATIAL/SHORT'), ('SPATIAL/SHORT', 'NOOP'),
                     ('SPATIAL/SHORT', 'DSL_WITNESS'), ('SPATIAL/SHORT', 'TINY_CNN'),
                     ('SPATIAL/SHORT', 'ORDERED_MLP'), ('SPATIAL/SHORT', 'SPATIAL/ORACLE_OUTER')]:
            compare('spatial', a, b, f)
    def spatial_contrast(a, b):
        return comparisons['spatial/GRID_MULTISCALE/'+a+' minus '+b]['B']
    choice = load_json(ART/'horizon_choice.json')['choice']
    cov = load_json(ART/'parents_replication.json')['coverage']
    rep_pass = rep['mean_pp'] >= .5 and rep['ci95_pp'][0] > 0 and min(rep['by_family_pp'].values()) >= 0 and min(cov.values()) >= .9
    su = spatial_contrast('SPATIAL/SHORT', 'UNIFORM/SHORT'); sc = spatial_contrast('SPATIAL/SHORT', 'CONTEXT/SHORT')
    factory_pass = su['mean_pp'] >= 1 and su['ci95_pp'][0] > 0 and sc['mean_pp'] >= .5 and sc['ci95_pp'][0] > 0 and means['spatial']['SPATIAL/SHORT']['by_family']['GRID_MULTISCALE']['B'] >= .55
    hc = spatial_contrast('SPATIAL/'+choice, 'SPATIAL/SHORT') if choice != 'SHORT' else None
    horizon_pass = None if hc is None else hc['mean_pp'] >= .5 and hc['ci95_pp'][0] > 0
    memories = {}
    for name in means['replication']:
        rr = [v for (m, i), v in groups.items() if m == name and ps[i]['query']['split'] == 'replication' and v.get('memory_Q', {}).get('applicable')]
        if rr:
            memories[name] = {slot: {'second_accuracy': float(np.mean([v[slot]['second_natural']['accuracy'] for v in rr])),
                'reset': contrast([memory_vector(v[slot])[0] for v in rr], ['SET']*len(rr), [name, slot, 'reset']),
                'permutation': contrast([memory_vector(v[slot])[1] for v in rr], ['SET']*len(rr), [name, slot, 'permute']),
                'nonzero_logit_effect_blocks': sum(v[slot]['natural_reset_rms'] > 0 for v in rr)} for slot in ('memory_Q', 'memory_all')}
    accounting = defaultdict(int); seconds = 0.; failures = []
    for p in (ART/'arms').rglob('checkpoint.json'):
        ck = load_checkpoint(p, device=torch.device('cpu')); accounting['arm_fits'] += 1
        accounting['organism_updates'] += ck['update']; accounting['examples'] += ck['examples']; seconds += ck['seconds']
    for p in (ART/'parents').glob('*/result.json'):
        accounting['parents'] += 1; accounting['organism_updates'] += 256
        seconds += load_json(p)['seconds']
    for r in controls:
        accounting['control_updates'] += r['updates']; seconds += r['seconds']
    for p in (ART/'arms').rglob('result*.json'):
        r = load_json(p)
        if r.get('failure'):
            failures.append({'path': str(p), 'reason': r['failure']})
    descriptors = {}
    for f in ('UNIFORM', 'FUNCTIONAL', 'CONTEXT', 'SPATIAL'):
        aa = [a for i, b in pools.items() if ps[i]['query']['split'] == 'spatial' for a in b[f]]
        descriptors[f] = {'programs': len(aa), 'live_state_fraction': float(np.mean([a['behavior']['live'] for a in aa])),
            'spatial_eligible_fraction': float(np.mean([a['spatial']['eligible'] for a in aa])),
            **{k: float(np.mean([a['program']['cost'][k] for a in aa])) for k in
               ('resident_parameters', 'forward_macs_per_example', 'persistent_state_bytes_per_example')}}
    return put(OUT/'analysis.json', {'replication_primary_passed': bool(rep_pass), 'spatial_factory_primary_passed': bool(factory_pass),
        'horizon_primary_passed': None if horizon_pass is None else bool(horizon_pass), 'horizon_choice': choice,
        'means': means, 'comparisons': comparisons, 'memories': memories, 'rows': rows, 'descriptors': descriptors,
        'accounting': dict(accounting), 'failures': failures, 'sum_fit_seconds_not_wall': seconds,
        'auditor_session_seconds': time.perf_counter()-began, 'controls': controls,
        'scientific_sessions': load_json(ART/'sessions.json'), 'outer_oracles_optimistic': True, 'galaxy5_open': False})
