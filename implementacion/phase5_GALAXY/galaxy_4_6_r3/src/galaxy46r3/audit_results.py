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
    from .factory import actions
    verify(); verify_models(); load_json(ART/'complete.json')
    if (OUT/'analysis.json').exists(): return load_json(OUT/'analysis.json')
    began = time.perf_counter()
    ids = load_json(ART/'parents_evaluation.json')['qualified_ids']
    ps = {i: load_json(ART/'parents'/i/'result.json') for i in ids}
    pools = {i: load_json(ART/'pools'/(i+'.json')) for i in ids}
    decisions = load_json(ART/'decisions_evaluation.json')['rows']; jobs = {}
    for i, p in ps.items():
        q = p['query']; jobs[key(q, None)] = (q, None, None)
        for a in actions(pools[i]): jobs[key(q, a)] = (q, a, None)
    for r in decisions:
        if r['method'] == 'ADAPTIVE' and r['action']['program'] is not None:
            q = ps[r['context']]['query']; a = r['action']; n = a['program']['cost']['resident_parameters']
            jobs[key(q, a, n)] = (q, a, n)
    measured = dict(zip(jobs, parallel(measurement, jobs.values()))); groups = {}
    for r in decisions:
        q = ps[r['context']]['query']; a = r['action']
        groups[r['method'], q['id']] = measured[key(q, a)]
        if r['method'] == 'ADAPTIVE':
            n = None if a['program'] is None else a['program']['cost']['resident_parameters']
            groups['STATIC_ADAPTIVE', q['id']] = measured[key(q, a, n)]
    for i, p in ps.items():
        q = p['query']; b = pools[i]
        groups['PARENT', i] = measured[key(q, None)]
        groups['NOOP', i] = measured[key(q, b['NOOP'])]
        groups['ORACLE_OUTER', i] = max([measured[key(q, a)] for a in actions(b)], key=lambda v: v['B'])
    rows = [{'method': m, 'context': i, 'family': ps[i]['query']['layout'],
             **{k: v[k] for k in ('A', 'B', 'parameters')}} for (m, i), v in groups.items()]
    means = {}
    names = sorted({r['method'] for r in rows})
    for name in names:
        rr = [r for r in rows if r['method'] == name]
        means[name] = {'blocks': len(rr), **{k: float(np.mean([r[k] for r in rr])) for k in ('A', 'B', 'parameters')},
            'by_family': {f: {k: float(np.mean([r[k] for r in rr if r['family'] == f])) for k in ('A', 'B', 'parameters')}
                          for f in ('SET', 'GRID')}}
    comparisons = {}
    def compare(a, b, family=None):
        common = [i for i in ids if family is None or ps[i]['query']['layout'] == family]
        label = (family or 'ALL')+'/'+a+' minus '+b
        comparisons[label] = {k: contrast([groups[a, i][k]-groups[b, i][k] for i in common],
            [ps[i]['query']['layout'] for i in common], [label, k]) for k in ('A', 'B')}
        return comparisons[label]['B']
    for name in names:
        if name not in ('SHORT', 'PARENT', 'ORACLE_OUTER'):
            for family in (None, 'SET', 'GRID'): compare(name, 'SHORT', family)
    for a, b in [('RANK', 'OLD_RANK'), ('MSE', 'OLD_MSE'), ('RANK', 'MSE'), ('RESIDUAL', 'MSE'),
                 ('RIDGE', 'MSE'), ('ADAPTIVE', 'STATIC_ADAPTIVE'), ('ADAPTIVE', 'NOOP'), ('ADAPTIVE', 'ORACLE_OUTER')]:
        compare(a, b)
    primary = comparisons['ALL/ADAPTIVE minus SHORT']['B']
    cov = load_json(ART/'parents_evaluation.json')['coverage']
    passed = primary['mean_pp'] >= .5 and primary['ci95_pp'][0] > 0 and min(primary['by_family_pp'].values()) >= 0 and min(cov.values()) >= .9
    lookup = {(r['context'], r['method']): r for r in decisions}; selection = {}
    for name in sorted({r['method'] for r in decisions}):
        selection[name] = {}
        for f in ('SET', 'GRID'):
            ii = [i for i in ids if ps[i]['query']['layout'] == f]
            losses = [groups[name, i]['B']-groups['SHORT', i]['B'] for i in ii]
            selection[name][f] = {'blocks': len(ii),
                'changes_from_short': sum(lookup[i, name]['index'] != lookup[i, 'SHORT']['index'] for i in ii),
                'loss_over_2pp_blocks': sum(d < -.02 for d in losses),
                'mean_oracle_regret_pp': float(100*np.mean([groups['ORACLE_OUTER', i]['B']-groups[name, i]['B'] for i in ii])),
                'hits_outer_best': sum(groups[name, i]['B'] == groups['ORACLE_OUTER', i]['B'] for i in ii)}
    memories = {}
    for name in ('SHORT', 'OLD_RANK', 'RANK', 'RESIDUAL', 'RIDGE', 'ADAPTIVE', 'NOOP'):
        rr = [v for (m, i), v in groups.items() if m == name and ps[i]['query']['layout'] == 'SET' and v.get('memory_Q', {}).get('applicable')]
        if rr:
            memories[name] = {slot: {'second_accuracy': float(np.mean([v[slot]['second_natural']['accuracy'] for v in rr])),
                'reset': contrast([memory_vector(v[slot])[0] for v in rr], ['SET']*len(rr), [name, slot, 'reset']),
                'permutation': contrast([memory_vector(v[slot])[1] for v in rr], ['SET']*len(rr), [name, slot, 'permutation']),
                'nonzero_logit_effect_blocks': sum(v[slot]['natural_reset_rms'] > 0 for v in rr)} for slot in ('memory_Q', 'memory_all')}
    accounting = defaultdict(int); seconds = 0.; failures = []
    for p in (ART/'arms').rglob('result.json'):
        r = load_json(p); accounting['arm_fits'] += 1
        accounting['organism_updates'] += r['updates']; accounting['examples'] += r.get('examples', 0); seconds += r['seconds']
        if r.get('failure'): failures.append({'path': str(p), 'failure': r['failure']})
    for p in (ART/'parents').glob('*/result.json'):
        accounting['parents'] += 1; accounting['organism_updates'] += 256; seconds += load_json(p)['seconds']
    return put(OUT/'analysis.json', {'primary_passed': bool(passed), 'primary': primary,
        'means': means, 'comparisons': comparisons, 'selection': selection, 'memories': memories,
        'accounting': dict(accounting), 'failures': failures, 'sum_organism_fit_seconds_not_wall': seconds,
        'scientific_sessions': load_json(ART/'sessions.json'), 'auditor_seconds': time.perf_counter()-began,
        'calibration': load_json(ART/'calibration_rule.json'), 'models': load_json(ART/'model_seal.json')['records'],
        'rows': rows, 'outer_oracle_optimistic': True, 'galaxy5_open': False})
