"""Outer-label auditor; excluded from the scientific namespace."""
import concurrent.futures as cf
import multiprocessing as mp
from collections import defaultdict
import numpy as np
import torch
from galaxy35.training import measure
from galaxy4r1.runtime import restore
from galaxy4r1.probes import memory_probe
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.twins import module_sha256
from .common import ART, OUT, initialize_worker, put, verify, seed
from .data import panels
from .experiment import path_for, memory_vector
from .factory import FACTORIES
from .learning import verify_models


def measurement(payload):
    q, a, count = payload; initialize_worker('cpu')
    folder = ART/'parents'/q['id'] if a is None else path_for(q, a, 'final', count)[0]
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


def stratified(values, layouts, label):
    x = np.asarray(values, dtype=float); layouts = np.asarray(layouts)
    rng = np.random.default_rng(seed('audit_bootstrap', label))
    draws, means = [], {}
    for layout in sorted(set(layouts)):
        g = x[layouts == layout]
        draws.append(g[rng.integers(len(g), size=(10000, len(g)))].mean(1))
        means[layout] = float(100*g.mean())
    sample = np.stack(draws).mean(0)
    return {'mean_pp': float(np.mean(list(means.values()))),
            'ci95_pp': (100*np.quantile(sample, [.025, .975])).tolist(),
            'by_layout_pp': means, 'blocks': len(x), 'positive_blocks': int((x > 0).sum())}


def analyze():
    verify('A'); verify('B')
    complete = load_json(ART/'complete.json')
    if not complete['evaluation_executed']:
        return put(OUT/'analysis.json', {'evaluation_executed': False,
            'pilot_gates': load_json(ART/'pilot_gates.json'), 'conclusion': 'factory pilot did not pass'})
    if complete['selector_executed']:
        verify_models()
    ids = load_json(ART/'parents_evaluation.json')['qualified_ids']
    ps = {i: load_json(ART/'parents'/i/'result.json') for i in ids}
    pools = {i: load_json(ART/'pools'/(i+'.json')) for i in ids}
    jobs = {}
    def key(q, a, count=None):
        return str(ART/'parents'/q['id'] if a is None else path_for(q, a, 'final', count)[0])
    for i, p in ps.items():
        q = p['query']; b = pools[i]
        jobs[key(q, None)] = (q, None, None)
        for a in [b['NOOP']]+[a for f in FACTORIES for a in b[f]]:
            jobs[key(q, a)] = (q, a, None)
    decisions = load_json(ART/'decisions_evaluation.json')['rows']
    for r in decisions:
        if r['factory'] == 'FUNCTIONAL' and r['method'] == 'BEST256' and r['action']['program'] is not None:
            q = ps[r['context']]['query']; a = r['action']; n = a['program']['cost']['resident_parameters']
            jobs[key(q, a, n)] = (q, a, n)
    with cf.ProcessPoolExecutor(max_workers=12, mp_context=mp.get_context('spawn')) as ex:
        measured = dict(zip(jobs, ex.map(measurement, jobs.values())))
    groups = {}
    for r in decisions:
        q = ps[r['context']]['query']; a = r['action']
        groups[r['factory']+'/'+r['method'], q['id']] = measured[key(q, a)]
        if r['factory'] == 'FUNCTIONAL' and r['method'] == 'BEST256':
            n = None if a['program'] is None else a['program']['cost']['resident_parameters']
            groups['FUNCTIONAL/STATIC', q['id']] = measured[key(q, a, n)]
    for i, p in ps.items():
        q = p['query']; b = pools[i]
        groups['PARENT', i] = measured[key(q, None)]
        groups['NOOP', i] = measured[key(q, b['NOOP'])]
        for f in FACTORIES:
            groups[f+'/ORACLE_OUTER', i] = max(
                [measured[key(q, a)] for a in [b['NOOP']]+b[f]], key=lambda r: r['B'])
    means = {}
    for name in sorted({m for m, i in groups}):
        values = [v for (m, i), v in groups.items() if m == name]
        means[name] = {**{k: float(np.mean([v[k] for v in values])) for k in ('A', 'B', 'parameters')},
            'blocks': len(values), 'by_layout': {
                l: {k: float(np.mean([v[k] for v in values if v['query']['layout'] == l]))
                    for k in ('A', 'B', 'parameters')} for l in complete['retained_families']}}
    pairs = [('FUNCTIONAL/BEST256', f'{f}/BEST256') for f in ('GENETIC', 'UNIFORM')]
    pairs += [('FUNCTIONAL/BEST256', n) for n in ('NOOP', 'FUNCTIONAL/SIZE', 'FUNCTIONAL/RANDOM', 'FUNCTIONAL/STATIC', 'FUNCTIONAL/ORACLE_OUTER')]
    if complete['selector_executed']:
        pairs += [('FUNCTIONAL/RANK', n) for n in ('FUNCTIONAL/MSE', 'FUNCTIONAL/BEST256', 'NOOP', 'FUNCTIONAL/ORACLE_OUTER')]
    comparisons = {}
    for a, b in pairs:
        common = [i for i in ids if (a, i) in groups and (b, i) in groups]
        comparisons[a+' minus '+b] = {
            k: stratified([groups[a, i][k]-groups[b, i][k] for i in common],
                          [ps[i]['query']['layout'] for i in common], [a, b, k]) for k in ('A', 'B')}
    coverage = load_json(ART/'parents_evaluation.json')['coverage']
    def passes(comp):
        v = comparisons[comp]['B']
        return bool(v['mean_pp'] >= .5 and v['ci95_pp'][0] > 0 and
                    all(x >= 0 for x in v['by_layout_pp'].values()) and coverage >= .9)
    factory_pass = all(passes('FUNCTIONAL/BEST256 minus '+f+'/BEST256') for f in ('GENETIC', 'UNIFORM'))
    selector_pass = complete['selector_executed'] and passes('FUNCTIONAL/RANK minus FUNCTIONAL/BEST256')
    memories = {}
    for name in means:
        rows = [v for (m, i), v in groups.items() if m == name and v.get('memory_Q', {}).get('applicable')]
        if rows:
            memories[name] = {s: {
                'second_accuracy': float(np.mean([v[s]['second_natural']['accuracy'] for v in rows])),
                'reset_effect_pp': float(100*np.mean([memory_vector(v[s])[0] for v in rows])),
                'permutation_effect_pp': float(100*np.mean([memory_vector(v[s])[1] for v in rows])),
                'nonzero_logit_effect_blocks': sum(v[s]['natural_reset_rms'] > 0 for v in rows),
                'positive_reset_blocks': sum(memory_vector(v[s])[0] > 0 for v in rows),
                'blocks': len(rows)} for s in ('memory_Q', 'memory_all')}
    rows = [{'method': m, 'context': i, 'layout': ps[i]['query']['layout'],
             **{k: v[k] for k in ('A', 'B', 'parameters')}} for (m, i), v in groups.items()]
    accounting = defaultdict(int); seconds = 0.; failures = []
    for p in (ART/'arms').rglob('result.json'):
        r = load_json(p); phase = r['identity']['phase']; accounting[phase+'_fits'] += 1
        accounting['organism_updates'] += r['updates']; accounting['examples'] += r.get('examples', 0)
        seconds += r['seconds']
        if r['failure']:
            failures.append({'path': str(p), 'reason': r['failure']})
    for p in (ART/'parents').rglob('result.json'):
        accounting['parents'] += 1; accounting['organism_updates'] += 256
    descriptors = {}
    for f in FACTORIES:
        aa = [a for b in pools.values() for a in b[f]]
        descriptors[f] = {'programs': len(aa), 'live_state_fraction': float(np.mean([a['behavior']['live'] for a in aa])),
            'mean_Q_parameters': float(np.mean([a['program']['cost']['resident_parameters'] for a in aa])),
            'mean_Q_MAC': float(np.mean([a['program']['cost']['forward_macs_per_example'] for a in aa])),
            'mean_Q_state_bytes': float(np.mean([a['program']['cost']['persistent_state_bytes_per_example'] for a in aa]))}
    return put(OUT/'analysis.json', {'evaluation_executed': True, 'factory_primary_passed': factory_pass,
        'selector_primary_passed': bool(selector_pass), 'selector_executed': complete['selector_executed'],
        'coverage': coverage, 'means': means, 'comparisons': comparisons, 'memories': memories,
        'rows': rows, 'descriptors': descriptors, 'accounting_BC': dict(accounting),
        'sum_arm_seconds_BC_not_wall_time': seconds, 'failures': failures,
        'pilot_gates': load_json(ART/'pilot_gates.json'), 'outer_oracles_are_optimistic': True,
        'galaxy5_open': False})
