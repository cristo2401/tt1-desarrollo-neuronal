"""Isolated scientific campaign; final outcomes never feed evaluation choices."""
import os
import time
import concurrent.futures as cf
import multiprocessing as mp
import numpy as np
import torch
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from galaxy45.experiment import metric
from .common import ART, put, initialize, initialize_worker, settings, guard, seed, design
from .factory import pool
from .experiment import parent_job, arm_job, result, value
from .learning import verify_models, scores, KINDS
from .staged import stage_job, result as prefix_result

FACTORIES = ('UNIFORM', 'FUNCTIONAL', 'CONTEXT', 'SPATIAL')
BEGAN = 0.
PREVIOUS = 0.
LEDGER = None


def check_stop():
    guard()
    if LEDGER is not None:
        LEDGER['sessions'][-1]['seconds'] = time.perf_counter()-BEGAN
        save_json(ART/'sessions.json', LEDGER)
    if PREVIOUS+time.perf_counter()-BEGAN > settings()['max_seconds']:
        raise RuntimeError('session budget reached; progress saved')


def parallel(fn, jobs):
    jobs = list(jobs); rows = []
    with cf.ProcessPoolExecutor(max_workers=settings()['workers'], mp_context=mp.get_context('spawn')) as ex:
        fs = [ex.submit(fn, j) for j in jobs]
        try:
            for i, f in enumerate(cf.as_completed(fs), 1):
                rows.append(f.result())
                if i % 32 == 0 or i == len(fs):
                    print(f'{fn.__name__} {i}/{len(fs)}', flush=True); check_stop()
        except BaseException:
            for f in fs:
                f.cancel()
            raise
    return rows


def pool_job(p):
    initialize_worker('cpu')
    return pool(p)


def parents(split):
    if split == 'replication':
        qs = design(split, 32)
    else:
        counts = {'GRID_MULTISCALE': 8} if split == 'pilot' else {'GRID_MULTISCALE': 32, 'GRID_LOCAL': 8, 'GRID_DISTANT': 8}
        qs = [{'id': f'G46R2_{split}_{m}_{i}', 'split': split, 'layout': 'GRID', 'mechanism': m, 'replica': i}
              for m, n in counts.items() for i in range(n)]
    rows = sorted(parallel(parent_job, qs), key=lambda p: p['query']['id'])
    coverage = {}
    for mechanism in sorted({q['mechanism'] for q in qs}):
        group = [p for p in rows if p['query']['mechanism'] == mechanism]
        coverage[mechanism] = sum(p['qualified'] for p in group)/len(group)
        if coverage[mechanism] < .9:
            raise RuntimeError('parent coverage below 90%; no resampling')
    qualified = [p for p in rows if p['qualified']]
    put(ART/f'parents_{split}.json', {'qualified_ids': [p['query']['id'] for p in qualified],
        'planned': len(qs), 'coverage': coverage, 'unqualified_ids': [p['query']['id'] for p in rows if not p['qualified']]})
    return qualified


def unique_actions(b, factories=FACTORIES):
    return list({a['id']: a for a in [b['NOOP']]+[a for f in factories for a in b[f]]}.values())


def replication(ps):
    parallel(pool_job, ps)
    parallel(arm_job, [(p['query'], a, 'probe', None) for p in ps for a in unique_actions(pool(p), ('FUNCTIONAL',))])
    path = ART/'decisions_replication.json'
    if not path.exists():
        rows = []
        for p in ps:
            b = pool(p); aa = [b['NOOP']]+b['FUNCTIONAL']; q = p['query']
            for method in ('BEST256', *KINDS):
                values = [value(q, a, 'probe') for a in aa] if method == 'BEST256' else scores(p, aa, b['NOOP'], method)
                i = max(range(len(aa)), key=lambda j: values[j])
                rows.append({'context': q['id'], 'factory': 'FUNCTIONAL', 'method': method, 'action': aa[i],
                             'scores': values, 'logical_adaptation_updates': 3328})
        put(path, {'rows': rows, 'finals_used': False, 'outer_used': False, 'created_unix': time.time()})
    decisions = load_json(path)['rows']
    jobs = [(p['query'], a, 'final', None) for p in ps for a in unique_actions(pool(p), ('FUNCTIONAL',))]
    by_id = {p['query']['id']: p['query'] for p in ps}
    for r in decisions:
        if r['method'] == 'RANK' and r['action']['program'] is not None:
            jobs.append((by_id[r['context']], r['action'], 'final', r['action']['program']['cost']['resident_parameters']))
    parallel(arm_job, jobs)


def promotion(aa, values, qid, factory):
    ordered = sorted(range(len(aa)), key=lambda j: (-values[j], j))
    remaining = ordered[2:]
    rng = torch.Generator().manual_seed(seed(qid, factory, 'explore_promotion'))
    exploratory = remaining[int(torch.randint(len(remaining), (), generator=rng))]
    return {'HALVING': ordered[:3], 'EXPLORE': ordered[:2]+[exploratory],
            'exploration_conditional_probability': 1/len(remaining)}


def spatial(ps, split):
    parallel(pool_job, ps)
    parallel(stage_job, [(p['query'], a, 128) for p in ps for a in unique_actions(pool(p))])
    promotion_path = ART/f'promotions_{split}.json'
    if not promotion_path.exists():
        rows = []
        for p in ps:
            q = p['query']; b = pool(p)
            for f in FACTORIES:
                aa = [b['NOOP']]+b[f]; values = [metric(prefix_result(q, a, 128), 128) for a in aa]
                rows.append({'context': q['id'], 'factory': f, 'values128': values, **promotion(aa, values, q['id'], f)})
        put(promotion_path, {'rows': rows, 'later_horizons_used': False, 'created_unix': time.time()})
    promotions = load_json(promotion_path)['rows']
    parallel(stage_job, [(p['query'], a, 256) for p in ps for a in unique_actions(pool(p))])
    by_id = {p['query']['id']: p for p in ps}; extended = {}
    for r in promotions:
        p = by_id[r['context']]; b = pool(p); aa = [b['NOOP']]+b[r['factory']]
        for i in set(r['HALVING']+r['EXPLORE']):
            extended[r['context'], aa[i]['id']] = (p['query'], aa[i], 512)
    parallel(stage_job, extended.values())
    decision_path = ART/f'decisions_{split}.json'
    if not decision_path.exists():
        rows = []
        for r in promotions:
            p = by_id[r['context']]; q = p['query']; b = pool(p); aa = [b['NOOP']]+b[r['factory']]
            for method in ('SHORT', 'HALVING', 'EXPLORE')+ (KINDS if r['factory'] == 'SPATIAL' else ()):
                ids = r[method] if method in ('HALVING', 'EXPLORE') else list(range(len(aa)))
                if method in KINDS:
                    values = scores(p, aa, b['NOOP'], method, lambda a: prefix_result(q, a, 256))
                else:
                    h = 512 if method in ('HALVING', 'EXPLORE') else 256
                    values = [metric(prefix_result(q, aa[i], h), h) for i in ids]
                index = ids[max(range(len(ids)), key=lambda j: values[j])]
                rows.append({'context': q['id'], 'factory': r['factory'], 'method': method, 'action': aa[index],
                             'eligible_indices': ids, 'scores': values, 'logical_adaptation_updates': 3328})
        put(decision_path, {'rows': rows, 'finals_used': False, 'outer_used': False, 'created_unix': time.time()})
    parallel(arm_job, [(p['query'], a, 'final', None) for p in ps for a in unique_actions(pool(p))])


def choose_horizon(ps):
    path = ART/'horizon_choice.json'
    if path.exists():
        return load_json(path)
    rows = load_json(ART/'decisions_pilot.json')['rows']
    chosen = {(r['context'], r['method']): r['action'] for r in rows if r['factory'] == 'SPATIAL'}
    evidence = {}
    for name in ('HALVING', 'EXPLORE'):
        gains = [value(p['query'], chosen[p['query']['id'], name], 'final')-
                 value(p['query'], chosen[p['query']['id'], 'SHORT'], 'final') for p in ps]
        evidence[name] = {'mean_pp': float(100*np.mean(gains)), 'positive_blocks': sum(v > 0 for v in gains),
                          'eligible': bool(np.mean(gains) >= .005 and sum(v > 0 for v in gains) >= 4), 'gains': gains}
    eligible = [k for k in ('HALVING', 'EXPLORE') if evidence[k]['eligible']]
    choice = max(eligible, key=lambda k: evidence[k]['mean_pp']) if eligible else 'SHORT'
    return put(path, {'choice': choice, 'evidence': evidence, 'pilot_inner_only': True, 'evaluation_seen': False,
                      'created_unix': time.time()})


def run():
    global BEGAN, PREVIOUS, LEDGER
    if os.environ.get('GALAXY46R2_ISOLATED') != '1':
        raise RuntimeError('scientific campaign requires sandbox')
    initialize(); guard(); verify_models()
    with worker_lock(ART/'.campaign.lock'):
        if (ART/'complete.json').exists():
            return
        LEDGER = load_json(ART/'sessions.json') if (ART/'sessions.json').exists() else {'sessions': []}
        for s in LEDGER['sessions']:
            if s['status'] == 'RUNNING':
                s['seconds'] += 60; s['status'] = 'INTERRUPTED_ESTIMATED'
        PREVIOUS = sum(s['seconds'] for s in LEDGER['sessions']); BEGAN = time.perf_counter()
        entry = {'start_unix': time.time(), 'status': 'RUNNING', 'seconds': 0.}; LEDGER['sessions'].append(entry)
        save_json(ART/'sessions.json', LEDGER)
        try:
            replication(parents('replication'))
            pilot = parents('pilot'); spatial(pilot, 'pilot')
            choice = choose_horizon(pilot); print(f'HORIZON CHOICE: {choice}', flush=True)
            evaluation = parents('spatial'); spatial(evaluation, 'spatial')
            put(ART/'complete.json', {'replication_complete': True, 'spatial_complete': True,
                'horizon_choice': choice['choice'], 'galaxy5_open': False})
            entry['status'] = 'COMPLETE'
        finally:
            entry['seconds'] = time.perf_counter()-BEGAN
            if entry['status'] == 'RUNNING':
                entry['status'] = 'INTERRUPTED'
            save_json(ART/'sessions.json', LEDGER)


if __name__ == '__main__':
    run()
