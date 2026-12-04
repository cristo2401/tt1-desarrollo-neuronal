"""Isolated worker. No auditor, human program or evaluation-label imports."""
import os
import time
import concurrent.futures as cf
import multiprocessing as mp
import numpy as np
import torch
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from .common import ART, settings, seed, design, guard, put, initialize
from .factory import pool, FACTORIES
from .experiment import parent_job, arm_job, path_for, result, value, memory_vector
from .learning import fit_models, verify_models, scores, KINDS

BEGAN = 0.
PREVIOUS = 0.
LEDGER = None


def check_stop():
    guard()
    if LEDGER is not None:
        LEDGER['sessions'][-1]['seconds'] = time.perf_counter()-BEGAN
        save_json(ART/'sessions.json', LEDGER)
    if PREVIOUS+time.perf_counter()-BEGAN > settings()['max_seconds']:
        raise RuntimeError('time budget reached; progress saved')


def parallel(fn, jobs):
    jobs = list(jobs); rows = []
    with cf.ProcessPoolExecutor(max_workers=12, mp_context=mp.get_context('spawn')) as ex:
        futures = [ex.submit(fn, j) for j in jobs]
        try:
            for i, f in enumerate(cf.as_completed(futures), 1):
                rows.append(f.result())
                if i % 64 == 0 or i == len(jobs):
                    print(f'{fn.__name__} {i}/{len(jobs)}', flush=True); check_stop()
        except BaseException:
            for f in futures:
                f.cancel()
            raise
    return rows


def pool_job(p):
    # Spawned descriptor workers also use one thread and deterministic kernels.
    from .common import initialize_worker
    initialize_worker('cpu')
    return pool(p)


def parents(split, layouts, begin=0, end=16):
    queries = [q for q in design(split, 16) if q['layout'] in layouts and begin <= q['replica'] < end]
    rows = sorted(parallel(parent_job, queries), key=lambda r: r['query']['id'])
    for layout in layouts:
        group = [p for p in rows if p['query']['layout'] == layout]
        if sum(p['qualified'] for p in group)/len(group) < .9:
            raise RuntimeError('parent coverage below 90%; no resampling')
    return [p for p in rows if p['qualified']]


def unique_actions(b):
    return list({a['id']: a for a in [b['NOOP']]+[a for f in FACTORIES for a in b[f]]}.values())


def collect(ps, evaluation=False, selector=False):
    parallel(pool_job, ps)
    jobs = [(p['query'], a, 'probe', None) for p in ps for a in unique_actions(pool(p))]
    parallel(arm_job, jobs)
    if evaluation:
        decide(ps, selector)
    jobs = [(p['query'], a, 'final', None) for p in ps for a in unique_actions(pool(p))]
    if evaluation:
        for r in load_json(ART/'decisions_evaluation.json')['rows']:
            if r['factory'] == 'FUNCTIONAL' and r['method'] == 'BEST256' and r['action']['program'] is not None:
                q = next(p['query'] for p in ps if p['query']['id'] == r['context'])
                jobs.append((q, r['action'], 'final', r['action']['program']['cost']['resident_parameters']))
    parallel(arm_job, jobs)


def pilot_gates(ps):
    detail = {}
    for layout in sorted({p['query']['layout'] for p in ps}):
        gains, memory_blocks, headroom, ranges = [], 0, [], []
        for p in [p for p in ps if p['query']['layout'] == layout]:
            q = p['query']; b = pool(p); baseline = value(q, b['NOOP'], 'final')
            actions = unique_actions(b); finals = [value(q, a, 'final') for a in actions]
            gains.append(max(finals)-baseline)
            if layout == 'SET':
                found = any(v-baseline >= .02 and memory_vector(result(q, a, 'final')['memory'])[0] >= .02
                            for a, v in zip(actions, finals))
                memory_blocks += int(found)
            aa = [b['NOOP']]+b['FUNCTIONAL']
            best = max(aa, key=lambda a: value(q, a, 'probe'))
            f = [value(q, a, 'final') for a in aa]
            headroom.append(max(f)-value(q, best, 'final')); ranges.append(max(f)-min(f))
        useful = np.mean(gains) >= .02 and sum(v > 0 for v in gains) >= 6 and (layout != 'SET' or memory_blocks >= 2)
        rank = np.mean(headroom) >= .005 and sum(v >= .01 for v in ranges) >= 6
        detail[layout] = {'useful': bool(useful), 'selector_opportunity': bool(useful and rank),
            'gain_mean_pp': float(100*np.mean(gains)), 'positive_blocks': sum(v > 0 for v in gains),
            'memory_useful_blocks': memory_blocks, 'functional_headroom_pp': float(100*np.mean(headroom)),
            'informative_range_blocks': sum(v >= .01 for v in ranges), 'blocks': len(gains)}
    return put(ART/'pilot_gates.json', {'families': detail, 'evaluation_used': False})


def decide(ps, selector):
    if (ART/'decisions_evaluation.json').exists():
        return load_json(ART/'decisions_evaluation.json')
    if selector:
        verify_models()
    rows = []
    for p in ps:
        b = pool(p); q = p['query']
        for factory in FACTORIES:
            actions = [b['NOOP']]+b[factory]
            for method in (('BEST256', 'SIZE', 'RANDOM')+KINDS if selector else ('BEST256', 'SIZE', 'RANDOM')):
                if method in KINDS:
                    values = scores(p, actions, b['NOOP'], method); i = max(range(len(actions)), key=lambda j: values[j])
                elif method == 'BEST256':
                    values = [value(q, a, 'probe') for a in actions]; i = max(range(len(actions)), key=lambda j: values[j])
                elif method == 'SIZE':
                    values = [0 if a['program'] is None else a['program']['cost']['resident_parameters'] for a in actions]
                    i = max(range(len(actions)), key=lambda j: values[j])
                else:
                    values = []; i = int(torch.randint(len(actions), (), generator=torch.Generator().manual_seed(seed(q['id'], factory, 'random'))))
                rows.append({'context': q['id'], 'factory': factory, 'method': method,
                    'action': actions[i], 'scores': values, 'logical_adaptation_updates': 3328})
    return put(ART/'decisions_evaluation.json', {'rows': rows, 'selector_executed': selector,
        'finals_used': False, 'outer_used': False, 'created_unix': time.time()})


def run():
    global BEGAN, PREVIOUS, LEDGER
    if os.environ.get('GALAXY46R1_ISOLATED') != '1':
        raise RuntimeError('scientific campaign requires sandbox')
    initialize(); guard()
    with worker_lock(ART/'.campaign.lock'):
        if (ART/'complete.json').exists():
            return
        BEGAN = time.perf_counter()
        ledger_path = ART/'sessions.json'
        ledger = load_json(ledger_path) if ledger_path.exists() else {'sessions': []}
        LEDGER = ledger
        PREVIOUS = load_json(ART/'implant_eligibility.json')['session_seconds']
        PREVIOUS += sum(s.get('seconds', 0.) for s in ledger['sessions'])
        for s in ledger['sessions']:
            if s['status'] == 'RUNNING':
                # Charge an additional minute after an ungraceful shutdown;
                # never claim exact wall time for the missing heartbeat.
                PREVIOUS += 60
                s['seconds'] += 60; s['status'] = 'INTERRUPTED_ESTIMATED'
        # Completed or interrupted sessions are charged their latest heartbeat;
        # checkpointed fit time remains independently auditable per arm.
        entry = {'start_unix': time.time(), 'status': 'RUNNING', 'seconds': 0.}
        ledger['sessions'].append(entry); save_json(ledger_path, ledger)
        try:
            layouts = [l for l, v in load_json(ART/'implant_eligibility.json')['families'].items() if v['eligible']]
            ps = parents('train', layouts, 0, 8); collect(ps)
            gates = pilot_gates(ps)
            retained = [l for l, v in gates['families'].items() if v['useful']]
            selector = any(v['selector_opportunity'] for v in gates['families'].values())
            print(f'PILOT GATES: {gates}', flush=True)
            if retained:
                rest = parents('train', retained, 8, 16); collect(rest)
                train = [p for p in ps if p['query']['layout'] in retained]+rest
                put(ART/'parents_train.json', {'qualified_ids': [p['query']['id'] for p in train]})
                if selector:
                    fit_models(train, check_stop)
                else:
                    put(ART/'selector_skipped.json', {'reason': 'no preregistered pilot opportunity'})
                # Fresh evaluation starts only after training and model seal.
                evaluation = parents('evaluation', retained)
                put(ART/'parents_evaluation.json', {'qualified_ids': [p['query']['id'] for p in evaluation],
                    'planned': 16*len(retained), 'coverage': len(evaluation)/(16*len(retained))})
                collect(evaluation, evaluation=True, selector=selector)
            put(ART/'complete.json', {'retained_families': retained, 'selector_executed': selector,
                'evaluation_executed': bool(retained), 'galaxy5_open': False})
            entry['status'] = 'COMPLETE'
        finally:
            entry['seconds'] = time.perf_counter()-BEGAN
            if entry['status'] == 'RUNNING':
                entry['status'] = 'INTERRUPTED'
            save_json(ledger_path, ledger)


if __name__ == '__main__':
    run()
