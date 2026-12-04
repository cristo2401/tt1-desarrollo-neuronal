import os
import time
import concurrent.futures as cf
import multiprocessing as mp
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from .common import ART, put, initialize, initialize_worker, settings, guard, design
from .factory import pool, actions
from .experiment import parent_job, arm_job
from .learning import fit_models, verify_legacy
from .selection import decisions, calibrate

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
            for f in fs: f.cancel()
            raise
    return rows

def pool_job(p):
    initialize_worker('cpu'); b = pool(p)
    return {'context': p['query']['id'], 'bank': len(b['bank'])}

def parents(split):
    rows = sorted(parallel(parent_job, design(split)), key=lambda p: p['query']['id'])
    coverage = {}
    for family in ('SET', 'GRID'):
        group = [p for p in rows if p['query']['layout'] == family]
        coverage[family] = sum(p['qualified'] for p in group)/len(group)
        if coverage[family] < .9: raise RuntimeError('parent coverage below 90%; no replacement')
    qualified = [p for p in rows if p['qualified']]
    put(ART/f'parents_{split}.json', {'qualified_ids': [p['query']['id'] for p in qualified],
        'planned': len(rows), 'coverage': coverage,
        'unqualified_ids': [p['query']['id'] for p in rows if not p['qualified']]})
    return qualified

def probes(ps):
    parallel(pool_job, ps)
    parallel(arm_job, [(p['query'], a, 'probe', None) for p in ps for a in actions(pool(p))])

def finals(ps):
    parallel(arm_job, [(p['query'], a, 'final', None) for p in ps for a in actions(pool(p))])

def run():
    global BEGAN, PREVIOUS, LEDGER
    if os.environ.get('GALAXY46R3_ISOLATED') != '1': raise RuntimeError('sandbox required')
    initialize(); guard(); verify_legacy()
    with worker_lock(ART/'.campaign.lock'):
        if (ART/'complete.json').exists(): return
        LEDGER = load_json(ART/'sessions.json') if (ART/'sessions.json').exists() else {'sessions': []}
        for s in LEDGER['sessions']:
            if s['status'] == 'RUNNING': s['seconds'] += 60; s['status'] = 'INTERRUPTED_ESTIMATED'
        PREVIOUS = sum(s['seconds'] for s in LEDGER['sessions']); BEGAN = time.perf_counter()
        entry = {'start_unix': time.time(), 'status': 'RUNNING', 'seconds': 0.}; LEDGER['sessions'].append(entry)
        save_json(ART/'sessions.json', LEDGER)
        try:
            train = parents('train'); probes(train); finals(train); fit_models(train, check_stop)
            calibration = parents('calibration'); probes(calibration)
            decisions(calibration, 'calibration'); finals(calibration)
            rule = calibrate(calibration); print('FROZEN CALIBRATION: '+str(rule['chosen']), flush=True)
            evaluation = parents('evaluation'); probes(evaluation)
            dd = decisions(evaluation, 'evaluation'); finals(evaluation)
            by_id = {p['query']['id']: p for p in evaluation}
            jobs = []
            for r in dd['rows']:
                if r['method'] == 'ADAPTIVE' and r['action']['program'] is not None:
                    jobs.append((by_id[r['context']]['query'], r['action'], 'final',
                                 r['action']['program']['cost']['resident_parameters']))
            parallel(arm_job, jobs)
            put(ART/'complete.json', {'evaluation_contexts': len(evaluation), 'calibration_rule': rule['chosen'],
                'created_unix': time.time(), 'galaxy5_open': False})
            entry['status'] = 'COMPLETE'
        finally:
            entry['seconds'] = time.perf_counter()-BEGAN
            if entry['status'] == 'RUNNING': entry['status'] = 'INTERRUPTED'
            save_json(ART/'sessions.json', LEDGER)

if __name__ == '__main__': run()
