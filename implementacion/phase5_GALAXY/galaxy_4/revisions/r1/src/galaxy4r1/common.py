from __future__ import annotations

import contextlib
import os
import signal
import time
from pathlib import Path

from galaxy4.common import initialize_worker
from galaxy4.common import settings as legacy_settings
from galaxy35.common import put, resource_guard
from neurodev_galaxy2.durability import derived_seed, load_json, save_json, worker_lock
from neurodev_galaxy2.provenance import file_sha256

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT.parents[1]
GALAXY = OLD.parent
ART = ROOT/'artifacts'
SCHEMA = 'galaxy4-r1-intermediate-v1'
LAYOUTS = ('SET', 'SEQUENCE', 'GRID')
STAGE_LIMITS = {'B':7200, 'C':7200, 'D':14400}
_last_storage_check = 0.


def settings():
    return {**legacy_settings(), 'schema':SCHEMA,
            'namespace':'GALAXY4_R1_20261023_V1',
            'inner_unary_ops':['IDENTITY','RELU','GELU','TANH','SIGMOID'],
            'max_inner_ops_per_linear':2,
            'B_horizons':[64,256,512,1024], 'search_horizons':[64,256,512],
            'grammar_options':['G0','G1'], 'mutation_options':['M0','M1'],
            'funnel_options':['F0','F1'], 'dna_authorized':False,
            'max_storage_gib':30, 'stage_seconds':STAGE_LIMITS,
            'bootstrap_replicates':20000, 'bootstrap_seed':44102023,
            'B_attempts_per_grammar':16, 'B_roots':2, 'C_roots':2, 'D_roots':4}


def seed(*parts):
    return derived_seed(settings()['namespace'],*parts)


def guard(device='cpu'):
    global _last_storage_check
    ART.mkdir(parents=True,exist_ok=True)
    resource_guard(ART,device=device)
    now=time.monotonic()
    if now-_last_storage_check>60:
        size=sum(p.stat().st_size for d in (ART,ROOT/'auditor_artifacts',ROOT/'technical_artifacts')
                 for p in d.rglob('*') if p.is_file())
        if size>settings()['max_storage_gib']*2**30:raise RuntimeError('R1 storage budget reached')
        _last_storage_check=now


def freeze():
    from galaxy4.common import verify as verify_old
    old=verify_old()
    paths=set(Path(p) for p in old['files'])
    paths.update((ROOT/'src').rglob('*.py'))
    paths.update((ROOT/'audit_only').rglob('*.py'))
    paths.update((ROOT/'tests').rglob('*.py'))
    paths.update(ROOT/p for p in ('PLAN.md','PROTOCOL.md','env.sh','run.sh'))
    paths.update(ART/p for p in ('stage_A.json','isolation.json','hardware_benchmark.json','certification_final.json','task_audit_final.json','tests_final.json'))
    return put(ART/'science_freeze.json',{'settings':settings(),
               'files':{str(p):file_sha256(p) for p in sorted(paths)}})


def verify():
    r=load_json(ART/'science_freeze.json')
    if r['settings']!=settings():raise ValueError('R1 configuration changed')
    for p,h in r['files'].items():
        if file_sha256(Path(p))!=h:raise ValueError(f'frozen file changed: {p}')
    return r


def require(stage):
    r=load_json(ART/f'stage_{stage}.json')
    if not r['gate']['passed']:raise RuntimeError(f'R1 stage {stage} gate failed')
    return r


@contextlib.contextmanager
def session(stage,seconds):
    if stage not in STAGE_LIMITS or not 0<seconds<=7200:raise ValueError('session bounds')
    guard()
    with worker_lock(ART/'.session.lock'):
        p=ART/'sessions.json'
        ledger=load_json(p) if p.exists() else {'sessions':[]}
        for r in ledger['sessions']:
            if r['status']=='RUNNING':
                r.update(status='INTERRUPTED_CONSERVATIVE_CHARGE',seconds=r['reserved'])
        used=sum(r.get('seconds',0) for r in ledger['sessions'] if r['stage']==stage)
        left=STAGE_LIMITS[stage]-used
        if left<=0:raise RuntimeError(f'stage {stage} time budget exhausted')
        budget=min(left,seconds)
        row={'stage':stage,'status':'RUNNING','reserved':budget}
        ledger['sessions'].append(row);save_json(p,ledger)
        start=time.perf_counter();stopped=[False]
        def stop_signal(*_):stopped[0]=True
        handlers={s:signal.signal(s,stop_signal) for s in (signal.SIGINT,signal.SIGTERM)}
        try:
            yield lambda: stopped[0] or time.perf_counter()-start>=budget
        finally:
            row.update(status='PAUSED' if stopped[0] else 'FINISHED',seconds=time.perf_counter()-start)
            save_json(p,ledger)
            for s,h in handlers.items():signal.signal(s,h)
