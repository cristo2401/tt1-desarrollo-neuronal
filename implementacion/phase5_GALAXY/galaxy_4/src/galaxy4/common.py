from __future__ import annotations

import contextlib
import os
import signal
import time
from pathlib import Path

from galaxy35.common import core_files, initialize, put, resource_guard
from galaxy35.common import settings as base_settings
from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_galaxy2.durability import derived_seed, load_json, save_json, worker_lock
from neurodev_galaxy2.provenance import file_sha256

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parent
ART = ROOT / 'artifacts'
SCHEMA = 'galaxy4-patch-v1'
LAYOUTS = ('SET', 'SEQUENCE', 'GRID')
METHODS = ('UNIFORM_RANDOM_P0', 'RANDOM_MUTATION_WALK', 'MAP_ELITES')
SITES = ('PRE_BODY', 'POST_BODY')


def settings():
    return {**base_settings(), 'schema': SCHEMA, 'namespace': 'GALAXY4_20261023_V1',
            'parent_updates': 256, 'short_updates': 64, 'long_updates': 256,
            'search_attempts': 32, 'long_top': 3, 'long_audit': 1,
            'max_genes': 16, 'max_q_parameters': 3072,
            'max_q_macs': 250000, 'max_q_state_bytes': 65536,
            'max_q_activation_bytes': 4194304, 'max_q_nodes': 128,
            'opportunity_pp': 0.5, 'pair_coverage': 0.8, 'qualified_fraction': 0.8,
            'max_active_seconds': 28800, 'session_seconds': 7200,
            'max_new_fits': 52, 'policy_seeds': [4401, 4402, 4403],
            'policy_epochs': 120, 'policy_lr': 0.001, 'prior_smoothing': 1.0,
            'policy_rl_episodes': 96, 'policy_reinforce_lr': 0.0001,
            'policy_kl_weight': 0.01, 'policy_entropy_weight': 0.001,
            'independent_exploration_fraction': 0.2,
            'max_online_search_proposals': 32, 'reserve_open': False,
            'galaxy45_open': False, 'galaxy5_authorized': False}


def seed(*parts):
    return derived_seed(settings()['namespace'], *parts)


def initialize_worker(device='cpu'):
    import torch
    if device == 'cpu':
        if torch.cuda.is_initialized():
            raise RuntimeError('CPU worker already initialized CUDA')
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    initialize()


def freeze(stage, names, extra=()):
    paths = core_files()
    paths += list((BASE / 'galaxy_3_5/revisions/r1/src/galaxy35r1').glob('*.py'))
    paths += list((BASE / 'galaxy_3_5/revisions/r2/src/galaxy35r2').glob('*.py'))
    paths += [ROOT/'src/galaxy4'/f'{n}.py' for n in names]
    paths += [ROOT/'PROTOCOL.md', ROOT/'PLAN.md', ROOT/'env.sh', *extra]
    value = {'stage': stage, 'settings': settings(),
             'files': {str(p): file_sha256(p) for p in sorted(set(paths))},
             'reserve_open': False, 'galaxy5_authorized': False}
    return put(ART / f'{stage}_freeze.json', value)


def verify(stage='bridge'):
    value = load_json(ART/f'{stage}_freeze.json')
    if value['settings'] != settings():
        raise ValueError('configuration changed after freeze')
    for p, digest in value['files'].items():
        if file_sha256(Path(p)) != digest:
            raise ValueError(f'frozen source changed: {p}')
    return value


@contextlib.contextmanager
def session(stage, seconds=7200):
    ART.mkdir(exist_ok=True)
    resource_guard(ART)
    with worker_lock(ART/'.session.lock'):
        path = ART/'sessions.json'
        ledger = load_json(path) if path.exists() else {'active_seconds': 0., 'sessions': []}
        for r in ledger['sessions']:
            if r['status'] == 'RUNNING':
                ledger['active_seconds'] += r['reserved_seconds']
                r['status'] = 'INTERRUPTED_CONSERVATIVE_CHARGE'
        left = settings()['max_active_seconds'] - ledger['active_seconds']
        if not 0 < seconds <= 7200 or left <= 0:
            raise RuntimeError('session/campaign budget exhausted')
        budget = min(left, seconds)
        started = time.perf_counter()
        record = {'stage': stage, 'status': 'RUNNING', 'reserved_seconds': budget}
        ledger['sessions'].append(record)
        save_json(path, ledger)
        stopped = [False]
        def request_stop(_sig, _frame):
            stopped[0] = True
        handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            yield lambda: stopped[0] or time.perf_counter() - started >= budget
        finally:
            elapsed = time.perf_counter()-started
            record.update(status='PAUSED' if stopped[0] else 'FINISHED', seconds=elapsed)
            ledger['active_seconds'] += elapsed
            save_json(path, ledger)
            for sig, old in handlers.items():
                signal.signal(sig, old)


def require_gate(name):
    path = ART/f'{name}_analysis.json'
    if not path.exists() or not load_json(path)['gate']['passed']:
        raise RuntimeError(f'{name} gate not passed; no automatic escalation')
