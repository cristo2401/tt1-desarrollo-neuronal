"""Scientific orchestration. Exterior outcomes are never imported here."""
import argparse
import concurrent.futures as cf
import multiprocessing as mp
import os
import signal
import time
from pathlib import Path
import torch
from galaxy35.common import initialize
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from neurodev_galaxy2.provenance import file_sha256
from .common import ART, TECH, PROFILES, POLICY_SEEDS, settings, seed, put, guard, utility
from .construction import design
from .experiment import parent_job, arm_job, path_for
from .learning import fit_initial, fit_reward, load_policy, tensors


def material(split, pool, check_stop):
    rows = list(pool.map(parent_job, design(split)))
    qualified = [r for r in rows if r['qualified']]
    gate = len(qualified) / len(rows) >= .8 and len({p['query']['mechanism'] for p in qualified}) == 6
    put(ART / f'parents_{split}.json', {'queries': [r['query'] for r in rows],
        'qualified_ids': [r['query']['id'] for r in qualified], 'fraction': len(qualified) / len(rows), 'passed': gate})
    if not gate:
        raise RuntimeError('parent qualification coverage failed; no replacement')
    check_stop()
    return qualified


def dispatch(pool, jobs, check_stop):
    unique = {str(path_for(*j)[0]): j for j in jobs}
    # Bound interruption loss to at most a worker batch, not the whole panel.
    values = list(unique.values())
    for offset in range(0, len(values), settings()['workers']):
        check_stop()
        list(pool.map(arm_job, values[offset:offset + settings()['workers']]))


def observations(parents, pool, check_stop):
    records, jobs = {}, []
    for p in parents:
        q, menu = p['query'], p['menu']['actions']
        rng = torch.Generator().manual_seed(seed('supervision', q['id']))
        indices = (torch.randperm(len(menu) - 1, generator=rng)[:settings()['initial_actions']] + 1).tolist()
        r = {'indices': indices, 'sampling': 'uniform_without_replacement_non_NOOP',
             'marginal_probability_per_draw': 1 / (len(menu) - 1),
             'conditional_probabilities': [1 / (len(menu) - 1 - i) for i in range(len(indices))]}
        records[q['id']] = put(ART / 'supervision' / (q['id'] + '.json'), r)
        jobs += [(q, menu[i], None) for i in [0] + indices]
    dispatch(pool, jobs, check_stop)
    return records


def policy_seal():
    paths = [p for p in (ART / 'policies').rglob('*') if p.is_file()]
    return put(ART / 'policy_seal.json', {'files': {str(p): file_sha256(p) for p in sorted(paths)},
        'profile_seeds': list(POLICY_SEEDS), 'fits': 24, 'evaluation_seen': False,
        'selection': 'all three seeds, no hyperparameter or seed selection'})


def verify_policies():
    s = load_json(ART / 'policy_seal.json')
    for p, h in s['files'].items():
        if file_sha256(Path(p)) != h:
            raise ValueError('frozen policy changed')


def train(pool, check_stop):
    if (ART / 'policy_seal.json').exists():
        verify_policies(); return
    parents = material('train', pool, check_stop)
    obs = observations(parents, pool, check_stop)
    device = load_json(TECH / 'benchmark.json')['selected']
    for profile in PROFILES:
        for policy_seed in POLICY_SEEDS:
            print(f'Fit {profile} seed={policy_seed} on {device}', flush=True)
            rows = fit_initial(parents, obs, profile, policy_seed, device, check_stop)
            fit_reward(parents, rows, profile, policy_seed, device, pool, check_stop)
            check_stop()
    policy_seal()


def evaluate(split, pool, check_stop):
    verify_policies()
    if (ART / f'complete_{split}.json').exists():
        return
    parents = material(split, pool, check_stop)
    policies = {(profile, s, kind): load_policy(profile, s, kind)
                for profile in PROFILES for s in POLICY_SEEDS for kind in ('GLOBAL', 'SUP', 'RL', 'SUP_EQUAL')}
    selected, jobs, timings = [], [], []
    for p in parents:
        q, menu = p['query'], p['menu']['actions']
        a, c = tensors(p)
        for profile in PROFILES:
            for s in POLICY_SEEDS:
                for kind in ('GLOBAL', 'SUP', 'RL', 'SUP_EQUAL'):
                    start = time.perf_counter()
                    with torch.no_grad():
                        scores = policies[profile, s, kind](a, c)
                    index = int(scores.argmax())
                    timings.append({'context': q['id'], 'profile': profile, 'policy_seed': s,
                                    'method': kind, 'seconds': time.perf_counter() - start,
                                    'actions_scored': len(a)})
                    # Timing lives in a separate mutable operational ledger, not deterministic decisions.
                    selected.append({'context': q['id'], 'profile': profile, 'policy_seed': s,
                        'method': kind, 'index': index, 'action_id': menu[index]['id'], 'static_count': None})
                    jobs.append((q, menu[index], None))
                    if kind == 'RL' and menu[index]['program'] is not None:
                        cost = menu[index]['program']['cost']
                        for control, count in [('PARAM', cost['resident_parameters']),
                            ('MAC', cost['forward_macs_per_example'] // 8 if cost['forward_macs_per_example'] % 8 == 0 else None)]:
                            if count is not None:
                                selected.append({'context': q['id'], 'profile': profile, 'policy_seed': s,
                                    'method': 'RL_' + control, 'index': index, 'action_id': menu[index]['id'], 'static_count': count})
                                jobs.append((q, menu[index], count))
                    elif kind == 'RL':
                        for control in ('PARAM', 'MAC'):
                            selected.append({'context': q['id'], 'profile': profile, 'policy_seed': s,
                                'method': 'RL_' + control, 'index': 0, 'action_id': menu[0]['id'], 'static_count': None})
                rng = torch.Generator().manual_seed(seed('random_control', q['id'], s))
                index = int(torch.randint(len(menu), (), generator=rng))
                selected.append({'context': q['id'], 'profile': profile, 'policy_seed': s,
                                 'method': 'RANDOM', 'index': index, 'action_id': menu[index]['id'], 'static_count': None})
                jobs.append((q, menu[index], None))
            selected.append({'context': q['id'], 'profile': profile, 'policy_seed': 0,
                             'method': 'NOOP', 'index': 0, 'action_id': menu[0]['id'], 'static_count': None})
        jobs.append((q, menu[0], None))
    put(ART / f'direct_decisions_{split}.json', {'rows': selected, 'exterior_outcomes_seen': False})
    timing_path = ART / f'inference_timing_{split}.json'
    if not timing_path.exists():
        put(timing_path, {'rows': timings, 'device': 'cpu', 'includes_feature_encoding': False,
                          'context_and_enumeration_timed_in_parent_records': True})
    dispatch(pool, jobs, check_stop)
    for p in parents:
        q, menu = p['query'], p['menu']['actions']
        rng = torch.Generator().manual_seed(seed('search16', q['id']))
        indices = (torch.randperm(len(menu) - 1, generator=rng)[:16] + 1).tolist()
        put(ART / 'search' / (q['id'] + '.json'), {'indices': indices, 'drawn_without_outcomes': True})
        dispatch(pool, [(q, menu[i], None) for i in indices], check_stop)
        noop = load_json(path_for(q, menu[0])[0] / 'result.json')
        for profile in PROFILES:
            best = max([0] + indices, key=lambda i: utility(load_json(path_for(q, menu[i])[0] / 'result.json'), noop, profile))
            selected.append({'context': q['id'], 'profile': profile, 'policy_seed': 0,
                             'method': 'SEARCH16', 'index': best, 'action_id': menu[best]['id'], 'static_count': None})
    put(ART / f'decisions_{split}.json', {'rows': selected, 'exterior_outcomes_seen': False})
    verify_policies()
    put(ART / f'complete_{split}.json', {'parents': len(parents), 'decisions': len(selected), 'complete': True})


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['train', 'diagnostic', 'evaluation'])
    args = parser.parse_args()
    if os.environ.get('GALAXY_DNA_ISOLATED') != '1':
        raise RuntimeError('use isolated launcher')
    initialize(); guard()
    stopped = [False]
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stopped.__setitem__(0, True))
    with worker_lock(ART / '.campaign.lock'):
        ledgerpath = ART / 'sessions.json'
        ledger = load_json(ledgerpath) if ledgerpath.exists() else {'sessions': []}
        for r in ledger['sessions']:
            if r['status'] == 'RUNNING':
                r.update(status='INTERRUPTED_CONSERVATIVE_CHARGE', seconds=r['reserved'])
        used = sum(r.get('seconds', 0) for r in ledger['sessions'])
        remaining = settings()['max_seconds'] - used
        if remaining <= 0:
            raise RuntimeError('campaign time budget exhausted')
        row = {'stage': args.stage, 'status': 'RUNNING', 'reserved': remaining}
        ledger['sessions'].append(row); save_json(ledgerpath, ledger)
        start = time.perf_counter()
        def check_stop():
            if stopped[0] or time.perf_counter() - start > remaining:
                raise TimeoutError('paused at durable boundary')
            guard()
        try:
            with cf.ProcessPoolExecutor(max_workers=settings()['workers'], mp_context=mp.get_context('spawn')) as pool:
                if args.stage == 'train':
                    train(pool, check_stop)
                else:
                    evaluate(args.stage, pool, check_stop)
            row['status'] = 'FINISHED'
        except TimeoutError:
            row['status'] = 'PAUSED'
        except BaseException:
            row['status'] = 'FAILED'; raise
        finally:
            row['seconds'] = time.perf_counter() - start
            save_json(ledgerpath, ledger)


if __name__ == '__main__':
    main()
