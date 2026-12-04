"""Stage A: sealed human fixtures. NEVER imported/mounted by the search worker."""
import copy
import time
import concurrent.futures as cf
import multiprocessing as mp
import torch
from galaxy35.training import fit, measure
from galaxy4r1.runtime import restore, assert_neutral_episode
from galaxy4r1.probes import memory_probe, learning_probe
from galaxy46.diagnostics import human_witness
from neurodev_galaxy2.twins import module_sha256
from neurodev_galaxy2.durability import load_json, worker_lock
from .common import ART, OUT, put, seed, design, initialize_worker, settings, verify, guard, paired
from .data import panels, fresh_root, initial

ARMS = ('NOOP', 'HUMAN_PRE', 'HUMAN_POST', 'STATIC_PRE', 'STATIC_POST')


def parent_job(q):
    initialize_worker('cpu')
    folder = OUT / 'implant_parents' / q['id']
    result = folder / 'result.json'
    if result.exists():
        return load_json(result)
    with worker_lock(folder / '.lock'):
        p = fresh_root(q, 'P')
        model = initial(q, p)
        d = panels(q)
        tr = fit(model, d['a_train'], d['a_qual'], updates=256,
                 seed=seed(q['id'], 'A_schedule'), directory=folder, cfg=settings())
        qual = measure(model, d['a_qual'], torch.device('cpu'))
        return put(result, {'query': q, 'P': p, 'qualification': qual,
                    'qualified': qual['accuracy'] >= .85, 'seconds': tr['seconds'],
                    'parent_hash': module_sha256(model)})


def implant(parent, q, arm):
    m = copy.deepcopy(parent)
    if arm != 'NOOP':
        m.q_site = 'PRE_BODY' if arm.endswith('PRE') else 'POST_BODY'
        row = human_witness(q)
        static = arm.startswith('STATIC')
        m.install('Q', None if static else row,
                  seed=seed(q['id'], 'Q_control', 'static' if static else 'human'),
                  static_count=768 if static else None)
    return m


def job(payload):
    q, start, n, arm = payload
    initialize_worker('cpu')
    folder = OUT / 'implant' / q['id'] / start / str(n) / arm
    out = folder / 'result.json'
    if out.exists():
        return load_json(out)
    with worker_lock(folder / '.lock'):
        p = load_json(OUT / 'implant_parents' / q['id'] / 'result.json')
        parent = initial(q, p['P']) if start == 'INITIAL' else restore(
            OUT / 'implant_parents' / q['id'] / 'checkpoint.json')[0]
        before = module_sha256(parent)
        model = implant(parent, q, arm)
        d = panels(q, n, outer=False)
        x = d['b_train'].device_tensors(torch.device('cpu'))[0][:32]
        calls = (x.reshape(-1, 2, 8, 48)[:, 0], x.reshape(-1, 2, 8, 48)[:, 1]) if d['b_train'].mechanism.episodic else (x[:16], x[16:])
        neutral = assert_neutral_episode(parent, model, calls)
        tr = fit(model, d['b_train'], d['b_qual'], updates=1024,
                 seed=seed(q['id'], 'B_schedule'), directory=folder,
                 cfg=settings(), horizons=[256, 1024], outer_panels={'A_inner': d['a_qual']})
        # Outer is audit-only and cannot affect fitted weights or the eligibility gate.
        d = panels(q, n, outer=True)
        metrics = {}
        for h in (256, 1024):
            m, _ = restore(folder / f'horizon_{h}.json')
            metrics[str(h)] = {
                role: measure(m, d[role], torch.device('cpu'))
                for role in ('b_train', 'b_qual', 'b_eval', 'a_qual', 'a_eval')}
            metrics[str(h)]['memory_inner_Q'] = memory_probe(m, d['b_qual'], slot='Q')
            metrics[str(h)]['memory_outer_Q'] = memory_probe(m, d['b_eval'], slot='Q')
            metrics[str(h)]['memory_outer_all'] = memory_probe(m, d['b_eval'], slot=None)
            metrics[str(h)]['learning'] = learning_probe(m, d['b_train'])
        if module_sha256(parent) != before:
            raise AssertionError('parent mutated')
        return put(out, {'query': q, 'start': start, 'train_n': n, 'arm': arm,
            'qualified': p['qualified'], 'parent_hash': before, 'neutrality': neutral,
            'parameters': sum(v.numel() for v in model.parameters()),
            'q_cost': None if arm == 'NOOP' else human_witness(q)['cost'] if arm.startswith('HUMAN') else {'resident_parameters': 768},
            'seconds': tr['seconds'], 'updates': 1024, 'measurements': metrics,
            'panels': {k: v.manifest() for k, v in d.items()}, 'search_access': False})


def eligibility(rows, parents):
    flags, detail = {}, {}
    for layout in ('SET', 'GRID'):
        ps = [p for p in parents if p['query']['layout'] == layout]
        coverage = sum(p['qualified'] for p in ps)
        sites = {}
        for site in ('PRE', 'POST'):
            subset = [r for r in rows if r['query']['layout'] == layout and
                      r['start'] == 'PRETRAINED_A' and r['train_n'] == 4096]
            by = {(r['query']['id'], r['arm']): r for r in subset}
            gains, resets, accuracy = [], [], []
            for p in ps:
                qid = p['query']['id']
                h = by[qid, f'HUMAN_{site}']['measurements']['1024']
                n = by[qid, 'NOOP']['measurements']['1024']
                gains.append(h['b_qual']['accuracy'] - n['b_qual']['accuracy'])
                accuracy.append(h['b_qual']['accuracy'])
                if layout == 'SET':
                    m = h['memory_inner_Q']
                    resets.append(m['second_natural']['accuracy'] - m['second_reset']['accuracy'])
            c = paired(gains, [layout, site, 'gain'])
            good = coverage >= 7 and c['mean_pp'] >= (2 if layout == 'SET' else 3) and c['positive_blocks'] >= 6
            if layout == 'SET':
                r = paired(resets, [layout, site, 'reset'])
                good = good and r['mean_pp'] >= 2 and r['positive_blocks'] >= 6
            else:
                r = None
                good = good and sum(accuracy)/len(accuracy) >= .55
            sites[site] = {'eligible': bool(good), 'gain': c, 'reset_Q': r,
                          'mean_accuracy': sum(accuracy)/len(accuracy), 'qualified_parents': coverage}
        chosen = next((s for s in ('PRE', 'POST') if sites[s]['eligible']), None)
        flags[layout] = {'family': ps[0]['query']['mechanism'], 'eligible': chosen is not None,
                         'site': None if chosen is None else chosen + '_BODY'}
        detail[layout] = sites
    return flags, detail


def run():
    verify('A'); guard()
    if (OUT / 'implant_summary.json').exists():
        return load_json(OUT / 'implant_summary.json')
    start = time.perf_counter()
    with cf.ProcessPoolExecutor(max_workers=12, mp_context=mp.get_context('spawn')) as ex:
        parents = list(ex.map(parent_job, design()))
        jobs = [(q, s, n, a) for q in design() for s in ('INITIAL', 'PRETRAINED_A')
                for n in (512, 4096) for a in ARMS]
        rows = []
        for i, r in enumerate(ex.map(job, jobs), 1):
            rows.append(r)
            if i % 20 == 0:
                print(f'implantation {i}/{len(jobs)}', flush=True); guard()
                if time.perf_counter()-start > settings()['max_seconds']:
                    raise RuntimeError('campaign time budget; explicit resume required')
    flags, detail = eligibility(rows, parents)
    seconds = time.perf_counter()-start
    result = put(OUT / 'implant_summary.json', {'parents': parents, 'rows': rows,
                 'gates': detail, 'session_seconds': seconds, 'updates': 331776})
    put(ART / 'implant_eligibility.json', {'families': flags, 'session_seconds': seconds,
        'outcomes_exported': False, 'human_programs_exported': False})
    return result
