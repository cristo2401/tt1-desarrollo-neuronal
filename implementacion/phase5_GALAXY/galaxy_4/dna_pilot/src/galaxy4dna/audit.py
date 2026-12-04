"""Read-only exterior measurements after decisions and policies are committed."""
from collections import defaultdict, Counter
from pathlib import Path
import concurrent.futures as cf
import multiprocessing as mp
import numpy as np
import torch
from galaxy35.training import measure
from galaxy4r1.runtime import restore
from galaxy4r1.probes import memory_probe
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256
from neurodev_galaxy2.twins import module_sha256
from .common import ROOT, ART, OUT, PROFILES, seed, put, initialize_worker, verify
from .experiment import panels, path_for
from .worker import verify_policies


def exterior_job(payload):
    q, action, count, need_memory = payload
    initialize_worker('cpu')
    path, _ = path_for(q, action, count)
    out = OUT/'measurements'/q['id']/(path.name+'.json')
    if out.exists():
        return load_json(out)
    r = load_json(path/'result.json')
    if r['failure']:
        return put(out, {'A': 0., 'B': 0., 'failure': r['failure'], 'source': str(path)})
    model, _ = restore(path/'checkpoint.json')
    if module_sha256(model) != r['model_hash']:
        raise ValueError('adapted model hash mismatch')
    data = panels(q, outer=True)
    d = {'A': measure(model, data['a_eval'], torch.device('cpu'))['accuracy'],
         'B': measure(model, data['b_eval'], torch.device('cpu'))['accuracy'],
         'failure': None, 'source': str(path), 'action': action, 'static_count': count,
         'resident_parameters': r['resident_parameters'], 'trainable_parameters': r['trainable_parameters'],
         'A_panel': data['a_eval'].manifest(), 'B_panel': data['b_eval'].manifest()}
    if need_memory:
        d['memory'] = memory_probe(model, data['b_eval'])
    return put(out, d)


def bootstrap(values, tasks):
    x = np.array(values, dtype=float)
    rng = np.random.default_rng(seed('bootstrap', len(values)))
    draws = []
    for task in sorted(set(tasks)):
        group = x[np.array(tasks) == task]
        draws.append(group[rng.integers(len(group), size=(20000, len(group)))].mean(1))
    samples = np.stack(draws).mean(0)
    return {'mean_pp': float(100*x.mean()), 'ci95_pp': [float(v) for v in 100*np.quantile(samples, [.025,.975])],
            'blocks': len(x), 'replicates': 20000, 'stratified_by': 'six mechanisms'}


def analyze(split):
    verify(); verify_policies()
    complete = load_json(ART/f'complete_{split}.json')
    if not complete['complete']:
        raise RuntimeError('incomplete matrix')
    decisions = load_json(ART/f'decisions_{split}.json')['rows']
    ids = load_json(ART/f'parents_{split}.json')['qualified_ids']
    parents = {i: load_json(ART/'parents'/i/'result.json') for i in ids}
    jobs = {}
    for row in decisions:
        p = parents[row['context']]; q = p['query']; action = p['menu']['actions'][row['index']]
        key = str(path_for(q, action, row['static_count'])[0])
        old = jobs.get(key)
        need_memory = row['method'] == 'RL' or (old is not None and old[3])
        jobs[key] = (q, action, row['static_count'], need_memory)
    with cf.ProcessPoolExecutor(max_workers=12, mp_context=mp.get_context('spawn')) as pool:
        measured = list(pool.map(exterior_job, jobs.values()))
    bypath = dict(zip(jobs, measured))
    grouped = defaultdict(list); actions = defaultdict(Counter)
    for row in decisions:
        p = parents[row['context']]; action = p['menu']['actions'][row['index']]
        result = bypath[str(path_for(p['query'], action, row['static_count'])[0])]
        grouped[row['profile'], row['method'], row['context']].append(result)
        actions[row['profile'], row['method']][action['plasticity']] += 1
        actions[row['profile'], row['method']][action['action']] += 1
        actions[row['profile'], row['method']][action['site']] += 1
    means = {k: {m: float(np.mean([r[m] for r in v])) for m in ('A','B')} for k,v in grouped.items()}
    summaries = {}
    for profile in PROFILES:
        summaries[profile] = {}
        for method in sorted({k[1] for k in means if k[0] == profile}):
            keys = [i for i in ids if (profile,method,i) in means]
            summaries[profile][method] = {m: float(100*np.mean([means[profile,method,i][m] for i in keys])) for m in ('A','B')}
            summaries[profile][method].update(blocks=len(keys), actions=dict(actions[profile,method]))
    comparisons = {}
    for profile in PROFILES:
        comparisons[profile] = {}
        for other in ('SUP_EQUAL','GLOBAL','SUP','RANDOM','SEARCH16','NOOP','RL_PARAM','RL_MAC'):
            keys = [i for i in ids if (profile,'RL',i) in means and (profile,other,i) in means]
            if not keys:
                continue
            comparisons[profile][other] = {}
            for metric in ('A','B'):
                diff = [means[profile,'RL',i][metric]-means[profile,other,i][metric] for i in keys]
                comp = bootstrap(diff, [parents[i]['query']['mechanism'] for i in keys])
                comp['layouts_pp'] = {layout: float(100*np.mean([d for d,i in zip(diff,keys) if parents[i]['query']['layout']==layout])) for layout in ('SET','SEQUENCE','GRID')}
                comparisons[profile][other][metric] = comp
    main = comparisons['B']['SUP_EQUAL']['B']
    coverage = len(ids) / (24 if split == 'evaluation' else 12)
    mainpass = main['mean_pp'] >= .5 and main['ci95_pp'][0] > 0 and sum(v>0 for v in main['layouts_pp'].values()) >= 2 and coverage >= .9
    # Same held-out A panel before and after B, not the qualification panel.
    anchor = {}
    for i,p in parents.items():
        m,_ = restore(ART/'parents'/i/'checkpoint.json')
        anchor[i] = measure(m,panels(p['query'],outer=True)['a_eval'],torch.device('cpu'))['accuracy']
    raw = [{'profile': p,'method':m,'context':i,'task':parents[i]['query']['mechanism'],
            'layout':parents[i]['query']['layout'],**v,'A_before':anchor[i]} for (p,m,i),v in means.items()]
    memory = [v['memory'] for v in measured if v.get('memory',{}).get('applicable')]
    result = {'split':split,'primary':main,'primary_favorable':bool(mainpass),'coverage':coverage,
        'summaries_percent':summaries,'comparisons':comparisons,'per_block':raw,
        'parent_A_percent':float(100*np.mean(list(anchor.values()))),
        'unique_exterior_arms':len(measured),'numerical_failures':sum(r['failure'] is not None for r in measured),
        'memory':{'measured_episodic_arms':len(memory),
            'natural_minus_Q_reset_pp':None if not memory else float(100*np.mean([r['second_natural']['accuracy']-r['second_reset']['accuracy'] for r in memory])),
            'scope':'descriptive selected RL patches; shared rows deduplicated; not independent replicas'},
        'interpretation':'bounded prospective pilot, no old gate rewritten',
        'galaxy45_executed':False,'galaxy5_executed':False}
    return put(OUT/f'analysis_{split}.json',result)


def history_integrity():
    from galaxy4r1.common import ROOT as R1
    record = load_json(R1/'artifacts/delivery_manifest.json')
    changed = [name for name,h in record['files'].items() if file_sha256(R1/name)!=h]
    if changed:
        raise ValueError(f'R1 delivery changed: {changed}')
    return {'R1_files_verified':len(record['files']), 'changed':[],
            'R1_D_opened':(R1/'artifacts/catalog_D.json').exists()}


def final_audit():
    verify(); verify_policies()
    history = history_integrity()
    arms = [load_json(p) for p in (ART/'arms').glob('*/*/result.json')]
    parents = [load_json(p) for p in (ART/'parents').glob('*/result.json')]
    return put(OUT/'delivery_audit.json', {**history,'unique_adaptations':len(arms),
        'parents':len(parents),'completed_updates':sum(r.get('updates',0) for r in arms)+256*len(parents),
        'organism_fit_seconds_sum':sum(r.get('seconds',0) for r in arms)+sum(r['training_seconds'] for r in parents),
        'numerical_failures':sum(r['failure'] is not None for r in arms),
        'sessions':load_json(ART/'sessions.json'), 'fits':24,
        'rl_logical_episodes':576, 'galaxy45_executed':False,
        'bytes':sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())})
