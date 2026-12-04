import copy
from pathlib import Path
import torch
from galaxy50.runtime import Organism, snapshot, fingerprint
from .runtime import restore
from neurodev_galaxy2.durability import load_json
from .common import ART, POLICIES, put, seed, settings
from .data import panel
from .factory import pool
from .training import fit, measure

def initial(q, parent, action, *, init_role='candidate', task='B'):
    m, _ = restore(parent)
    m.add_task(task, 'A')
    if action['program'] is not None:
        m.install('Q1', action['program'], seed=seed(q['id'], init_role, action['id']))
    m.configure('isolate', task, 'Q1')
    return m

def parent_job(q):
    directory = ART/'parents'/q['id']
    path = directory/'result.json'
    if path.exists():
        return load_json(path)
    m = Organism(seed(q['id'], 'parent'), q['layout'])
    r = fit(m, 'A', panel(q, 'A', 'train'), panel(q, 'A', 'inner'),
            updates=settings()['parent_updates'], stream=seed(q['id'], 'A_stream'), directory=directory)
    return put(path, dict(query=q, fit=r, qualified=r['curves'][-1]['metrics']['intact']['accuracy'] >= .85))

def candidate_job(q, parent, action):
    directory = ART/'candidates'/q['id']/action['id']
    path = directory/'result.json'
    if path.exists():
        return load_json(path)
    m = initial(q, parent, action)
    try:
        r = fit(m, 'B', panel(q, 'B', 'train'), panel(q, 'B', 'inner'),
                updates=settings()['long_updates'], stream=seed(q['id'], 'B_stream'),
                directory=directory, horizons=(128, 512, 1024))
        result = dict(status='COMPLETE', action=action['id'], fit=r,
                      short=r['curves'][1]['metrics']['intact']['final_accuracy'],
                      long=r['curves'][-1]['metrics']['intact']['final_accuracy'],
                      parameters=m.parameters_count(), diagnostics=measure(m, 'B', panel(q, 'B', 'inner'), interventions=True))
    except FloatingPointError as e:
        result = dict(status='NONFINITE', action=action['id'], reason=str(e))
    return put(path, result)

def choose(q, menu, results):
    valid = [a for a in menu if results[a['id']]['status'] == 'COMPLETE']
    assert any(a['id'] == 'NOOP' for a in valid)
    cost = lambda a: 0 if a['program'] is None else a['program']['cost']['resident_parameters']
    key = lambda a, horizon: (-results[a['id']][horizon], cost(a), a['id'])
    nonnoop = [a for a in valid if a['program'] is not None]
    rng = torch.Generator().manual_seed(seed(q['id'], 'uniform_selection'))
    uniform = nonnoop[int(torch.randint(len(nonnoop), (), generator=rng))] if nonnoop else valid[0]
    size = min(nonnoop, key=lambda a: (cost(a), a['id'])) if nonnoop else valid[0]
    return dict(LONG=min(valid, key=lambda a: key(a, 'long'))['id'],
                SHORT=min(valid, key=lambda a: key(a, 'short'))['id'],
                SIZE=size['id'], UNIFORM=uniform['id'], NOOP='NOOP')

def trajectory(q, action, result, policy):
    directory = ART/'trajectories'/q['id']/policy
    path = directory/'result.json'
    if path.exists():
        return load_json(path)
    m, _ = restore(result['fit']['checkpoint'])
    inners = {t: panel(q, t, 'inner') for t in ('A', 'B', 'C')}
    acquired = {t: measure(m, t, inners[t], interventions=t == 'B') for t in ('A', 'B')}
    m.add_task('C', 'A'); m.configure('isolate', 'C')
    r = fit(m, 'C', panel(q, 'C', 'train'), inners['C'], updates=settings()['subsequent_updates'],
            stream=seed(q['id'], 'C_stream'), directory=directory/'C')
    before = {t: measure(m, t, inners[t]) for t in ('A', 'B', 'C')}
    pruning = dict(attempted=False, removed=False, current_only_would_remove=False)
    if 'Q1' in m.slots:
        original = fingerprint(m)
        archive = m.remove('Q1')
        damaged = {t: measure(m, t, inners[t]) for t in ('A', 'B', 'C')}
        ok = lambda t: (damaged[t]['intact']['accuracy'] >= before[t]['intact']['accuracy']-.005
                         and damaged[t]['intact']['loss'] <= before[t]['intact']['loss']+.02)
        remove = all(ok(t) for t in ('A', 'B', 'C'))
        pruning = dict(attempted=True, removed=remove, current_only_would_remove=ok('C'), before=before, damaged=damaged)
        if not remove:
            m.reactivate('Q1', archive)
            assert fingerprint(m) == original, 'rollback not exact'
    snapshot(directory/'final.json', m)
    after = {t: measure(m, t, inners[t], interventions=t == 'B') for t in ('A', 'B', 'C')}
    return put(path, dict(query=q, policy=policy, action=action['id'], acquired=acquired,
                         C_fit=r, pruning=pruning, after=after, final=str(directory/'final.json'),
                         final_parameters=m.parameters_count()))

def variants(q, parent, chosen):
    result = {}
    for name in ('RESET_TRAIN', 'CURRICULUM', 'ORIGINAL', 'ORIGINAL_NOOP'):
        directory = ART/'variants'/q['id']/name
        path = directory/'result.json'
        if path.exists():
            result[name] = load_json(path); continue
        action = dict(id='NOOP', program=None) if name == 'ORIGINAL_NOOP' else chosen
        task = 'O' if name.startswith('ORIGINAL') else 'B'
        m = initial(q, parent, action, task=task)
        r = fit(m, task, panel(q, task, 'train'), panel(q, task, 'inner'),
                updates=settings()['bridge_updates' if task == 'O' else 'long_updates'],
                stream=seed(q['id'], 'O_stream' if task == 'O' else 'B_stream'), directory=directory,
                reset=name == 'RESET_TRAIN', curriculum=panel(q, 'B', 'train', delay=2) if name == 'CURRICULUM' else None,
                horizons=(128, 512))
        result[name] = put(path, dict(name=name, action=action['id'], fit=r))
    return result

def recovery(q, parent, chosen, trajectory_result):
    directory = ART/'recoveries'/q['id']
    path = directory/'result.json'
    if path.exists():
        return load_json(path)
    m, _ = restore(trajectory_result['final'])
    inner = panel(q, 'B', 'inner')
    before = measure(m, 'B', inner, interventions=True)
    if 'Q1' not in m.slots:
        return put(path, dict(eligible=False, reason='no surviving memory branch', before=before))
    original = fingerprint(m)
    archive = m.remove('Q1')
    damaged = measure(m, 'B', inner, interventions=True)
    snapshot(directory/'lesioned.json', m)
    m.reactivate('Q1', archive)
    assert fingerprint(m) == original
    reactivated = measure(m, 'B', inner, interventions=True)
    assert reactivated == before
    # Exact reactivation is a transactional control, not learned regeneration.
    m.remove('Q1')
    m.install('Q1', chosen['program'], seed=seed(q['id'], 'repair', chosen['id']))
    m.configure('isolate', 'B', 'Q1')
    fresh = initial(q, parent, chosen, init_role='repair')
    records = {}
    for name, model in (('REPAIR', m), ('FRESH_FROM_A', fresh)):
        records[name] = fit(model, 'B', panel(q, 'B', 'recovery'), inner,
                            updates=settings()['recovery_updates'], stream=seed(q['id'], 'recovery_stream'),
                            directory=directory/name, horizons=(32, 64, 128, 256))
    drop = before['intact']['final_accuracy']-damaged['intact']['final_accuracy']
    return put(path, dict(eligible=drop >= .10, damage_drop=drop, before=before, damaged=damaged,
                         reactivation_exact=True, reactivated=reactivated, target=before['intact']['final_accuracy']-.01,
                         fits=records))

def context_job(q):
    from .common import initialize_worker
    initialize_worker('cpu')
    path = ART/'contexts'/f"{q['id']}.json"
    if path.exists():
        return load_json(path)
    p = parent_job(q); bank = pool(q)
    results = {a['id']: candidate_job(q, p['fit']['checkpoint'], a) for a in bank['menu']}
    selected = choose(q, bank['menu'], results)
    by_id = {a['id']: a for a in bank['menu']}
    # Seal selection before trajectory training and before any external evaluation.
    put(ART/'selections'/f"{q['id']}.json", dict(query=q, selected=selected))
    trajectories = {pol: trajectory(q, by_id[selected[pol]], results[selected[pol]], pol) for pol in POLICIES}
    vv = variants(q, p['fit']['checkpoint'], by_id[selected['LONG']])
    rr = recovery(q, p['fit']['checkpoint'], by_id[selected['LONG']], trajectories['LONG'])
    return put(path, dict(query=q, parent=p, selected=selected, candidates=results, trajectories=trajectories,
                         variants=vv, recovery=rr))
