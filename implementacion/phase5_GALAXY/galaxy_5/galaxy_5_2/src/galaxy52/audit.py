"""External outcomes and conventional positive controls; not mounted in search."""
import concurrent.futures as cf
import multiprocessing as mp
from pathlib import Path
import torch
from torch import nn
from .runtime import restore
from neurodev_galaxy2.durability import load_json, load_checkpoint
from .common import ROOT, ART, OUT, TECH, POLICIES, design, seed, put, settings, verify, file_sha256, initialize_worker
from .data import _paired, _local, _original, panel
from .training import measure, fit
from .statistics import interval

def outer(q, task, delay=1):
    if task == 'B': return _paired(q, 'outer', settings()['outer_pairs'], delay)
    if task == 'O': return _original(q, 'outer')
    return _local(q, task, 'outer')

class PositiveGRU(nn.Module):
    """Human conventional control, never a generated candidate."""
    def __init__(self, q):
        super().__init__(); self.q = q; self.active_task = 'B'
        with torch.random.fork_rng():
            torch.manual_seed(seed(q['id'], 'positive_gru'))
            hidden, channels = (16, 48) if q['layout'] == 'SET' else (4, 384)
            self.cell = nn.GRUCell(channels, hidden)
            self.readout = nn.Linear(hidden, 2)
    def description(self): return dict(schema='G52_AUDIT_ONLY_GRU', query=self.q)
    def forward(self, tokens, state=None):
        x = tokens.mean(1) if self.q['layout'] == 'SET' else tokens.flatten(1)
        h = (state or {}).get('public', {}).get('h')
        h = self.cell(x, h)
        return self.readout(h), dict(public=dict(h=h), private={}), 1

def control(q):
    directory = OUT/'positive_controls'/q['id']
    path = directory/'result.json'
    if path.exists(): return load_json(path)
    m = PositiveGRU(q)
    r = fit(m, 'B', panel(q, 'B', 'train'), panel(q, 'B', 'inner'),
            updates=settings()['long_updates'], stream=seed(q['id'], 'B_stream'), directory=directory)
    return put(path, dict(fit=r, parameters=sum(p.numel() for p in m.parameters()),
                         metrics=measure(m, 'B', outer(q, 'B'), interventions=True)))

def evaluate_context(q):
    initialize_worker('cpu')
    path = OUT/'contexts'/f"{q['id']}.json"
    if path.exists(): return load_json(path)
    r = load_json(ART/'contexts'/f"{q['id']}.json")
    candidates = {}
    for a, cr in r['candidates'].items():
        if cr['status'] != 'COMPLETE':
            candidates[a] = dict(status=cr['status']); continue
        m, _ = restore(cr['fit']['checkpoint'])
        candidates[a] = measure(m, 'B', outer(q, 'B'), interventions=True)
    trajectories = {}
    for pol, tr in r['trajectories'].items():
        m, _ = restore(tr['final'])
        trajectories[pol] = {t: measure(m, t, outer(q, t), interventions=t == 'B') for t in ('A', 'B', 'C')}
    variants = {}
    for name, vr in r['variants'].items():
        m, _ = restore(vr['fit']['checkpoint'])
        t = 'O' if name.startswith('ORIGINAL') else 'B'
        variants[name] = measure(m, t, outer(q, t), interventions=True)
    delays = {}
    for name in ('LONG', 'CURRICULUM'):
        ck = r['candidates'][r['selected']['LONG']]['fit']['checkpoint'] if name == 'LONG' else r['variants'][name]['fit']['checkpoint']
        m, _ = restore(ck)
        delays[name] = {str(d): measure(m, 'B', outer(q, 'B', d), interventions=True) for d in (1, 2, 4)}
    recovery = dict(eligible=r['recovery']['eligible'])
    if 'fits' in r['recovery']:
        recovery['curves'] = {}
        for name, fr in r['recovery']['fits'].items():
            directory = Path(fr['checkpoint']).parent
            curve = []
            for step in (32, 64, 128, 256, 512):
                ck = directory/f'horizon_{step}.json' if step != 512 else directory/'checkpoint.json'
                m, _ = restore(ck)
                curve.append(dict(update=step, metrics=measure(m, 'B', outer(q, 'B'))))
            recovery['curves'][name] = curve
    positive = control(q)
    return put(path, dict(query=q, selected=r['selected'], candidates=candidates, trajectories=trajectories,
                         variants=variants, delays=delays, recovery=recovery, positive=positive))

def seal():
    verify(); assert load_json(ART/'complete.json')['complete']
    target = OUT/'decision_seal.json'
    if target.exists():
        result = load_json(target)
        for p, h in result['files'].items(): assert file_sha256(Path(p)) == h, p
        return result
    files = [p for p in sorted(ART.rglob('*')) if p.is_file() and not p.name.startswith('.')]
    return put(target, dict(files={str(p):file_sha256(p) for p in files}, count=len(files)))

def summarize():
    rows = [load_json(OUT/'contexts'/f"{q['id']}.json") for q in design()]
    internal = {q['id']: load_json(ART/'contexts'/f"{q['id']}.json") for q in design()}
    summary = dict(families={}, primary_pass=True, contexts=len(rows), bootstrap_replicates=10000,
                   interpretation='Causal episode memory on paired tasks, not general or structural memory')
    for layout in ('SET', 'GRID'):
        rs = [r for r in rows if r['query']['layout'] == layout]
        metrics = {}
        for pol in POLICIES:
            mm = [r['candidates'][r['selected'][pol]] for r in rs]
            stats = {mode: interval([m[mode]['final_correct'] for m in mm], 1024, tag=(layout, pol, mode))
                     for mode in ('intact', 'reset', 'permute', 'swap')}
            stats['reset_drop'] = interval([m['intact']['final_correct']-m['reset']['final_correct'] for m in mm], 1024,
                                            tag=(layout, pol, 'resetdrop'))
            stats['permutation_drop'] = interval([m['intact']['final_correct']-m['permute']['final_correct'] for m in mm], 1024,
                                                  tag=(layout, pol, 'permdrop'))
            stats['after_C'] = interval([r['trajectories'][pol]['B']['intact']['final_correct'] for r in rs], 1024,
                                        tag=(layout, pol, 'afterC'))
            stats['retention_delta'] = interval([r['trajectories'][pol]['B']['intact']['final_correct']-m['intact']['final_correct']
                                                 for r,m in zip(rs, mm)], 1024, tag=(layout, pol, 'retention'))
            metrics[pol] = stats
        long = metrics['LONG']
        capable = sum(max(m['intact']['final_accuracy'] for m in r['candidates'].values() if 'intact' in m) >= .8 for r in rs)
        selected_capable = sum(r['candidates'][r['selected']['LONG']]['intact']['final_accuracy'] >= .8 for r in rs)
        completed = sum(sum('intact' in c for c in r['candidates'].values()) for r in rs)
        gate = (long['intact']['mean'] >= .8 and long['reset_drop']['ci95'][0] > .10
                and long['permutation_drop']['ci95'][0] > .10 and long['retention_delta']['ci95'][0] >= -.02
                and selected_capable/len(rs) >= .75 and completed/(len(rs)*9) >= .9)
        comparisons = {pol: interval([r['candidates'][r['selected']['LONG']]['intact']['final_correct']-
                                      r['candidates'][r['selected'][pol]]['intact']['final_correct'] for r in rs], 1024,
                                     tag=(layout, 'LONGminus'+pol)) for pol in POLICIES if pol != 'LONG'}
        variants = {}
        for name in ('RESET_TRAIN','CURRICULUM','ORIGINAL','ORIGINAL_NOOP'):
            denominator = 512 if name.startswith('ORIGINAL') else 1024
            variants[name] = {mode: interval([r['variants'][name][mode]['final_correct'] for r in rs], denominator,
                                              tag=(layout,name,mode)) for mode in ('intact','reset')}
        delays = {name: {d: interval([r['delays'][name][d]['intact']['final_correct'] for r in rs], 1024,
                                     tag=(layout,name,d)) for d in ('1','2','4')} for name in ('LONG','CURRICULUM')}
        original_delta = interval([r['variants']['ORIGINAL']['intact']['final_correct']-
                                   r['variants']['ORIGINAL_NOOP']['intact']['final_correct'] for r in rs],512,
                                  tag=(layout,'original_delta'))
        pruning = {pol: dict(attempts=sum(internal[r['query']['id']]['trajectories'][pol]['pruning']['attempted'] for r in rs),
                            removed=sum(internal[r['query']['id']]['trajectories'][pol]['pruning']['removed'] for r in rs),
                            current_only_remove=sum(internal[r['query']['id']]['trajectories'][pol]['pruning']['current_only_would_remove'] for r in rs))
                   for pol in POLICIES}
        summary['families'][layout] = dict(policies=metrics, comparisons=comparisons, variants=variants,
                                          original_delta=original_delta, delays=delays, pruning=pruning,
                                          capable_menus=capable, selected_capable=selected_capable,
                                          completed_candidates=completed, primary_pass=gate,
                                          positive_gru=interval([r['positive']['metrics']['intact']['final_correct'] for r in rs],1024,tag=(layout,'gru')))
        summary['primary_pass'] &= gate
    summary['all_intervention_invariants'] = all(c['sham_exact'] and c['swap_exact'] and c['reset_exact_chance']
                                                for r in rows for c in r['candidates'].values() if 'intact' in c)
    summary['primary_pass'] &= summary['all_intervention_invariants']
    summary['repair_eligible'] = sum(r['recovery']['eligible'] for r in rows)
    return put(OUT/'summary.json', summary)

def main():
    seal()
    with cf.ProcessPoolExecutor(max_workers=12, mp_context=mp.get_context('spawn')) as ex:
        for r in ex.map(evaluate_context, design()):
            print(dict(audited=r['query']['id']), flush=True)
    summary = summarize()
    print(dict(primary_pass=summary['primary_pass'], contexts=summary['contexts']), flush=True)

if __name__ == '__main__': main()
