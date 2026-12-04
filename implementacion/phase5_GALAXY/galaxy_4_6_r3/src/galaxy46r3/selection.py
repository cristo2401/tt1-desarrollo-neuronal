import time
import numpy as np
from neurodev_galaxy2.durability import load_json
from .common import ART, seed, put
from .experiment import value
from .factory import pool, actions
from .features import legacy_scores
from .learning import predictions, KINDS, verify_models

OPTIONS = ('SHORT', 'MSE', 'RANK', 'RESIDUAL', 'RIDGE', 'SAFE_RESIDUAL', 'SAFE_RIDGE',
           'BLEND_RESIDUAL', 'BLEND_RIDGE')

def choose_safe(ensemble, short, threshold=.01):
    mean = ensemble.mean(0); best = int(mean.argmax())
    delta = ensemble[:, best]-ensemble[:, short]
    lower = float(delta.mean()-delta.std(ddof=1))
    return (best if lower > threshold else short), lower

def choices(parent, aa):
    q = parent['query']; short_scores = np.asarray([value(q, a, 'probe') for a in aa]); short = int(short_scores.argmax())
    out = {'SHORT': {'index': short, 'scores': short_scores.tolist()}}
    for kind in ('MSE', 'RANK'):
        v = legacy_scores(parent, aa, kind)
        out['OLD_'+kind] = {'index': int(np.argmax(v)), 'scores': v}
    for kind in KINDS:
        ensemble = predictions(parent, aa, kind); v = ensemble.mean(0)
        out[kind] = {'index': int(v.argmax()), 'scores': v.tolist(), 'ensemble': ensemble.tolist()}
        if kind in ('RESIDUAL', 'RIDGE'):
            index, lower = choose_safe(ensemble, short)
            out['SAFE_'+kind] = {'index': index, 'scores': v.tolist(), 'gap_minus_sd': lower,
                                'fell_back': index == short}
            blended = .5*(short_scores+v)
            out['BLEND_'+kind] = {'index': int(blended.argmax()), 'scores': blended.tolist()}
    return out

def decisions(parents, split):
    path = ART/f'decisions_{split}.json'
    if path.exists(): return load_json(path)
    verify_models(); rows = []
    rule = load_json(ART/'calibration_rule.json') if split == 'evaluation' else None
    for p in parents:
        q = p['query']
        if q['split'] != split: raise ValueError('decision split')
        aa = actions(pool(p)); cc = choices(p, aa)
        if rule is not None:
            method = rule['chosen'][q['layout']]
            cc['ADAPTIVE'] = {**cc[method], 'component': method}
        for name, info in cc.items():
            rows.append({'context': q['id'], 'method': name, 'action': aa[info['index']],
                'logical_adaptation_updates': 3328, **info})
    return put(path, {'rows': rows, 'created_unix': time.time(), 'finals_used': False, 'outer_used': False})

def calibrate(parents):
    if any(p['query']['split'] != 'calibration' for p in parents):
        raise ValueError('calibration contexts only')
    path = ART/'calibration_rule.json'
    if path.exists(): return load_json(path)
    rows = load_json(ART/'decisions_calibration.json')['rows']
    lookup = {(r['context'], r['method']): r for r in rows}; evidence = {}; chosen = {}
    for family in ('SET', 'GRID'):
        ps = [p for p in parents if p['query']['layout'] == family]; candidates = []
        evidence[family] = {}
        for method in OPTIONS[1:]:
            gains = np.asarray([value(p['query'], lookup[p['query']['id'], method]['action'], 'final')-
                      value(p['query'], lookup[p['query']['id'], 'SHORT']['action'], 'final') for p in ps])
            rng = np.random.default_rng(seed('calibration', family, method))
            lower = float(np.quantile(gains[rng.integers(len(gains), size=(2000, len(gains)))].mean(1), .1))
            eligible = bool(gains.mean() >= .005 and lower > 0)
            evidence[family][method] = {'mean_pp': float(gains.mean()*100), 'lower80_pp': lower*100,
                'eligible': eligible, 'gains': gains.tolist()}
            if eligible: candidates.append(method)
        chosen[family] = max(candidates, key=lambda m: evidence[family][m]['lower80_pp']) if candidates else 'SHORT'
    return put(path, {'chosen': chosen, 'evidence': evidence, 'evaluation_seen': False,
        'outer_seen': False, 'created_unix': time.time(), 'safety_guarantee': False})
