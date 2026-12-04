"""Read-only scientific and historical checks, then immutable audit record."""
from pathlib import Path
from neurodev_galaxy2.durability import load_json
from galaxy46r1.validate_delivery import historical
from .common import ROOT, ART, OUT, initialize, put, verify
from .data import panels
from .factory import validate
from .experiment import path_for, result
from .learning import verify_models


def run():
    initialize(); frozen = verify('R2'); models = verify_models()
    histories = {n: historical(ROOT.parent/n) for n in ('galaxy_4_5', 'galaxy_4_6', 'galaxy_4_6_r1')}
    parents = {p.parent.name: load_json(p) for p in (ART/'parents').glob('*/result.json')}
    hashes = {}; replayed = 0; selected_costs = []
    for i, p in parents.items():
        q = p['query']; hs = {v.sha256 for v in panels(q, outer=True).values()}
        if len(hs) != 6:
            raise AssertionError('within-block data overlap')
        hashes.setdefault(q['split'], set()).update(hs)
        if not p['qualified']:
            continue
        pool = load_json(ART/'pools'/(i+'.json')); expected = 256 if q['split'] == 'replication' else 512
        if len(pool['bank']) != expected or len({a['id'] for a in pool['bank']}) != expected:
            raise AssertionError('bank size or uniqueness')
        fs = ('FUNCTIONAL',) if q['split'] == 'replication' else ('UNIFORM', 'FUNCTIONAL', 'CONTEXT', 'SPATIAL')
        for f in fs:
            if len({a['id'] for a in pool[f]}) != 8:
                raise AssertionError('factory duplicates')
            for a in pool[f]:
                validate(p, a); replayed += 1
    split_names = sorted(hashes)
    for n, a in enumerate(split_names):
        for b in split_names[n+1:]:
            if hashes[a] & hashes[b]:
                raise AssertionError('cross-split overlap')
    previous = set()
    from galaxy46r1.data import panels as old_panels
    for p in (ROOT.parent/'galaxy_4_6_r1/artifacts/parents').glob('*/result.json'):
        previous.update(v.sha256 for v in old_panels(load_json(p)['query'], outer=True).values())
    if set.union(*hashes.values()) & previous:
        raise AssertionError('overlap with R1')
    freeze_stamp = load_json(ART/'freeze_R2.json')['created_unix']
    if any((ART/'parents'/i/'result.json').stat().st_mtime <= freeze_stamp for i in parents):
        raise AssertionError('scientific parent before freeze')
    choice_stamp = load_json(ART/'horizon_choice.json')['created_unix']
    if any((ART/'parents'/i/'result.json').stat().st_mtime <= choice_stamp for i, p in parents.items() if p['query']['split'] == 'spatial'):
        raise AssertionError('evaluation before horizon seal')
    for split in ('replication', 'pilot', 'spatial'):
        decisions = load_json(ART/f'decisions_{split}.json')
        for r in decisions['rows']:
            p = parents[r['context']]; q = p['query']; a = r['action']
            if (path_for(q, a, 'final')[0]/'result.json').stat().st_mtime <= decisions['created_unix']:
                raise AssertionError('final outcomes before decisions')
            if split == 'replication' and r['method'] == 'RANK' and a['program'] is not None:
                n = a['program']['cost']['resident_parameters']
                if result(q, a, 'final')['resident_parameters'] != result(q, a, 'final', n)['resident_parameters']:
                    raise AssertionError('static parameter mismatch')
            cost = a['program']['cost'] if a['program'] is not None else {}
            selected_costs.append({'context': q['id'], 'split': split, 'family': q['mechanism'],
                'method': r['factory']+'/'+r['method'], 'action': a['id'], 'cost_Q': cost,
                'logical_updates': r['logical_adaptation_updates'], 'meta_forward_passes': 27 if r['method'] in ('MSE', 'RANK') else 0})
        if split != 'replication':
            promotion_stamp = load_json(ART/f'promotions_{split}.json')['created_unix']
            for i, p in parents.items():
                if p['query']['split'] == split:
                    for f in (ART/'arms'/i).glob('*/result_256.json'):
                        if f.stat().st_mtime <= promotion_stamp:
                            raise AssertionError('promotion after 256 outcomes')
    return put(OUT/'final_validation.json', {'passed': True, 'historical': histories, 'frozen_files': len(frozen['files']),
        'frozen_model_files': len(models['files']), 'selected_actions_replayed': replayed,
        'data_hashes': {k: len(v) for k, v in hashes.items()}, 'no_R1_or_cross_split_overlap': True,
        'decisions_before_final_results': True, 'promotions_before_later_results': True,
        'horizon_policy_before_evaluation': True, 'static_parameters_exactly_matched': True,
        'selected_costs': selected_costs})


if __name__ == '__main__':
    print({k: v for k, v in run().items() if k != 'selected_costs'})
