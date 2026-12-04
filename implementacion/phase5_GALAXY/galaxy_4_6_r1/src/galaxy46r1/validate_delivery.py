"""Post-run integrity checks. Does not train, select or change scientific records."""
from pathlib import Path
import concurrent.futures as cf
import time
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256
from .common import ROOT, ART, OUT, put, verify, initialize
from .data import panels
from .factory import validate, FACTORIES
from .experiment import path_for, result
from .learning import verify_models


def historical(folder):
    manifest = load_json(folder/'auditor_artifacts/delivery_manifest.json')
    def checked(item):
        rel, expected = item
        if file_sha256(folder/rel) != expected:
            raise AssertionError(f'historical file changed: {folder/rel}')
    with cf.ThreadPoolExecutor(max_workers=12) as ex:
        list(ex.map(checked, manifest['files'].items()))
    return {'files_verified': len(manifest['files']), 'bytes': manifest['bytes']}


def validate_all():
    initialize(); a = verify('A'); b = verify('B')
    complete = load_json(ART/'complete.json'); analysis = load_json(OUT/'analysis.json')
    histories = {name: historical(ROOT.parent/name) for name in ('galaxy_4_5', 'galaxy_4_6')}
    selected = 0; panels_by_split = {}; old_panels = set(); implant_panels = set()
    for p in (ROOT.parent/'galaxy_4_6/artifacts/parents').glob('*/result.json'):
        for v in load_json(p)['panels'].values():
            old_panels.add(v['dataset_sha256'])
    implant = load_json(OUT/'implant_summary.json')
    for r in implant['rows']:
        implant_panels.update(v['dataset_sha256'] for v in r['panels'].values())
    parents = {}
    for p in (ART/'parents').glob('*/result.json'):
        r = load_json(p); q = r['query']; parents[q['id']] = r
        hashes = {v.manifest()['dataset_sha256'] for v in panels(q, outer=True).values()}
        panels_by_split.setdefault(q['split'], set()).update(hashes)
        pool_path = ART/'pools'/(q['id']+'.json')
        if not pool_path.exists():
            continue
        pool = load_json(pool_path)
        if len(pool['bank']) != 256 or len({a['id'] for a in pool['bank']}) != 256:
            raise AssertionError('bank size/uniqueness')
        for f in FACTORIES:
            if len({a['id'] for a in pool[f]}) != 8:
                raise AssertionError('pool uniqueness')
            for action in pool[f]:
                validate(r, action); selected += 1
    current = set.union(*panels_by_split.values())
    if current & old_panels or current & implant_panels:
        raise AssertionError('dataset overlap with previous campaign or human diagnostic')
    if panels_by_split.get('train', set()) & panels_by_split.get('evaluation', set()):
        raise AssertionError('train/evaluation dataset overlap')
    checks = {'no_previous_dataset_overlap': True, 'no_human_diagnostic_overlap': True,
              'no_train_evaluation_overlap': True, 'selected_actions_replayed': selected}
    if complete['selector_executed']:
        seal = verify_models(); stamp = (ART/'model_seal.json').stat().st_mtime
        eval_parents = [p for p in (ART/'parents').glob('*/result.json') if load_json(p)['query']['split'] == 'evaluation']
        if stamp >= min(p.stat().st_mtime for p in eval_parents):
            raise AssertionError('evaluation started before model seal')
        checks['model_files_verified'] = len(seal['files'])
        checks['models_sealed_before_evaluation'] = True
    if complete['evaluation_executed']:
        decisions = load_json(ART/'decisions_evaluation.json'); stamp = decisions['created_unix']
        for r in decisions['rows']:
            p = parents[r['context']]; q = p['query']; action = r['action']
            folder = path_for(q, action, 'final')[0]
            if folder.joinpath('result.json').stat().st_mtime <= stamp:
                raise AssertionError('final result predated decision')
            if r['factory'] == 'FUNCTIONAL' and r['method'] == 'BEST256' and action['program'] is not None:
                n = action['program']['cost']['resident_parameters']
                if result(q, action, 'final')['resident_parameters'] != result(q, action, 'final', n)['resident_parameters']:
                    raise AssertionError('unmatched static parameters')
        checks['decisions_before_final_results'] = True
        checks['static_parameters_exactly_matched'] = True
    return put(OUT/'final_validation.json', {'passed': True, 'freeze_A_files': len(a['files']),
        'freeze_B_files': len(b['files']), 'historical': histories, 'checks': checks,
        'current_dataset_hashes': len(current), 'scientific_parents': len(parents),
        'failures': analysis.get('failures', []), 'no_training_performed_by_audit': True})


def delivery():
    path = OUT/'delivery_manifest.json'
    exclusions = {path, OUT/'delivery_check.json'}
    files = sorted(p for p in ROOT.rglob('*') if p.is_file() and p not in exclusions)
    manifest = put(path, {'created_unix': time.time(), 'count': len(files),
        'bytes': sum(p.stat().st_size for p in files),
        'files': {str(p.relative_to(ROOT)): file_sha256(p) for p in files},
        'excluded_self_and_check': [str(p.relative_to(ROOT)) for p in exclusions]})
    for rel, h in manifest['files'].items():
        if file_sha256(ROOT/rel) != h:
            raise AssertionError(f'delivery hash mismatch: {rel}')
    return put(OUT/'delivery_check.json', {'passed': True, 'count': len(files), 'bytes': manifest['bytes']})


if __name__ == '__main__':
    import sys
    print(delivery() if sys.argv[1:] == ['seal'] else validate_all())
