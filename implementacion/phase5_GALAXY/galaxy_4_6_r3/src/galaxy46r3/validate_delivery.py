from pathlib import Path
from collections import defaultdict
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256
from .common import ART, OUT, ROOT, put, verify, design
from .factory import actions, structural_group, partition, validate
from .experiment import path_for
from .learning import verify_models, verify_legacy
from .data import panels

def run():
    verify(); verify_models(); verify_legacy(); load_json(ART/'complete.json')
    if (OUT/'validation.json').exists(): return load_json(OUT/'validation.json')
    hashes = defaultdict(set); groups = defaultdict(set); cache = {}; lineages = defaultdict(set)
    datasets = {}; chosen_programs = 0; qualification = {}
    for split in ('train', 'calibration', 'evaluation'):
        info = load_json(ART/f'parents_{split}.json'); qualification[split] = info['coverage']
        for q in design(split):
            p = load_json(ART/'parents'/q['id']/'result.json')
            d = panels(q, outer=True)
            for name, panel in d.items():
                manifest = panel.manifest()
                # Compare actual tensor content, not metadata identifying the split.
                h = panel.sha256
                if h in datasets: raise AssertionError('repeated dataset manifest')
                datasets[h] = [q['id'], name]
            if not p['qualified']: continue
            b = load_json(ART/'pools'/(q['id']+'.json'))
            assert len(b['bank']) == 512
            for a in b['bank']:
                row = a['program']; h = row['program_sha256']
                if h not in cache: cache[h] = structural_group(row)
                g = cache[h]
                assert g == a['structural_group'] and partition(g) == split
                hashes[split].add(h); groups[split].add(g); lineages[split].add(row['lineage'])
            for a in actions(b): validate(p, a); chosen_programs += 1
    for a, b in [('train', 'calibration'), ('train', 'evaluation'), ('calibration', 'evaluation')]:
        for collection in (hashes, groups, lineages): assert not collection[a] & collection[b]
    model_time = load_json(ART/'model_seal.json')['created_unix']
    calibration_time = load_json(ART/'calibration_rule.json')['created_unix']
    for split in ('calibration', 'evaluation'):
        dd = load_json(ART/f'decisions_{split}.json')
        assert model_time < dd['created_unix'] and not dd['finals_used'] and not dd['outer_used']
        if split == 'evaluation': assert calibration_time < dd['created_unix']
        ids = load_json(ART/f'parents_{split}.json')['qualified_ids']
        for i in ids:
            p = load_json(ART/'parents'/i/'result.json'); b = load_json(ART/'pools'/(i+'.json'))
            for a in actions(b):
                folder, _ = path_for(p['query'], a, 'final')
                assert (folder/'result.json').stat().st_mtime >= dd['created_unix']
        for r in dd['rows']:
            assert r['logical_adaptation_updates'] == 3328
            if r['method'] == 'ADAPTIVE' and r['action']['program'] is not None:
                p = load_json(ART/'parents'/r['context']/'result.json'); a = r['action']
                n = a['program']['cost']['resident_parameters']
                dynamic = load_json(path_for(p['query'], a, 'final')[0]/'result.json')
                static = load_json(path_for(p['query'], a, 'final', n)[0]/'result.json')
                assert static['resident_parameters'] == dynamic['resident_parameters']
    historical = {}
    for folder in ('galaxy_4_5', 'galaxy_4_6', 'galaxy_4_6_r1', 'galaxy_4_6_r2'):
        root = ROOT.parent/folder; m = load_json(root/'auditor_artifacts/delivery_manifest.json')
        for path, h in m['files'].items():
            file = root/path
            if file_sha256(file) != h: raise ValueError('historical file changed: '+str(file))
        historical[folder] = {'files': len(m['files']), 'unchanged': True}
    return put(OUT/'validation.json', {'passed': True, 'no_cross_split_hash_or_graph_or_lineage_overlap': True,
        'bank_unique_hashes': {s: len(v) for s, v in hashes.items()},
        'structural_groups': {s: len(v) for s, v in groups.items()}, 'replayed_menu_actions': chosen_programs,
        'distinct_dataset_manifests': len(datasets), 'qualification': qualification,
        'decision_timing_and_static_parameters_verified': True, 'historical': historical})
