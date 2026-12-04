from pathlib import Path
import time
from galaxy35.common import put, initialize, resource_guard, settings as inherited
from galaxy4.common import initialize_worker
from neurodev_galaxy2.durability import derived_seed, load_json
from neurodev_galaxy2.provenance import file_sha256
from neurodev_galaxy2.contracts import canonical_sha256 as digest

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT/'artifacts'
OUT = ROOT/'auditor_artifacts'
TECH = ROOT/'technical_artifacts'
FAMILIES = {'SET': 'SET_EPISODIC', 'GRID': 'GRID_MULTISCALE'}

def settings():
    return {**inherited(), 'namespace': 'GALAXY46R3_SELECTOR_ADAPTATION_20261023_V1',
            'workers': 12, 'max_seconds': 7200, 'max_gib': 20,
            'counts_per_family': {'train': 64, 'calibration': 32, 'evaluation': 48},
            'bank_size': 512, 'bank_attempts': 32000, 'model_steps': 600,
            'galaxy5_open': False, 'historical_reserves_open': False}

def seed(*parts):
    return derived_seed(settings()['namespace'], *parts)

def design(split):
    return [{'id': f'G46R3_{split}_{layout}_{i}', 'split': split, 'layout': layout,
             'mechanism': mechanism, 'replica': i}
            for layout, mechanism in FAMILIES.items()
            for i in range(settings()['counts_per_family'][split])]

def guard():
    ART.mkdir(parents=True, exist_ok=True); resource_guard(ART)
    if sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file()) > settings()['max_gib']*2**30:
        raise RuntimeError('storage budget reached; progress saved')

def freeze(files):
    from galaxy46r2.common import verify as verify_previous
    previous = verify_previous('R2')
    paths = set(Path(p) for p in previous['files']) | set(files)
    return put(ART/'freeze.json', {'settings': settings(), 'created_unix': time.time(),
        'files': {str(p): file_sha256(p) for p in sorted(paths)}})

def verify():
    r = load_json(ART/'freeze.json')
    if r['settings'] != settings(): raise ValueError('changed settings')
    for p, h in r['files'].items():
        if file_sha256(Path(p)) != h: raise ValueError('changed frozen file: '+p)
    return r
