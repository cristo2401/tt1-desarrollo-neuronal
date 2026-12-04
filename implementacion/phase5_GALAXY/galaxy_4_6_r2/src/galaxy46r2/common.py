from pathlib import Path
import time
import numpy as np
from galaxy35.common import put, initialize, resource_guard, settings as inherited
from galaxy4.common import initialize_worker
from neurodev_galaxy2.durability import derived_seed, load_json
from neurodev_galaxy2.provenance import file_sha256
from neurodev_galaxy2.contracts import canonical_sha256 as digest

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / 'artifacts'
OUT = ROOT / 'auditor_artifacts'
TECH = ROOT / 'technical_artifacts'
FAMILIES = {'SET': 'SET_EPISODIC', 'GRID': 'GRID_MULTISCALE'}


def settings():
    return {**inherited(), 'namespace': 'GALAXY46R2_REPLICATION_SPATIAL_20261023_V1',
            'workers': 12, 'max_seconds': 7200, 'max_gib': 20,
            'galaxy5_open': False, 'historical_reserves_open': False}


def seed(*parts):
    return derived_seed(settings()['namespace'], *parts)


def design(split='replication', per_family=32):
    return [{'id': f'G46R2_{split}_{layout}_{i}', 'split': split,
             'layout': layout, 'mechanism': mechanism, 'replica': i}
            for layout, mechanism in FAMILIES.items() for i in range(per_family)]


def guard():
    ART.mkdir(parents=True, exist_ok=True)
    resource_guard(ART)
    if sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file()) > settings()['max_gib'] * 2**30:
        raise RuntimeError('storage budget reached; resume only after review')


def freeze(stage, files):
    from galaxy46r1.common import verify as prior_verify
    prior = prior_verify('B')
    paths = set(Path(p) for p in prior['files']) | set(files)
    return put(ART / f'freeze_{stage}.json', {
        'settings': settings(), 'created_unix': time.time(),
        'files': {str(p): file_sha256(p) for p in sorted(paths)}})


def verify(stage):
    r = load_json(ART / f'freeze_{stage}.json')
    if r['settings'] != settings():
        raise ValueError('changed settings')
    for p, h in r['files'].items():
        if file_sha256(Path(p)) != h:
            raise ValueError(f'changed frozen file: {p}')
    return r


def paired(values, key):
    x = np.asarray(values, dtype=float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('invalid contrast')
    rng = np.random.default_rng(seed('bootstrap', key))
    b = x[rng.integers(len(x), size=(10000, len(x)))].mean(1)
    return {'mean_pp': float(100*x.mean()),
            'ci95_pp': (100*np.quantile(b, [.025, .975])).tolist(),
            'positive_blocks': int((x > 0).sum()), 'blocks': len(x)}
