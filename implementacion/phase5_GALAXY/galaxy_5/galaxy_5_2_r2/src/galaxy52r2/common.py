from pathlib import Path
from galaxy35.common import put, capture_rng, restore_rng, resource_guard
from galaxy4.common import initialize_worker
from neurodev_galaxy2.durability import derived_seed, load_json
from neurodev_galaxy2.contracts import canonical_sha256 as digest
from neurodev_galaxy2.provenance import file_sha256

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parent.parent
ART, OUT, TECH = (ROOT / p for p in ('artifacts', 'auditor_artifacts', 'technical_artifacts'))
NAMESPACE = 'GALAXY52R2_DICTIONARIES_20261030_V1'
FACTORIES = ('RAW', 'LIBRARY', 'SHUFFLED')
RETRIEVERS = ('BASE', 'DIRECT', 'SPARSE')
POLICIES = tuple(f'{f}_{r}' for f in FACTORIES for r in RETRIEVERS) + ('RAW_RIDGE', 'LIBRARY_RIDGE')
CONTINUOUS = ('RAW_BASE', 'RAW_SPARSE', 'LIBRARY_BASE', 'LIBRARY_SPARSE')

def seed(*parts):
    return derived_seed(NAMESPACE, *parts)

def settings():
    return dict(namespace=NAMESPACE, train_per_family=12, cal_per_family=4, eval_per_family=16,
                bank_size=128, bank_attempts=8192, train_menu=16, eval_menu=6,
                parent_updates=256, updates=2048, subsequent_updates=512, bridge_updates=1024,
                batch_size=32, learning_rate=.0007, weight_decay=.00008, gradient_clip=3.,
                checkpoint_interval=64, train_pairs=512, inner_pairs=128, outer_pairs=512,
                atoms=64, dictionary_alpha=1., dictionary_epochs=300, sparsity=4,
                library_size=24, block_min=2, block_max=5, min_support=3,
                knn_options=[3,9,21], ridge_options=[.1,1.,10.,100.], workers=12,
                max_seconds=7200, bootstrap=20000, maximum_parameters=9200)

def design(stage):
    if stage not in ('TRAIN','CAL','EVAL'):
        raise ValueError('stage')
    return [dict(id=f'G52R2_{stage}_{layout}_{i:02d}', stage=stage, layout=layout, replica=i)
            for layout in ('SET','GRID') for i in range(settings()[stage.lower()+'_per_family'])]

def verify():
    d = load_json(ART/'freeze.json')
    assert d['settings'] == settings()
    for p,h in d['files'].items():
        assert file_sha256(Path(p)) == h, p
    return d
