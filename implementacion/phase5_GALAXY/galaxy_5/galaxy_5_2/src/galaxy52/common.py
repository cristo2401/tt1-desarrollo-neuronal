from pathlib import Path
from galaxy35.common import put, capture_rng, restore_rng, resource_guard
from galaxy4.common import initialize_worker
from neurodev_galaxy2.durability import derived_seed, load_json
from neurodev_galaxy2.contracts import canonical_sha256 as digest
from neurodev_galaxy2.provenance import file_sha256

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parent.parent
ART, OUT, TECH = (ROOT / p for p in ('artifacts', 'auditor_artifacts', 'technical_artifacts'))
NAMESPACE = 'GALAXY52_CAUSAL_MEMORY_20261024_V1'
POLICIES = ('LONG', 'SHORT', 'SIZE', 'UNIFORM', 'NOOP')

def seed(*parts):
    return derived_seed(NAMESPACE, *parts)

def settings():
    return dict(namespace=NAMESPACE, contexts_per_layout=16, workers=12,
                bank_size=128, bank_attempts=24000, menu_live=4, menu_random=4,
                parent_updates=256, short_updates=128, long_updates=2048,
                subsequent_updates=512, bridge_updates=1024, recovery_updates=512,
                batch_size=32, learning_rate=.0007, weight_decay=.00008,
                gradient_clip=3., checkpoint_interval=32,
                train_pairs=1024, inner_pairs=256, outer_pairs=512,
                bootstrap_replicates=10000, maximum_parameters=9200,
                max_seconds=7200)

def design():
    return [dict(id=f'G52_{layout}_{i:02d}', layout=layout, replica=i)
            for layout in ('SET', 'GRID') for i in range(settings()['contexts_per_layout'])]

def verify():
    r = load_json(ART/('freeze_r1.json' if (ART/'freeze_r1.json').exists() else 'freeze.json'))
    assert r['settings'] == settings()
    for p, h in r['files'].items():
        assert file_sha256(Path(p)) == h, p
    return r
