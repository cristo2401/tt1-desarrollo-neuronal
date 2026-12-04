from pathlib import Path
import time
from galaxy4.common import initialize_worker
from galaxy35.common import put, resource_guard
from galaxy35.common import settings as inherited
from neurodev_galaxy2.durability import derived_seed, load_json, save_json
from neurodev_galaxy2.contracts import canonical_sha256

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / 'artifacts'
OUT = ROOT / 'auditor_artifacts'
TECH = ROOT / 'technical_artifacts'
PROFILES = ('B', 'BALANCED')
POLICY_SEEDS = (4501, 4502, 4503)


def settings():
    return {**inherited(), 'namespace': 'GALAXY4_DNA_PILOT_20261023_V1',
            'train_blocks': 24, 'diagnostic_blocks': 12, 'evaluation_blocks': 24,
            'initial_actions': 16, 'updates': 256, 'policy_steps': 400,
            'rl_episodes': 96, 'rl_batch': 8, 'temperature': .2,
            'exploration': .2, 'policy_lr': .001, 'policy_weight_decay': .0001,
            'policy_kl': .01, 'policy_entropy': .001, 'max_seconds': 7200,
            'max_gib': 20, 'profile_seeds': list(POLICY_SEEDS), 'workers': 12,
            'old_reserve_open': False, 'galaxy45_executed': False}


def seed(*parts):
    return derived_seed(settings()['namespace'], *parts)


def guard():
    ART.mkdir(parents=True, exist_ok=True)
    resource_guard(ART)
    if sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file()) > settings()['max_gib'] * 2**30:
        raise RuntimeError('pilot storage limit')


def utility(result, noop, profile):
    if result.get('failure'):
        return -1.
    b = result['B']['accuracy'] - noop['B']['accuracy']
    a = result['A']['accuracy'] - noop['A']['accuracy']
    return b if profile == 'B' else .5 * (a + b)


def digest(value):
    return canonical_sha256(value)


def freeze():
    from galaxy4r1.common import verify as verify_r1
    from neurodev_galaxy2.provenance import file_sha256
    old = verify_r1()
    paths = set(Path(p) for p in old['files'])
    paths.update((ROOT / 'src').rglob('*.py'))
    paths.update((ROOT / 'tests').rglob('*.py'))
    paths.update(ROOT / p for p in ('AMENDMENT.md', 'PROTOCOL.md', 'env.sh', 'run.sh'))
    paths.update(TECH / p for p in ('tests.json', 'benchmark.json', 'isolation.json'))
    return put(ART / 'freeze.json', {'settings': settings(),
               'created_unix': time.time(), 'files': {str(p): file_sha256(p) for p in sorted(paths)}})


def verify():
    from neurodev_galaxy2.provenance import file_sha256
    r = load_json(ART / 'freeze.json')
    if r['settings'] != settings():
        raise ValueError('pilot settings changed')
    for p, h in r['files'].items():
        if file_sha256(Path(p)) != h:
            raise ValueError(f'frozen file changed: {p}')
    return r
