from pathlib import Path
import time
from galaxy35.common import put, resource_guard, settings as inherited, initialize
from galaxy4.common import initialize_worker
from neurodev_galaxy2.durability import derived_seed, load_json
from neurodev_galaxy2.contracts import canonical_sha256 as digest

ROOT=Path(__file__).resolve().parents[2]
ART=ROOT/'artifacts'
OUT=ROOT/'auditor_artifacts'
TECH=ROOT/'technical_artifacts'
OLD=ROOT.parent/'galaxy_4/dna_pilot'
SEEDS=(4501,4502,4503)
KINDS=('FULL','COMPACT','BLIND','NO_RECEIVER')


def settings():
    return {**inherited(),'namespace':'GALAXY45_20261023_V1',
        'blocks':{'train':48,'development':12,'calibration':12,'evaluation':48},
        'initial_per_block':2,'successors_per_initial':8,'probe_choices':[64,128,256],
        'final_updates':256,'fit_steps':600,'policy_lr':.001,'policy_weight_decay':.0001,
        'hidden':[64,32],'refiner_seeds':list(SEEDS),'workers':12,'max_seconds':7200,'max_gib':20,
        'rl_episodes':96,'rl_batch':8,'rl_lr':.0005,'kl_weight':.01,'entropy_weight':.001,
        'exploration':.2,'temperature':.2,'calibration_level':.9,
        'primary_minimum_pp':.5,'minimum_coverage':.9,'conservation_B_tolerance':.01,
        'galaxy5_open':False,'historical_reserves_open':False}


def seed(*parts):return derived_seed(settings()['namespace'],*parts)


def design(split):
    return [{'id':f'G45V1_{split}_{layout}_{j}_{i}','split':split,'layout':layout,
             'mechanism':m,'replica':i}
        for layout,ms in settings()['pilot_mechanisms'].items() for j,m in enumerate(ms)
        for i in range(settings()['blocks'][split]//6)]


def guard():
    ART.mkdir(parents=True,exist_ok=True); resource_guard(ART)
    if sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())>settings()['max_gib']*2**30:
        raise RuntimeError('GALAXY.4.5 storage limit')


def inherited_policy_files():
    paths=[]
    for s in SEEDS:
        for kind in ('SUP_EQUAL','GLOBAL','RL'):
            p=OLD/'artifacts/policies/B'/str(s)/kind/'checkpoint.json'
            paths.extend([p,p.parent/load_json(p)['blob']])
    return paths


def freeze():
    from galaxy4dna.common import verify as old_verify
    from neurodev_galaxy2.provenance import file_sha256
    old=old_verify(); paths=set(Path(p) for p in old['files'])
    paths.update(inherited_policy_files())
    paths.update((ROOT/'src').rglob('*.py'));paths.update((ROOT/'tests').rglob('*.py'))
    paths.update(ROOT/p for p in ('PLAN.md','PROTOCOL.md','env.sh','run.sh'))
    paths.update(TECH/p for p in ('tests.json','benchmark.json','isolation.json'))
    return put(ART/'freeze.json',{'settings':settings(),'created_unix':time.time(),
        'files':{str(p):file_sha256(p) for p in sorted(paths)}})


def verify():
    from neurodev_galaxy2.provenance import file_sha256
    r=load_json(ART/'freeze.json')
    if r['settings']!=settings():raise ValueError('settings changed')
    for p,h in r['files'].items():
        if file_sha256(Path(p))!=h:raise ValueError(f'frozen source changed: {p}')
    return r
