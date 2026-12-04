from pathlib import Path
import time
from galaxy35.common import put, resource_guard, initialize, settings as inherited_settings
from galaxy4.common import initialize_worker
from galaxy45.common import inherited_policy_files
from neurodev_galaxy2.durability import derived_seed, load_json
from neurodev_galaxy2.contracts import canonical_sha256 as digest
from neurodev_galaxy2.provenance import file_sha256

ROOT=Path(__file__).resolve().parents[2]
ART=ROOT/'artifacts'; OUT=ROOT/'auditor_artifacts'; TECH=ROOT/'technical_artifacts'
KINDS=('BLIND','SNAPSHOT','CURVE','FUNCTIONAL'); SEEDS=(4601,4602,4603)

def settings():
    return {**inherited_settings(),'namespace':'GALAXY46_20261023_V1',
        'blocks':{'diagnostic':18,'train':48,'evaluation':48,'replication':24},
        'workers':12,'final_updates':512,'pool_size':8,'bank_size':64,'bank_attempts':2000,
        'max_seconds':7200,'max_gib':20,'fit_steps':600,'refiner_seeds':list(SEEDS),
        'galaxy5_open':False,'historical_reserves_open':False,'new_RL_executed':False}

def seed(*parts):return derived_seed(settings()['namespace'],*parts)

def design(split):
    return [{'id':f'G46V1_{split}_{layout}_{j}_{i}','split':split,'layout':layout,'mechanism':m,'replica':i}
        for layout,ms in settings()['pilot_mechanisms'].items() for j,m in enumerate(ms)
        for i in range(settings()['blocks'][split]//6)]

def guard():
    ART.mkdir(parents=True,exist_ok=True);resource_guard(ART)
    if sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())>settings()['max_gib']*2**30:
        raise RuntimeError('storage budget reached')

def old_weights():
    paths=list(inherited_policy_files())
    for k in ('FULL','BLIND'):
        for s in (4501,4502,4503):
            p=ROOT.parent/'galaxy_4_5/artifacts/models'/k/str(s)/'checkpoint.json'
            paths += [p,p.parent/load_json(p)['blob']]
    return paths

def freeze():
    from galaxy45.common import verify as previous_verify
    old=previous_verify();paths=set(Path(p) for p in old['files'])|set(old_weights())
    paths.update((ROOT/'src').rglob('*.py'));paths.update((ROOT/'tests').rglob('*.py'))
    paths.update(ROOT/p for p in ('PLAN.md','PROTOCOL.md','env.sh','run.sh'))
    paths.update(TECH/p for p in ('tests.json','benchmark.json','isolation.json'))
    return put(ART/'freeze.json',{'settings':settings(),'created_unix':time.time(),
        'files':{str(p):file_sha256(p) for p in sorted(paths)}})

def verify():
    r=load_json(ART/'freeze.json')
    if r['settings']!=settings():raise ValueError('changed settings')
    for p,h in r['files'].items():
        if file_sha256(Path(p))!=h:raise ValueError(f'changed frozen file: {p}')
    return r
