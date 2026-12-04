"""Technical fixtures and integrity: not imported by the scientific worker."""
import json, sys, time, subprocess
from pathlib import Path
import torch
from galaxy50.runtime import Organism
from galaxy4r1.programs import root, row_for
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.durability import load_json
from .common import ROOT, BASE, ART, OUT, TECH, put, seed, file_sha256, initialize_worker
from .data import _paired
from .training import fit

def history(label):
    records=[]
    for phase in ('galaxy_4_5','galaxy_4_6','galaxy_4_6_r1','galaxy_4_6_r2','galaxy_4_6_r3',
                  'galaxy_5/galaxy_5_0','galaxy_5/galaxy_5_1'):
        rootdir=BASE/phase; manifest=rootdir/'auditor_artifacts/delivery_manifest.json'
        files=load_json(manifest)['files']
        for p,h in files.items(): assert file_sha256(rootdir/Path(p))==h,p
        records.append(dict(phase=phase,files=len(files),manifest_sha=file_sha256(manifest)))
    return put(TECH/f'historical_{label}.json',dict(records=records,files=sum(r['files'] for r in records),verified=True))

def benchmark(device):
    initialize_worker(device)
    q=dict(id='TECH_G52_BENCH',layout='SET')
    rng=torch.Generator().manual_seed(5)
    row=row_for(root(rng,'SET',SearchStratum.CROSS_CALL_STATE,768,'G1'),lineage='TECH',origin={})
    m=Organism(5,'SET');m.add_task('B','A');m.install('Q1',row,seed=8);m.configure('isolate','B','Q1')
    if device=='cuda': torch.cuda.reset_peak_memory_stats()
    began=time.perf_counter()
    r=fit(m,'B',_paired(q,'train',64),_paired(q,'inner',32),updates=128,stream=6,
          directory=TECH/'benchmark'/device,device=device)
    result=dict(device=device,seconds=time.perf_counter()-began,fit_seconds=r['seconds'],updates=128,
                max_cuda_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else 0,
                python=sys.version,torch=torch.__version__)
    return put(TECH/f'benchmark_{device}.json',result)

def smoke():
    from .isolation import command
    code='''
import json
from galaxy52 import common,data,training,factory,experiment
from galaxy52.common import initialize_worker,put
initialize_worker('cpu')
root=common.ART/'technical_smoke'
cfg=common.settings();cfg.update(parent_updates=4,long_updates=12,subsequent_updates=4,bridge_updates=8,recovery_updates=8)
for mod in (common,data,training,factory,experiment):
    if hasattr(mod,'ART'):mod.ART=root
    if hasattr(mod,'settings'):mod.settings=lambda:dict(cfg)
# Small fit horizons do not include 128: selection fields are tested separately.
q=dict(id='TECH_G52_SANDBOX',layout='SET',replica=-1)
p=experiment.parent_job(q); b=factory.pool(q)
action=next(a for a in b['menu'] if a['program'] is not None)
m=experiment.initial(q,p['fit']['checkpoint'],action)
r=training.fit(m,'B',data.panel(q,'B','train'),data.panel(q,'B','inner'),updates=12,stream=99,directory=root/'fit',horizons=(4,8))
result=dict(status='COMPLETE',fit=r)
tr=experiment.trajectory(q,action,result,'TECH')
vv=experiment.variants(q,p['fit']['checkpoint'],action)
rr=experiment.recovery(q,p['fit']['checkpoint'],action,tr)
put(root/'complete.json',dict(passed=True,variants=len(vv),trajectory=True,recovery=True))
print(json.dumps({'passed':True,'all_stages_exercised':True,'technical_only':True}))
'''
    r=subprocess.run(command(['-c',code]),text=True,capture_output=True)
    if r.returncode:
        raise RuntimeError(r.stdout+'\n'+r.stderr)
    return put(TECH/'smoke.json',json.loads(r.stdout))

def integrity():
    from .common import verify
    verify()
    seal=load_json(OUT/'decision_seal.json')
    for p,h in seal['files'].items():assert file_sha256(Path(p))==h,p
    latest=previous=0
    for rootdir in (ART,OUT/'positive_controls'):
        for p in rootdir.rglob('*.json'):
            d=load_json(p)
            if 'blob' not in d or 'sha256' not in d:continue
            assert Path(d['blob']).name==d['blob']
            assert file_sha256(p.parent/d['blob'])==d['sha256'];latest+=1
            if d.get('previous'):
                f=p.parent/d['previous'];assert f.is_file()
                assert file_sha256(f)==f.stem.rsplit('.',1)[1];previous+=1
    return put(OUT/'durability.json',dict(decision_files=len(seal['files']),latest_checkpoints=latest,previous_generations=previous,verified=True))

def delivery():
    assert (ROOT/'RESULTS.md').is_file() and (OUT/'durability.json').is_file()
    target=OUT/'delivery_manifest.json'
    files=[p for p in sorted(ROOT.rglob('*')) if p.is_file() and p!=target and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts]
    result=put(target,dict(files={str(p):file_sha256(p) for p in files},file_count=len(files),bytes=sum(p.stat().st_size for p in files)))
    for p,h in result['files'].items():assert file_sha256(Path(p))==h,p
    return {k:v for k,v in result.items() if k!='files'}

if __name__=='__main__':
    action=sys.argv[1]
    if action in ('cpu','cuda'):print(benchmark(action))
    elif action.startswith('history_'):print(history(action.split('_',1)[1]))
    elif action=='smoke':print(smoke())
    elif action=='integrity':print(integrity())
    elif action=='delivery':print(delivery())
    else:raise ValueError(action)
