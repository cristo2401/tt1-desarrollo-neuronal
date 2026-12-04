"""Technical validation utilities; not imported or mounted by scientific workers."""
import json,sys,time,subprocess
from pathlib import Path
import torch
from galaxy4r1.programs import root,row_for
from galaxy50.runtime import Organism
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.durability import load_json
from .common import ROOT,BASE,ART,OUT,TECH,put,seed,file_sha256,initialize_worker
from .data import paired
from .training import fit

def history(label):
    records=[]
    phases=('galaxy_4_5','galaxy_4_6','galaxy_4_6_r1','galaxy_4_6_r2','galaxy_4_6_r3',
            'galaxy_5/galaxy_5_0','galaxy_5/galaxy_5_1','galaxy_5/galaxy_5_2')
    for phase in phases:
        rootdir=BASE/phase;manifest=rootdir/'auditor_artifacts/delivery_manifest.json'
        files=load_json(manifest)['files']
        for p,h in files.items():assert file_sha256(rootdir/Path(p))==h,p
        records.append(dict(phase=phase,files=len(files),manifest_sha=file_sha256(manifest)))
    return put(TECH/f'historical_{label}.json',dict(records=records,files=sum(r['files'] for r in records),verified=True))

def benchmark(device):
    initialize_worker(device)
    q=dict(id='TECH_G52R2_BENCH',layout='SET')
    row=row_for(root(torch.Generator().manual_seed(5),'SET',SearchStratum.CROSS_CALL_STATE,768,'G1'),
                lineage='TECH',origin={})
    timings=[]
    for repeat in range(3):
        m=Organism(5,'SET');m.add_task('B','A');m.install('Q1',row,seed=8);m.configure('isolate','B','Q1')
        if device=='cuda':torch.cuda.reset_peak_memory_stats()
        began=time.perf_counter()
        r=fit(m,'B',paired(q,'train',64),{1:paired(q,'inner',32),2:paired(q,'inner',32,2)},
              updates=128,stream=6,directory=TECH/'benchmark'/device/str(repeat),device=device,
              alternate=paired(q,'train',64,2))
        timings.append(dict(seconds=time.perf_counter()-began,fit_seconds=r['seconds'],
                            max_cuda_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else 0))
    return put(TECH/f'benchmark_{device}.json',dict(device=device,updates_per_repeat=128,
             repeats=timings,python=sys.version,torch=torch.__version__))

def smoke():
    from .isolation import command
    code='''
import json
from galaxy52r2 import common,data,training,experiment,factory,features,models
from galaxy52r2.common import initialize_worker,put
initialize_worker('cpu')
root=common.ART/'technical_smoke';root.mkdir(parents=True,exist_ok=True)
cfg=common.settings();cfg.update(parent_updates=4,updates=12,subsequent_updates=4,bridge_updates=8,bank_size=24,bank_attempts=2048,train_menu=4)
for mod in (common,data,training,experiment,factory,models):
    if hasattr(mod,'ART'):mod.ART=root
    if hasattr(mod,'settings'):mod.settings=lambda:dict(cfg)
q=dict(id='TECH_G52R2_SMOKE',stage='TRAIN',layout='GRID',replica=-1)
r=experiment.experience_job(q)
b=experiment.bank_job(q,'RAW')
a=next(a for a in b['bank'] if a['id'] in r['menu']['ids'])
c=experiment.candidate_job(q,r['parent']['fit']['checkpoint'],a)
t=experiment.continuation(q,a,c,'TECH')
v=experiment.bridge(q,r['parent']['fit']['checkpoint'],a,'TECH')
put(root/'complete.json',dict(passed=True,technical_only=True,entries=len(r['examples']),trajectory=True,bridge=True))
print(json.dumps({'passed':True,'technical_only':True}))
'''
    r=subprocess.run(command(['-c',code]),text=True,capture_output=True)
    if r.returncode:raise RuntimeError(r.stdout+'\n'+r.stderr)
    return put(TECH/'smoke.json',json.loads(r.stdout))

def integrity():
    from .common import verify
    verify();latest=previous=0;seals={}
    for name,path in [('learned',ART/'learned_seal.json'),('decisions',OUT/'decision_seal.json')]:
        seal=load_json(path)
        for p,h in seal['files'].items():assert file_sha256(Path(p))==h,p
        seals[name]=len(seal['files'])
    for directory in (ART,OUT/'positive_controls'):
        for p in directory.rglob('*.json'):
            d=load_json(p)
            if 'blob' not in d or 'sha256' not in d:continue
            assert Path(d['blob']).name==d['blob']
            assert file_sha256(p.parent/d['blob'])==d['sha256'];latest+=1
            if d.get('previous'):
                f=p.parent/d['previous'];assert file_sha256(f)==f.stem.rsplit('.',1)[1];previous+=1
    return put(OUT/'integrity.json',dict(seals=seals,latest_checkpoints=latest,previous_generations=previous,verified=True))

def delivery():
    assert (OUT/'integrity.json').is_file() and (ROOT/'RESULTS.md').is_file()
    target=OUT/'delivery_manifest.json'
    files=[p for p in sorted(ROOT.rglob('*')) if p.is_file() and p!=target and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts]
    d=put(target,dict(files={str(p):file_sha256(p) for p in files},file_count=len(files),bytes=sum(p.stat().st_size for p in files)))
    for p,h in d['files'].items():assert file_sha256(Path(p))==h,p
    return {k:v for k,v in d.items() if k!='files'}

if __name__=='__main__':
    a=sys.argv[1]
    if a in ('cpu','cuda'):print(benchmark(a))
    elif a.startswith('history_'):print(history(a.split('_',1)[1]))
    elif a=='smoke':print(smoke())
    elif a=='integrity':print(integrity())
    elif a=='delivery':print(delivery())
    else:raise ValueError(a)
