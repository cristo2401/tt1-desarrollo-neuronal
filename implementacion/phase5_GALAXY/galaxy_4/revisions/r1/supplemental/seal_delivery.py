"""Seal the closed R1 delivery, without changing its preregistered sources or history."""
import os
import platform
import subprocess
import sys
from datetime import datetime,timezone

import torch
from galaxy4r1.common import ROOT,ART,put,verify
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256


def main():
    frozen=verify();audit=load_json(ROOT/'auditor_artifacts/delivery_audit.json')
    assert audit['original_files_changed']==[]
    assert load_json(ART/'stage_A.json')['gate']['passed']
    assert load_json(ART/'stage_B.json')['gate']['passed']
    assert not load_json(ART/'stage_C.json')['gate']['passed']
    assert not(ART/'catalog_D.json').exists()
    assert all(s['status']=='FINISHED' for s in load_json(ART/'sessions.json')['sessions'])
    service={}
    for cmd in ('is-active','is-enabled'):
        r=subprocess.run(['systemctl','--user',cmd,'jarbis-vllm.service'],text=True,capture_output=True)
        service[cmd]=r.stdout.strip()
    paths=[p for p in ROOT.rglob('*') if p.is_file() and p!=ART/'delivery_manifest.json'
           and not p.name.endswith('.lock') and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts]
    result={'status':'CLOSED_AT_PREREGISTERED_C_GATE','created_utc':datetime.now(timezone.utc).isoformat(),
            'files':{str(p.relative_to(ROOT)):file_sha256(p) for p in sorted(paths)},
            'file_count':len(paths),'bytes':sum(p.stat().st_size for p in paths),
            'R1_science_freeze_files':len(frozen['files']),'historical_files_verified':audit['original_files_verified'],
            'stages_executed':['A','B','C'],'D_opened':False,'ADN_fits':0,'RL_fits':0,
            'full_GALAXY4_complete':False,'GALAXY45_opened':False,'GALAXY5_opened':False,
            'scientific_fit_paths':24+1492+12+12+1321,
            'scientific_updates':audit['B']['updates_including_parents']+audit['C']['candidate_updates']+12*256+12*512,
            'vllm':service,'environment':{'python':sys.version,'executable':sys.executable,'prefix':sys.prefix,
                'torch':torch.__version__,'cuda_runtime':torch.version.cuda,'platform':platform.platform(),
                'logical_cpus':os.cpu_count(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
            'excludes':['artifacts/delivery_manifest.json','*.lock','__pycache__','.pytest_cache'],
            'supplemental_analyses_are_post_hoc_and_do_not_change_gates':True}
    put(ART/'delivery_manifest.json',result)
    print({k:v for k,v in result.items() if k!='files'})


if __name__=='__main__':main()
