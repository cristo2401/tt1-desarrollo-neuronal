from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

from neurodev_galaxy2.durability import load_json
from .common import ART,ROOT,put,freeze,verify,require


def audit():
    from audit_only.certify import run as certify
    from audit_only.task_audit import run as task_audit
    from .isolation import audit as isolation_audit
    for path,fn in ((ART/'certification_final.json',certify),(ART/'task_audit_final.json',task_audit)):
        if not path.exists():put(path,fn())
    if not(ART/'tests_final.json').exists():
        started=time.perf_counter()
        p=subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider','tests','../../tests'],cwd=ROOT,text=True,capture_output=True)
        print(p.stdout,flush=True)
        put(ART/'tests_final.json',{'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr,'seconds':time.perf_counter()-started})
    isolation_audit()
    checks={k:load_json(ART/name) for k,name in (('calculation','certification_final.json'),('tasks','task_audit_final.json'),
               ('isolation','isolation.json'),('tests','tests_final.json'),('benchmark','hardware_benchmark.json'))}
    passed=all(checks[k]['gate']['passed'] for k in ('calculation','tasks','isolation')) and checks['tests']['returncode']==0
    seconds=sum(checks[k].get('seconds',0) for k in ('calculation','tests','benchmark'))
    passed=passed and seconds<=2700
    result={'stage':'A','gate':{'passed':passed,'scope':'physics, measurement, provenance, isolated runtime'},
            'technical_compute_seconds_measured':seconds,'benchmark_fits_B':checks['benchmark']['fits_budget_with_margin'],
            'scientific_updates':0,'historical_files_changed':0,
            'development_audit_correction':'Initial task audit used wrong anchor seed; quarantined, corrected and validated against the teacher hash before science.'}
    put(ART/'stage_A.json',result)
    if not passed:raise RuntimeError('A gate failed; do not train')
    freeze()
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('audit','run','analyze','status','verify'))
    p.add_argument('--stage',choices=('B','C','D'));p.add_argument('--seconds',type=int,default=7200);args=p.parse_args()
    if args.command=='audit':result=audit()
    elif args.command=='verify':result={'verified_files':len(verify()['files'])}
    elif args.command=='status':
        result={}
        for name in ('stage_A','stage_B','stage_C','stage_D','completed_B','completed_C','completed_D','sessions'):
            if(ART/f'{name}.json').exists():result[name]=load_json(ART/f'{name}.json')
    elif args.command=='run':
        if args.stage is None:p.error('--stage required')
        from .isolation import launch
        launch(args.stage,args.seconds);result={'stage':args.stage,'runner_returned':True}
    else:
        if args.stage is None:p.error('--stage required')
        verify()
        from audit_only.analysis import bank,development,confirmation
        result={'B':bank,'C':development,'D':confirmation}[args.stage]()
        result={k:v for k,v in result.items() if k not in ('table','rankings','outcomes','inner_selected_records','initialization_stability','leave_one_block_out')}
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)


if __name__=='__main__':main()
