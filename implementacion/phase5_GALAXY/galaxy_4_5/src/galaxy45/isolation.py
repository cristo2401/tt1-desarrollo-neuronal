import json
import os
import subprocess
import sys
from pathlib import Path
from .common import ROOT,ART,TECH,OLD,put,verify,inherited_policy_files


def command(arguments):
    probe="""
import json,sys
from pathlib import Path
from galaxy45 import worker
base=Path.cwd().parent
paths=set()
for m in tuple(sys.modules.values()):
 f=getattr(m,'__file__',None)
 if f:
  p=Path(f)
  if str(p).startswith(str(base)) and p.suffix=='.py' and p.is_file():paths.add(str(p))
print(json.dumps(sorted(paths)))
"""
    found=subprocess.run([sys.executable,'-c',probe],text=True,capture_output=True,check=True,cwd=ROOT)
    sources={Path(p) for p in json.loads(found.stdout)}
    if any('/tests/' in str(p) or '/audit_only/' in str(p) or p.name in ('audit.py','technical.py') for p in sources):raise RuntimeError('forbidden scientific import')
    cmd=['bwrap','--unshare-net','--die-with-parent','--new-session','--cap-drop','ALL',
        '--ro-bind','/usr','/usr','--ro-bind','/lib','/lib','--ro-bind','/lib64','/lib64',
        '--ro-bind','/etc/ld.so.cache','/etc/ld.so.cache','--proc','/proc','--dev-bind','/dev','/dev',
        '--tmpfs','/tmp','--ro-bind',sys.prefix,sys.prefix]
    wheel=next(p for p in os.environ['PYTHONPATH'].split(':') if p.endswith('.whl'));cmd+=['--ro-bind',wheel,wheel]
    for p in sorted(sources|set(inherited_policy_files())):cmd+=['--ro-bind',str(p),str(p)]
    ART.mkdir(parents=True,exist_ok=True)
    if (TECH/'benchmark.json').exists():cmd+=['--ro-bind',str(TECH/'benchmark.json'),str(TECH/'benchmark.json')]
    cmd+=['--bind',str(ART),str(ART),'--chdir',str(ROOT),'--setenv','GALAXY45_ISOLATED','1',
        '--setenv','PYTHONDONTWRITEBYTECODE','1','--setenv','PYTHONNOUSERSITE','1',
        '--setenv','PYTHONPATH',os.environ['PYTHONPATH'],sys.executable,*arguments]
    return cmd


def audit():
    forbidden=[ROOT/'tests',ROOT/'auditor_artifacts',ROOT/'src/galaxy45/audit.py',ROOT/'src/galaxy45/technical.py',
        ROOT.parent/'galaxy_1_sealed',OLD/'artifacts/arms',OLD/'artifacts/parents',OLD/'auditor_artifacts',
        ROOT.parent/'galaxy_4/revisions/r1/artifacts',ROOT.parent/'galaxy_2/artifacts']
    code="""
import json,pathlib,importlib.util
from galaxy45 import worker
from galaxy45.common import inherited_policy_files
from galaxy4dna.learning import load_policy
from neurodev_galaxy2.r2_api import CORE_WHEEL_ACTIVE
assert CORE_WHEEL_ACTIVE
for p in PATHS:assert not pathlib.Path(p).exists(),p
assert importlib.util.find_spec('neurodev_galaxy1') is None
for s in (4501,4502,4503):
 for k in ('SUP_EQUAL','GLOBAL','RL'):load_policy('B',s,k)
print(json.dumps({'passed':True,'core_only':True,'inherited_weight_files':len(inherited_policy_files()),'forbidden_visible':False}))
""".replace('PATHS',repr([str(p) for p in forbidden]))
    r=subprocess.run(command(['-c',code]),text=True,capture_output=True,check=True)
    return put(TECH/'isolation.json',{**json.loads(r.stdout),'forbidden_paths':[str(p) for p in forbidden],
        'network_unshared':True,'whole_workspace_mounted':False})


def launch(stage):
    verify();subprocess.run(command(['-m','galaxy45.worker',stage]),check=True)
