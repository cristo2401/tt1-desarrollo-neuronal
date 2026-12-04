"""Allowlist mounts shared by isolation audit and actual scientific executions."""
import os
from pathlib import Path
import subprocess
import sys

from .common import ROOT,ART,GALAXY,put


def command(arguments):
    # Determine the closure in a clean interpreter, not from incidental auditor imports.
    import json
    probe="""
import json,sys
from pathlib import Path
from galaxy4r1 import worker
from galaxy4r1.common import GALAXY
paths=set()
for m in tuple(sys.modules.values()):
    name=getattr(m,'__file__',None)
    if name:
        p=Path(name)
        if str(p).startswith(str(GALAXY)) and p.suffix=='.py' and p.is_file():paths.add(str(p))
print(json.dumps(sorted(paths)))
"""
    found=subprocess.run([sys.executable,'-c',probe],text=True,capture_output=True,check=True)
    sources={Path(p) for p in json.loads(found.stdout)}
    if any('/audit_only/' in str(p) or '/tests/' in str(p) for p in sources):raise RuntimeError('sealed dependency in scientific import closure')
    sources.update((ROOT/'src').rglob('*.py'))
    cmd=['bwrap','--unshare-net','--die-with-parent','--new-session','--cap-drop','ALL',
         '--ro-bind','/usr','/usr','--ro-bind','/lib','/lib','--ro-bind','/lib64','/lib64',
         '--ro-bind','/etc/ld.so.cache','/etc/ld.so.cache','--proc','/proc','--dev-bind','/dev','/dev',
         '--tmpfs','/tmp','--ro-bind',sys.prefix,sys.prefix]
    wheel=next(p for p in os.environ['PYTHONPATH'].split(':') if p.endswith('.whl'))
    cmd+=['--ro-bind',wheel,wheel]
    for p in sorted(sources):cmd+=['--ro-bind',str(p),str(p)]
    ART.mkdir(parents=True,exist_ok=True)
    cmd+=['--bind',str(ART),str(ART),'--chdir',str(ROOT),
          '--setenv','PYTHONNOUSERSITE','1','--setenv','PYTHONDONTWRITEBYTECODE','1',
          '--setenv','GALAXY4_R1_ISOLATED','1','--setenv','PYTHONPATH',os.environ['PYTHONPATH'],
          sys.executable,*arguments]
    return cmd


def audit():
    paths=[ROOT/'audit_only',ROOT/'tests',ROOT/'technical_artifacts',ROOT/'auditor_artifacts',
           GALAXY/'galaxy_1_sealed',GALAXY/'galaxy_4/artifacts',GALAXY/'galaxy_2/artifacts']
    source="""
import importlib.util,json,pathlib
from galaxy4r1 import worker
from neurodev_galaxy2.r2_api import CORE_WHEEL_ACTIVE
for p in PATHS: assert not pathlib.Path(p).exists(),p
assert importlib.util.find_spec('audit_only') is None
assert importlib.util.find_spec('neurodev_galaxy1') is None
assert CORE_WHEEL_ACTIVE
from galaxy4r1.common import ART
assert ART.is_dir()
print(json.dumps({'core_wheel':True,'forbidden_paths_visible':False,'sealed_import_visible':False,'worker_imported':True}))
""".replace('PATHS',repr([str(p) for p in paths]))
    cmd=command(['-c',source]);r=subprocess.run(cmd,text=True,capture_output=True)
    if r.returncode:raise RuntimeError(f'isolation failed: {r.stdout}\n{r.stderr}')
    import json
    observed=json.loads(r.stdout)
    return put(ART/'isolation.json',{'observed':observed,'forbidden_paths':[str(p) for p in paths],
               'network_unshared':True,'workspace_mounted':False,'mount_command':cmd[:-2],
               'same_launcher_required_for_science':True,'gate':{'passed':True}})


def launch(stage,seconds):
    from .common import verify,require
    verify();require('A')
    if stage=='C':require('B')
    if stage=='D':require('C')
    if stage not in ('B','C','D'):raise ValueError('stage')
    subprocess.run(command(['-m','galaxy4r1.worker',stage,'--seconds',str(seconds)]),check=True)
