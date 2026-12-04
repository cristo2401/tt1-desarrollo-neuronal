import json
import os
import subprocess
import sys
from pathlib import Path
from .common import ROOT, ART, TECH, put, verify


def command(arguments):
    probe = """
import json,sys
from pathlib import Path
from galaxy4dna import worker
base=Path.cwd().parent.parent
paths=set()
for m in tuple(sys.modules.values()):
    f=getattr(m,'__file__',None)
    if f:
        p=Path(f)
        if str(p).startswith(str(base)) and p.suffix=='.py' and p.is_file():paths.add(str(p))
print(json.dumps(sorted(paths)))
"""
    found = subprocess.run([sys.executable, '-c', probe], text=True, capture_output=True, check=True, cwd=ROOT)
    sources = {Path(p) for p in json.loads(found.stdout)}
    if any('/audit_only/' in str(p) or '/tests/' in str(p) or p.name in ('audit.py', 'technical.py') for p in sources):
        raise RuntimeError('forbidden scientific dependency')
    cmd = ['bwrap', '--unshare-net', '--die-with-parent', '--new-session', '--cap-drop', 'ALL',
           '--ro-bind', '/usr', '/usr', '--ro-bind', '/lib', '/lib', '--ro-bind', '/lib64', '/lib64',
           '--ro-bind', '/etc/ld.so.cache', '/etc/ld.so.cache', '--proc', '/proc', '--dev-bind', '/dev', '/dev',
           '--tmpfs', '/tmp', '--ro-bind', sys.prefix, sys.prefix]
    wheel = next(p for p in os.environ['PYTHONPATH'].split(':') if p.endswith('.whl'))
    cmd += ['--ro-bind', wheel, wheel]
    for p in sorted(sources):
        cmd += ['--ro-bind', str(p), str(p)]
    ART.mkdir(parents=True, exist_ok=True)
    benchmark = TECH / 'benchmark.json'
    if benchmark.exists():
        cmd += ['--ro-bind', str(benchmark), str(benchmark)]
    cmd += ['--bind', str(ART), str(ART), '--chdir', str(ROOT),
            '--setenv', 'GALAXY_DNA_ISOLATED', '1', '--setenv', 'PYTHONDONTWRITEBYTECODE', '1',
            '--setenv', 'PYTHONNOUSERSITE', '1', '--setenv', 'PYTHONPATH', os.environ['PYTHONPATH'],
            sys.executable, *arguments]
    return cmd


def audit():
    base = ROOT.parent.parent
    forbidden = [ROOT/'tests', ROOT/'auditor_artifacts', ROOT/'src/galaxy4dna/audit.py',
                 ROOT/'src/galaxy4dna/technical.py', base/'galaxy_1_sealed',
                 ROOT.parent/'artifacts', ROOT.parent/'revisions/r1/artifacts', base/'galaxy_2/artifacts']
    code = """
import json,pathlib,importlib.util
from galaxy4dna import worker
from neurodev_galaxy2.r2_api import CORE_WHEEL_ACTIVE
assert CORE_WHEEL_ACTIVE
for p in PATHS: assert not pathlib.Path(p).exists(),p
assert importlib.util.find_spec('neurodev_galaxy1') is None
print(json.dumps({'passed':True,'core_only':True,'forbidden_visible':False}))
""".replace('PATHS', repr([str(p) for p in forbidden]))
    r = subprocess.run(command(['-c', code]), text=True, capture_output=True, check=True)
    return put(TECH / 'isolation.json', {**json.loads(r.stdout), 'forbidden_paths': [str(p) for p in forbidden],
        'network_unshared': True, 'whole_workspace_mounted': False})


def launch(stage):
    verify()
    subprocess.run(command(['-m', 'galaxy4dna.worker', stage]), check=True)
