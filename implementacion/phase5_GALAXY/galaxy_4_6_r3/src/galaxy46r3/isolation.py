import json
import os
import subprocess
import sys
from pathlib import Path
from .common import ROOT, ART, TECH, put, verify


def command(args):
    code = """
import json,sys
from pathlib import Path
from galaxy46r3 import worker, selection, features, spatial, learning, factory
base=Path.cwd().parent
print(json.dumps(sorted({str(Path(m.__file__)) for m in tuple(sys.modules.values())
 if getattr(m,'__file__',None) and str(m.__file__).startswith(str(base))
 and str(m.__file__).endswith('.py') and Path(m.__file__).is_file()})))
"""
    found = subprocess.run([sys.executable, '-c', code], cwd=ROOT, text=True, capture_output=True, check=True)
    sources = {Path(p) for p in json.loads(found.stdout)}
    if any('/audit_only/' in str(p) or '/tests/' in str(p) or
           p.name.startswith('audit') or p.name in ('diagnostics.py', 'technical.py') for p in sources):
        raise RuntimeError('forbidden scientific import')
    cmd = ['bwrap', '--unshare-net', '--die-with-parent', '--new-session', '--cap-drop', 'ALL',
           '--ro-bind', '/usr', '/usr', '--ro-bind', '/lib', '/lib', '--ro-bind', '/lib64', '/lib64',
           '--ro-bind', '/etc/ld.so.cache', '/etc/ld.so.cache', '--proc', '/proc',
           '--dev-bind', '/dev', '/dev', '--tmpfs', '/tmp', '--ro-bind', sys.prefix, sys.prefix]
    wheel = next(p for p in os.environ['PYTHONPATH'].split(':') if p.endswith('.whl'))
    for p in sorted(sources | {Path(wheel)}):
        cmd += ['--ro-bind', str(p), str(p)]
    from .learning import OLD, verify_legacy
    model_paths = [Path(p) for p in verify_legacy()['files']] + [OLD/'model_seal.json']
    for p in model_paths:
        cmd += ['--ro-bind', str(p), str(p)]
    ART.mkdir(parents=True, exist_ok=True)
    if (TECH/'benchmark.json').exists():
        cmd += ['--ro-bind', str(TECH/'benchmark.json'), str(TECH/'benchmark.json')]
    cmd += ['--bind', str(ART), str(ART), '--chdir', str(ROOT), '--setenv', 'GALAXY46R3_ISOLATED', '1',
            '--setenv', 'PYTHONDONTWRITEBYTECODE', '1', '--setenv', 'PYTHONNOUSERSITE', '1',
            '--setenv', 'PYTHONPATH', os.environ['PYTHONPATH'], sys.executable, *args]
    return cmd


def audit():
    forbidden = [ROOT/'auditor_artifacts', ROOT/'tests', ROOT/'src/galaxy46r3/audit_controls.py',
                 ROOT/'src/galaxy46r3/audit_results.py', ROOT.parent/'galaxy_4_6_r2/artifacts', ROOT.parent/'galaxy_4_6/artifacts', ROOT.parent/'galaxy_4_6_r1/auditor_artifacts',
                 ROOT.parent/'galaxy_4_6_r1/artifacts/arms', ROOT.parent/'galaxy_4_6_r1/src/galaxy46r1/audit_results.py',
                 ROOT.parent/'galaxy_4_6/auditor_artifacts', ROOT.parent/'galaxy_4_6/src/galaxy46/diagnostics.py',
                 ROOT.parent/'galaxy_4_5/artifacts', ROOT.parent/'galaxy_2/artifacts', ROOT.parent/'galaxy_1_sealed']
    code = """
import pathlib,json,importlib.util
from galaxy46r3 import worker
from neurodev_galaxy2.r2_api import CORE_WHEEL_ACTIVE
assert CORE_WHEEL_ACTIVE
assert importlib.util.find_spec('neurodev_galaxy1') is None
for p in PATHS:assert not pathlib.Path(p).exists(),p
print(json.dumps({'passed':True,'core_only':True,'network_unshared':True}))
""".replace('PATHS', repr([str(p) for p in forbidden]))
    r = subprocess.run(command(['-c', code]), text=True, capture_output=True, check=True)
    return put(TECH/'isolation.json', {**json.loads(r.stdout), 'forbidden_paths': [str(p) for p in forbidden]})


def launch():
    verify()
    subprocess.run(command(['-m', 'galaxy46r3.worker']), check=True)
