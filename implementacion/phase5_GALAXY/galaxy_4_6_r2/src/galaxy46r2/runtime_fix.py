"""Additive mount correction. Original scientific freeze remains unchanged."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256
from .common import ROOT, ART, TECH, put, verify
from .isolation import command


def fixed_command(args):
    cmd = command(args)
    spatial = ROOT/'src/galaxy46r2/spatial.py'
    index = cmd.index('--chdir')
    return cmd[:index]+['--ro-bind', str(spatial), str(spatial)]+cmd[index:]


def smoke():
    code = '''
import json
from pathlib import Path
from galaxy46r2 import factory
from galaxy46r2.common import initialize
from galaxy46r2.data import fresh_root
from galaxy46r2.spatial import descriptor,indices
initialize()
factory.ART=Path('/tmp/technical_mount_test')
q={'id':'R2_TECHNICAL_MOUNT_ONLY','split':'technical','layout':'GRID','mechanism':'GRID_MULTISCALE'}
p={'query':q,'source':fresh_root(q,'Q'),'parent_hash':'technical_only'}
b=factory.pool(p)
assert len(b['bank'])==512
assert len(b['SPATIAL'])==len(b['CONTEXT'])==8
assert not Path(FORBIDDEN).exists()
print(json.dumps({'passed':True,'bank':len(b['bank']),'factories':['CONTEXT','SPATIAL'], 'scientific_data_used':False,'temporary_bank_only':True}))
'''.replace('FORBIDDEN', repr(str(ROOT/'src/galaxy46r2/audit_controls.py')))
    r = subprocess.run(fixed_command(['-c', code]), text=True, capture_output=True, check=True)
    return json.loads(r.stdout)


def verify_fix():
    verify('R2'); r = load_json(ART/'freeze_runtime_fix.json')
    if file_sha256(ART/'freeze_R2.json') != r['original_freeze_sha256']:
        raise ValueError('original freeze changed')
    for p, h in r['files'].items():
        if file_sha256(Path(p)) != h:
            raise ValueError('runtime correction changed: '+p)
    return r


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['technical', 'seal', 'run', 'verify'])
    a = parser.parse_args()
    if a.stage == 'technical':
        print(put(TECH/'runtime_fix_smoke.json', smoke()))
    elif a.stage == 'seal':
        verify('R2')
        files = [Path(__file__), ROOT/'resume.sh', ROOT/'RUNTIME_DEVIATION.md', TECH/'runtime_fix_smoke.json',
                 ROOT/'tests/test_isolation_fix.py']
        print(put(ART/'freeze_runtime_fix.json', {'files': {str(p): file_sha256(p) for p in files},
            'original_freeze_sha256': file_sha256(ART/'freeze_R2.json'), 'created_unix': time.time(),
            'scientific_rules_changed': False, 'reason': 'lazy spatial import omitted from minimal mount closure'}))
    elif a.stage == 'verify':
        print({'verified_correction_files': len(verify_fix()['files'])})
    else:
        verify_fix()
        subprocess.run(fixed_command(['-m', 'galaxy46r2.worker']), check=True)


if __name__ == '__main__':
    main()
