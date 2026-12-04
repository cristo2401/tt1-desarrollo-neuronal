import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from neurodev_galaxy2.provenance import file_sha256
from .common import ROOT, TECH, ART, OUT, put, freeze, verify

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['technical', 'freeze', 'run', 'audit', 'verify', 'validate', 'seal'])
    args = parser.parse_args()
    if args.stage == 'technical':
        r = subprocess.run([sys.executable, '-m', 'pytest', 'tests', '-q', '-p', 'no:cacheprovider'],
            text=True, capture_output=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
        print(r.stdout); print(r.stderr)
        if r.returncode: raise RuntimeError('technical tests failed')
        put(TECH/'tests.json', {'passed': True, 'output': r.stdout})
        from .technical import benchmark
        from .isolation import audit
        if not (TECH/'benchmark.json').exists(): print(benchmark())
        if not (TECH/'isolation.json').exists(): print(audit())
    elif args.stage == 'freeze':
        from .learning import verify_legacy, OLD
        files = list((ROOT/'src').rglob('*.py'))+list((ROOT/'tests').rglob('*.py'))
        files += [ROOT/n for n in ('PLAN.md', 'PROTOCOL.md', 'env.sh', 'run.sh')]
        files += [TECH/n for n in ('tests.json', 'isolation.json', 'benchmark.json', 'regression.md')]
        files += [Path(p) for p in verify_legacy()['files']]+[OLD/'model_seal.json']
        print({'frozen_files': len(freeze(files)['files'])})
    elif args.stage == 'run':
        from .isolation import launch
        launch()
    elif args.stage == 'audit':
        from .audit_results import analyze
        r = analyze(); print(json.dumps({k: r[k] for k in ('primary_passed', 'primary', 'accounting', 'failures')}))
    elif args.stage == 'validate':
        from .validate_delivery import run
        print(run())
    elif args.stage == 'verify': print({'verified_files': len(verify()['files'])})
    else:
        verify()
        if not load_json(OUT/'validation.json')['passed']: raise ValueError('validation required')
        paths = sorted(p for p in ROOT.rglob('*') if p.is_file() and p.name not in ('delivery_manifest.json', 'delivery_check.json')
                       and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts)
        manifest = put(OUT/'delivery_manifest.json', {'files': {str(p): file_sha256(p) for p in paths},
            'bytes': sum(p.stat().st_size for p in paths)})
        for p, h in manifest['files'].items():
            if file_sha256(Path(p)) != h: raise ValueError('delivery changed: '+p)
        print(put(OUT/'delivery_check.json', {'passed': True, 'files': len(paths), 'bytes': manifest['bytes']}))

from neurodev_galaxy2.durability import load_json
if __name__ == '__main__': main()
