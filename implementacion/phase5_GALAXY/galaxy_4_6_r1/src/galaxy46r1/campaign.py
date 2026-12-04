import argparse
import json
import os
import subprocess
import sys
from .common import ROOT, TECH, ART, put, freeze


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['technical', 'freeze', 'run', 'audit'])
    args = p.parse_args()
    if args.stage == 'technical':
        run = subprocess.run([sys.executable, '-m', 'pytest', 'tests', '-q', '-p', 'no:cacheprovider'],
                             text=True, capture_output=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
        print(run.stdout); print(run.stderr)
        if run.returncode:
            raise RuntimeError('technical tests failed')
        put(TECH/'tests_b.json', {'passed': True, 'output': run.stdout})
        from .technical import benchmark
        from .isolation import audit
        # Technical records are immutable and may already have been generated.
        if not (TECH/'benchmark.json').exists():
            print(benchmark())
        if not (TECH/'isolation.json').exists():
            print(audit())
    elif args.stage == 'freeze':
        files = list((ROOT/'src').rglob('*.py')) + list((ROOT/'tests').rglob('*.py'))
        files += [ROOT/n for n in ('PLAN.md', 'PROTOCOL_A.md', 'PROTOCOL_B.md', 'env.sh', 'run.sh')]
        files += [TECH/n for n in ('tests_a.json', 'tests_b.json', 'isolation.json', 'benchmark.json')]
        files += [ART/'implant_eligibility.json', ART/'freeze_A.json']
        r = freeze('B', files); print(json.dumps({'frozen_files': len(r['files'])}))
    elif args.stage == 'run':
        from .isolation import launch
        launch()
    else:
        from .audit_results import analyze
        r = analyze()
        print(json.dumps({k: v for k, v in r.items() if k not in ('means', 'memories', 'rows')}))


if __name__ == '__main__':
    main()
