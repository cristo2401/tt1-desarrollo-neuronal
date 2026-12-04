import argparse
import json
from .common import ROOT, TECH, freeze


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['freeze-a', 'implant'])
    args = p.parse_args()
    if args.stage == 'freeze-a':
        files = list((ROOT/'src').rglob('*.py')) + list((ROOT/'tests').rglob('*.py'))
        files += [ROOT/n for n in ('PLAN.md', 'PROTOCOL_A.md', 'env.sh', 'run.sh')]
        files += [TECH/'tests_a.json']
        r = freeze('A', files)
        print(json.dumps({'frozen_files': len(r['files'])}))
    else:
        from .audit_implant import run
        r = run()
        print(json.dumps({'gates': r['gates'], 'seconds': r['session_seconds']}))


if __name__ == '__main__':
    main()
