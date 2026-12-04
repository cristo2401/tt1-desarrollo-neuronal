import argparse
import json
from .common import ART,ROOT,freeze,verify,initialize_worker


def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['prepare','benchmark','freeze','pilot','development','verify','status'])
    p.add_argument('--seconds',type=int,default=7200)
    a=p.parse_args()
    if a.command=='prepare':
        from .catalog import prepare
        initialize_worker();value=prepare()
        value={'blocks':len(value['blocks'])}
    elif a.command=='benchmark':
        from .benchmark import benchmark
        value=benchmark()
    elif a.command=='freeze':
        # Delivery-only audits must not enlarge or replace the original freeze.
        if (ART/'bridge_freeze.json').exists():
            value=verify()
        else:
            value=freeze('bridge',['common','runtime','programs','catalog','experiment','factory','analysis','execution','benchmark'],
                         [ART/'catalog.json',ART/'hardware_benchmark.json',*list((ROOT/'tests').glob('*.py'))])
        value={'files':len(value['files'])}
    elif a.command in ('pilot','development'):
        from .execution import bridge
        value=bridge(a.command,a.seconds)
        value={k:v for k,v in value.items() if k not in ('decisions','method_candidates')}
    elif a.command=='verify':
        value={'files':len(verify()['files']),'passed':True}
    else:
        from neurodev_galaxy2.durability import load_json
        value={name:load_json(ART/f'{name}.json') for name in ('pilot_analysis','development_analysis','sessions') if (ART/f'{name}.json').exists()}
        for name in ('pilot_analysis','development_analysis'):
            if name in value:
                value[name]={k:v for k,v in value[name].items() if k not in ('decisions','method_candidates')}
    print(json.dumps(value,indent=2,allow_nan=False))


if __name__=='__main__':main()
