import argparse
import json
from .common import ART, freeze, verify
from neurodev_galaxy2.durability import load_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['benchmark','isolation','freeze','verify','run','analyze','audit','status'])
    p.add_argument('--stage',choices=['train','diagnostic','evaluation'])
    a=p.parse_args()
    if a.command=='benchmark':
        from .technical import benchmark
        result=benchmark()
    elif a.command=='isolation':
        from .isolation import audit
        result=audit()
    elif a.command=='freeze':
        result=freeze(); result={'files':len(result['files']),'created_unix':result['created_unix']}
    elif a.command=='verify':
        result={'files_verified':len(verify()['files'])}
    elif a.command=='run':
        if a.stage is None: p.error('--stage required')
        from .isolation import launch
        launch(a.stage); result={'stage':a.stage,'sessions':load_json(ART/'sessions.json')}
    elif a.command=='analyze':
        if a.stage not in ('diagnostic','evaluation'):p.error('diagnostic/evaluation required')
        from .audit import analyze
        result=analyze(a.stage); result={k:result[k] for k in ('split','primary','primary_favorable','coverage','summaries_percent')}
    elif a.command=='audit':
        from .audit import final_audit
        result=final_audit()
    else:
        result={'policy_sealed':(ART/'policy_seal.json').exists(),
                'diagnostic_complete':(ART/'complete_diagnostic.json').exists(),
                'evaluation_complete':(ART/'complete_evaluation.json').exists(),
                'sessions':load_json(ART/'sessions.json') if (ART/'sessions.json').exists() else None}
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
