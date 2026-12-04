import argparse
import json
from neurodev_galaxy2.durability import load_json
from .common import ART,freeze,verify


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['benchmark','isolation','freeze','verify','run','calibrate','analyze','audit','history','status'])
    p.add_argument('--stage',choices=['train','development','adapt','calibration','evaluation']);a=p.parse_args()
    if a.command=='benchmark':
        from .technical import benchmark
        r=benchmark()
    elif a.command=='isolation':
        from .isolation import audit
        r=audit()
    elif a.command=='freeze':
        r=freeze();r={'files':len(r['files']),'created_unix':r['created_unix']}
    elif a.command=='verify':r={'files_verified':len(verify()['files'])}
    elif a.command=='run':
        if not a.stage:p.error('--stage required')
        from .isolation import launch
        launch(a.stage);r={'stage':a.stage,'sessions':load_json(ART/'sessions.json')}
    elif a.command=='calibrate':
        from .audit import calibrate
        r=calibrate()
    elif a.command=='analyze':
        from .audit import analyze
        r=analyze();r={k:r[k] for k in ('primary','primary_favorable','feedback_attribution_supported','coverage','summaries_percent','calibration_test')}
    elif a.command=='audit':
        from .audit import final_audit
        r=final_audit()
    elif a.command=='history':
        from .audit import history_integrity
        r=history_integrity()
    else:r={'sealed':(ART/'freeze.json').exists(),'models_sealed':(ART/'final_model_seal.json').exists(),
        'complete_evaluation':(ART/'complete_evaluation.json').exists(),
        'sessions':load_json(ART/'sessions.json') if (ART/'sessions.json').exists() else None}
    print(json.dumps(r,indent=2))


if __name__=='__main__':main()
