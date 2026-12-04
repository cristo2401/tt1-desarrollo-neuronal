import argparse
import json
from .common import ART,freeze,verify

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['benchmark','isolation','freeze','verify','run','diagnostic','analyze','audit'])
    p.add_argument('--stage',choices=['train','fit','evaluation','replication']);a=p.parse_args()
    if a.command=='benchmark':
        from .technical import benchmark
        r=benchmark()
    elif a.command=='isolation':
        from .isolation import audit
        r=audit()
    elif a.command=='freeze':r={'frozen_files':len(freeze()['files'])}
    elif a.command=='verify':r={'verified_files':len(verify()['files'])}
    elif a.command=='run':
        if not a.stage:p.error('--stage required')
        from .isolation import launch
        launch(a.stage);r={'complete':a.stage}
    elif a.command=='diagnostic':
        from .diagnostics import run
        r=run();r={'diagnostic_fits':len(r['rows']),'seconds':r['session_seconds']}
    elif a.command=='analyze':
        from .audit import analyze
        r=analyze();r={'primary':r['primary'],'passed':r['primary_passed'],'means':r['means']}
    else:
        from .audit import final_audit
        r=final_audit()
    print(json.dumps(r,indent=2))

if __name__=='__main__':main()
