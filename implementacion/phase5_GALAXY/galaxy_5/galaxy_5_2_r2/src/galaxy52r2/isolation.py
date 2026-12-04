import json,os,subprocess,sys,time
from pathlib import Path
from .common import ROOT,BASE,ART,OUT,TECH,put,settings,verify,file_sha256

def sources():
    code='''
import json,sys
from pathlib import Path
from galaxy52r2 import worker
base=Path.cwd().parent.parent
print(json.dumps(sorted({str(Path(m.__file__)) for m in tuple(sys.modules.values())
 if getattr(m,'__file__',None) and str(m.__file__).startswith(str(base))
 and str(m.__file__).endswith('.py') and Path(m.__file__).is_file()})))
'''
    r=subprocess.run([sys.executable,'-c',code],cwd=ROOT,text=True,capture_output=True,check=True)
    result={Path(p) for p in json.loads(r.stdout)}
    assert not any('/tests/' in str(p) or '/audit_only/' in str(p) or p.name.startswith('audit') for p in result)
    return result

def command(args):
    cmd=['bwrap','--unshare-net','--die-with-parent','--new-session','--cap-drop','ALL',
         '--ro-bind','/usr','/usr','--ro-bind','/lib','/lib','--ro-bind','/lib64','/lib64',
         '--ro-bind','/etc/ld.so.cache','/etc/ld.so.cache','--proc','/proc','--dev-bind','/dev','/dev',
         '--tmpfs','/tmp','--ro-bind',sys.prefix,sys.prefix]
    wheel=Path(next(p for p in os.environ['PYTHONPATH'].split(':') if p.endswith('.whl')))
    for p in sorted(sources()|{wheel}):cmd+=['--ro-bind',str(p),str(p)]
    ART.mkdir(parents=True,exist_ok=True)
    return cmd+['--bind',str(ART),str(ART),'--chdir',str(ROOT),
                '--setenv','GALAXY52R2_ISOLATED','1','--setenv','PYTHONDONTWRITEBYTECODE','1',
                '--setenv','PYTHONNOUSERSITE','1','--setenv','CUDA_VISIBLE_DEVICES','',
                '--setenv','PYTHONPATH',os.environ['PYTHONPATH'],sys.executable,*args]

def audit():
    forbidden=[ROOT.parent/f'galaxy_5_{i}/artifacts' for i in (0,1,2)]
    forbidden += [BASE/'galaxy_1_sealed',ROOT/'tests',OUT,ROOT/'src/galaxy52r2/auditor.py']
    code='''
import json,pathlib,importlib.util
from galaxy52r2 import worker
from neurodev_galaxy2.r2_api import CORE_WHEEL_ACTIVE
assert CORE_WHEEL_ACTIVE
assert importlib.util.find_spec('neurodev_galaxy1') is None
for p in PATHS: assert not pathlib.Path(p).exists(),p
print(json.dumps({'passed':True,'core_only':True,'network_unshared':True}))
'''.replace('PATHS',repr([str(p) for p in forbidden]))
    r=subprocess.run(command(['-c',code]),text=True,capture_output=True,check=True)
    return put(TECH/'isolation.json',{**json.loads(r.stdout),'forbidden':[str(p) for p in forbidden]})

def freeze():
    files=sources()|set((ROOT/'src').rglob('*.py'))|{ROOT/'PLAN.md',ROOT/'PROTOCOL.md',ROOT/'env.sh'}
    files.add(Path(next(p for p in os.environ['PYTHONPATH'].split(':') if p.endswith('.whl'))))
    return put(ART/'freeze.json',dict(settings=settings(),created_unix=time.time(),device='cpu',
                                     files={str(p):file_sha256(p) for p in sorted(files)}))

def seal_learned():
    verify();assert (ART/'learned/final.json').exists()
    files=[p for p in ART.rglob('*') if p.is_file() and p.name!='.worker.lock']
    return put(ART/'learned_seal.json',dict(created_unix=time.time(),files={str(p):file_sha256(p) for p in sorted(files)}))

def seal_decisions():
    verify();assert (ART/'complete_EVAL.json').exists()
    files=[p for p in ART.rglob('*') if p.is_file() and p.name!='.worker.lock']
    return put(OUT/'decision_seal.json',dict(created_unix=time.time(),files={str(p):file_sha256(p) for p in sorted(files)}))

if __name__=='__main__':
    a=sys.argv[1]
    if a=='audit':print(audit())
    elif a=='freeze':print({k:v for k,v in freeze().items() if k!='files'})
    elif a=='learned_seal':print({k:v for k,v in seal_learned().items() if k!='files'})
    elif a=='decision_seal':print({k:v for k,v in seal_decisions().items() if k!='files'})
    elif a=='run':
        verify();subprocess.run(command(['-m','galaxy52r2.worker',sys.argv[2]]),check=True)
    else:raise ValueError(a)
