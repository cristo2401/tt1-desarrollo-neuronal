import time
from pathlib import Path
import torch
from torch import nn
from neurodev_galaxy2.durability import load_json,load_checkpoint,save_checkpoint
from neurodev_galaxy2.provenance import file_sha256
from galaxy45.experiment import metric
from .common import ART,TECH,KINDS,SEEDS,settings,seed,digest,put
from .construction import features
from .experiment import result

class Predictor(nn.Module):
    def __init__(self,s):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed('predictor',s))
            self.net=nn.Sequential(nn.Linear(308,64),nn.Tanh(),nn.Linear(64,32),nn.Tanh(),nn.Linear(32,1))
    def forward(self,x):return self.net(x).squeeze(-1)

def model_path(kind,s):return ART/'models'/kind/str(s)/'checkpoint.json'

def rows(kind):
    data=[]
    for qid in load_json(ART/'parents_train.json')['qualified_ids']:
        p=load_json(ART/'parents'/qid/'result.json');q=p['query'];pool=load_json(ART/'pools'/(qid+'.json'))
        n=result(q,pool['NOOP'],'probe',256);baseline=metric(result(q,pool['NOOP'],'final',512),512)
        # Every physical candidate has one label, not duplicate weight for membership in two pools.
        actions={a['id']:a for a in [pool['NOOP']]+pool['LOCAL']+pool['DIVERSE']}
        for a in actions.values():
            data.append({'x':features(p,a,result(q,a,'probe',256),n,kind),
                'y':10*(metric(result(q,a,'final',512),512)-baseline),'context':qid,'action':a['id']})
    return data

def fit_models(check_stop):
    device=load_json(TECH/'benchmark.json')['selected'];records=[]
    for kind in KINDS:
        r=rows(kind);x=torch.tensor([v['x'] for v in r],device=device);y=torch.tensor([v['y'] for v in r],device=device)
        mean=x.mean(0);std=x.std(0).clamp_min(.001);x=(x-mean)/std
        for s in SEEDS:
            m=Predictor(s).to(device);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001,foreach=False)
            identity={'kind':kind,'seed':s,'rows':digest(r),'steps':600,'device':device}
            path=model_path(kind,s);start=0;elapsed=0.
            if path.exists():
                ck=load_checkpoint(path,device=torch.device(device))
                if ck['identity']!=identity:raise ValueError('model resume identity')
                m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);start=ck['step'];elapsed=ck['seconds']
            began=time.perf_counter()
            for step in range(start+1,601):
                opt.zero_grad(set_to_none=True);loss=(m(x)-y).square().mean()
                if not torch.isfinite(loss):raise FloatingPointError('predictor loss')
                loss.backward();nn.utils.clip_grad_norm_(m.parameters(),3.,error_if_nonfinite=True);opt.step()
                if step%25==0:
                    save_checkpoint(path,{'identity':identity,'model':m.state_dict(),'optimizer':opt.state_dict(),
                        'step':step,'mean':mean,'std':std,'seconds':elapsed+time.perf_counter()-began,
                        'training_mse':float(loss.detach()),'rng':torch.get_rng_state()});check_stop()
            records.append({'kind':kind,'seed':s,'rows':len(r),'parameters':sum(v.numel() for v in m.parameters())})
    files={}
    for k in KINDS:
        for s in SEEDS:
            p=model_path(k,s)
            for f in (p,p.parent/load_json(p)['blob']):files[str(f)]=file_sha256(f)
    return put(ART/'model_seal.json',{'files':files,'records':records,'evaluation_seen':False})

def verify_models():
    seal=load_json(ART/'model_seal.json')
    for p,h in seal['files'].items():
        if file_sha256(Path(p))!=h:raise ValueError('model changed after seal')
    return seal

def scores(parent,actions,kind,noop):
    q=parent['query'];n=result(q,noop,'probe',256)
    x=torch.tensor([features(parent,a,result(q,a,'probe',256),n,kind) for a in actions]);values=[]
    for s in SEEDS:
        ck=load_checkpoint(model_path(kind,s),device=torch.device('cpu'));m=Predictor(s);m.load_state_dict(ck['model'])
        with torch.no_grad():values.append(m((x-ck['mean'])/ck['std'])/10)
    return torch.stack(values).mean(0).tolist()
