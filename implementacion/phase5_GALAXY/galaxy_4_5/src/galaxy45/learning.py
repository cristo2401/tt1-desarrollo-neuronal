import copy
import time
import numpy as np
import torch
from torch import nn
from neurodev_galaxy2.durability import load_json,load_checkpoint,save_checkpoint
from galaxy4dna.learning import load_policy
from galaxy4dna.construction import action_features
from .common import ART,SEEDS,KINDS,seed,settings,put,digest
from .construction import menu_for,features,admissible
from .experiment import metric,response,result


def inherited_choice(parent,policy_seed,kind='SUP_EQUAL',*,sample=False,fixed=False):
    actions=menu_for(parent)['actions'];ids=admissible(actions,fixed)
    model=load_policy('B',policy_seed,kind)
    a=torch.tensor([action_features(actions[i]) for i in ids],dtype=torch.float32)
    c=torch.tensor(parent['context']).expand(len(ids),-1)
    with torch.no_grad():scores=model(a,c)
    if not sample:i=int(scores.argmax());prob=1.
    else:
        p=.8*torch.softmax(scores/.2,0)+.2/len(ids)
        rng=torch.Generator().manual_seed(seed('independent',parent['query']['id'],policy_seed,fixed))
        i=int(torch.multinomial(p,1,generator=rng));prob=float(p[i])
    return actions[ids[i]],prob


class Refiner(nn.Module):
    def __init__(self,initialization):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(initialization)
            self.net=nn.Sequential(nn.Linear(208,64),nn.Tanh(),nn.Linear(64,32),nn.Tanh(),nn.Linear(32,1))
    def forward(self,x):return self.net(x).squeeze(-1)


def model_path(kind,s):return ART/'models'/kind/str(s)/'checkpoint.json'


def load_model(kind,s,device='cpu'):
    saved=load_checkpoint(model_path(kind,s),device=torch.device(device))
    model=Refiner(0).to(device);model.load_state_dict(saved['model']);return model


def fit_model(kind,s,rows,device,check_stop,*,initial=None):
    # Identical trainable parameter counts and seeds across encoding/feedback ablations.
    model=Refiner(seed('refiner_init',s)).to(device) if initial is None else copy.deepcopy(initial).to(device)
    x=torch.tensor([r['features'] for r in rows],dtype=torch.float32,device=device)
    y=torch.tensor([10*r['target'] for r in rows],dtype=torch.float32,device=device)
    identity={'kind':kind,'seed':s,'data':digest(rows),'steps':settings()['fit_steps'],'device':device}
    opt=torch.optim.AdamW(model.parameters(),lr=settings()['policy_lr'],weight_decay=settings()['policy_weight_decay'],foreach=False)
    path=model_path(kind,s);startstep=0;elapsed=0.
    if path.exists():
        saved=load_checkpoint(path,device=torch.device(device))
        if saved['identity']!=identity:raise ValueError('refiner checkpoint identity')
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);startstep=saved['step'];elapsed=saved['seconds']
    start=time.perf_counter()
    for step in range(startstep+1,settings()['fit_steps']+1):
        opt.zero_grad(set_to_none=True);loss=(model(x)-y).square().mean()
        if not torch.isfinite(loss):raise FloatingPointError('refiner loss')
        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True);opt.step()
        if step%25==0 or step==settings()['fit_steps']:
            save_checkpoint(path,{'model':model.state_dict(),'optimizer':opt.state_dict(),'step':step,'identity':identity,
                'seconds':elapsed+time.perf_counter()-start,'training_mse':float(loss.detach()),'rng':torch.get_rng_state()})
            check_stop()
    return model


def training_rows(kind):
    h=load_json(ART/'horizon.json')['chosen'];rows=[]
    corpus=load_json(ART/'corpus.json')['episodes']
    for episode in corpus:
        p=load_json(ART/'parents'/episode['context']/'result.json');q=p['query'];first=episode['first'];noop=menu_for(p)['actions'][0]
        obs=response(result(q,first,'probe',256),result(q,noop,'probe',256),h,first)
        ref=metric(result(q,first,'final',256),256)
        for second in episode['seconds']:
            target=metric(result(q,second,'final',256),256)-ref
            rows.append({'features':features(p,first,second,obs,kind),'target':target,
                         'context':q['id'],'episode':episode['id'],'action':second['id']})
    return rows


def scored_candidates(parent,first,obs,kind,s,device='cpu',fixed=False):
    menu=menu_for(parent,first)['actions'];ids=admissible(menu,fixed)
    encoding='FULL' if kind in ('FULL_RL','FULL_EQUAL') else kind
    x=torch.tensor([features(parent,first,menu[i],obs,encoding) for i in ids],dtype=torch.float32,device=device)
    model=load_model(kind,s,device)
    with torch.no_grad():scores=model(x)
    i=int(scores.argmax())
    return menu[ids[i]],float(scores[i])/10


def ranks(x):
    x=np.asarray(x);out=np.zeros(len(x));order=np.argsort(x,kind='stable');j=0
    while j<len(x):
        k=j+1
        while k<len(x) and x[order[k]]==x[order[j]]:k+=1
        out[order[j:k]]=(j+k-1)/2;j=k
    return out


def choose_horizon():
    path=ART/'horizon.json'
    if path.exists():return load_json(path)
    episodes=load_json(ART/'corpus.json')['episodes'];groups={}
    for e in episodes:
        g=groups.setdefault(e['context'],{})
        for a in [e['first']]+e['seconds']:g[a['id']]=a
    rows=[]
    for h in (64,128,256):
        corrs=[];regrets=[]
        for context,actions in groups.items():
            p=load_json(ART/'parents'/context/'result.json');q=p['query']
            early=np.array([metric(result(q,a,'probe',256),h) for a in actions.values()])
            late=np.array([metric(result(q,a,'final',256),256) for a in actions.values()])
            x,y=ranks(early),ranks(late)
            corrs.append(0. if min(x.std(),y.std())==0 else float(np.corrcoef(x,y)[0,1]))
            regrets.append(float(late.max()-late[int(early.argmax())]))
        rows.append({'horizon':h,'mean_within_block_spearman':float(np.mean(corrs)),
                     'mean_selection_regret_pp':100*float(np.mean(regrets)), 'blocks':len(groups)})
    eligible=[r['horizon'] for r in rows if r['mean_within_block_spearman']>=.3 and r['mean_selection_regret_pp']<=1.]
    chosen=min(eligible) if eligible else 256
    return put(path,{'chosen':chosen,'measurements':rows,'selected_from':'training only',
        'rule':'smallest horizon rho>=0.3 and regret<=1pp, else 256','no_eligible_fallback':not bool(eligible)})
