"""Optional, development-gated bandit adaptation; no claim of long-horizon RL."""
import copy
import time
import torch
from torch import nn
from neurodev_galaxy2.durability import load_json,load_checkpoint,save_checkpoint
from .common import ART,settings,seed,put,digest
from .construction import menu_for,features
from .experiment import result,response,metric,arm_job,path_for
from .learning import load_model,model_path,training_rows,fit_model


def fit_reward(s,device,pool,check_stop):
    model=load_model('FULL',s,device);reference=copy.deepcopy(model)
    for p in reference.parameters():p.requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=settings()['rl_lr'],weight_decay=settings()['policy_weight_decay'],foreach=False)
    path=model_path('FULL_RL',s);episodes=load_json(ART/'corpus.json')['episodes'];h=load_json(ART/'horizon.json')['chosen']
    identity={'seed':s,'corpus':digest(episodes),'episodes':settings()['rl_episodes'],'horizon':h}
    done=0;history=[];elapsed=0.
    if path.exists():
        saved=load_checkpoint(path,device=torch.device(device))
        if saved['identity']!=identity:raise ValueError('RL resume identity')
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer'])
        done=saved['episodes'];history=saved['history'];elapsed=saved['seconds']
    start=time.perf_counter();batch=settings()['rl_batch'];tables={}
    def table(ix):
        if ix not in tables:
            e=episodes[ix];p=load_json(ART/'parents'/e['context']/'result.json');q=p['query'];first=e['first'];noop=menu_for(p)['actions'][0]
            obs=response(result(q,first,'probe',256),result(q,noop,'probe',256),h,first)
            menu=menu_for(p,first)['actions'];xs=[features(p,first,a,obs,'FULL') for a in menu]
            tables[ix]=(p,e,menu,xs,torch.tensor(xs,dtype=torch.float32,device=device))
        return tables[ix]
    def distribution(m,x):return .8*torch.softmax(m(x)/2.,0)+.2/len(x)
    for off in range(done,settings()['rl_episodes'],batch):
        check_stop();decisions=[];jobs=[];logps=[];kls=[];ents=[];baselines=[]
        for n in range(off,min(off+batch,settings()['rl_episodes'])):
            ix=(n+s)%len(episodes);p,e,menu,xs,x=table(ix);probs=distribution(model,x)
            with torch.no_grad():rp=distribution(reference,x);baseline=(probs.detach()*reference(x)).sum()
            rng=torch.Generator().manual_seed(seed('RL_action',s,n));i=int(torch.multinomial(probs.detach().cpu(),1,generator=rng))
            d={'episode':n,'table':ix,'index':i,'context':p['query']['id'],'action':menu[i],
                'probability':float(probs[i].detach()),'features':xs[i]}
            decisions.append(d);jobs.append((p['query'],menu[i],'final',256,None))
            logps.append(probs[i].log());kls.append((probs*(probs.log()-rp.log())).sum())
            ents.append(-(probs*probs.log()).sum());baselines.append(baseline)
        put(path.parent/f'decisions_{off:03d}.json',{'identity':identity,'decisions':decisions})
        unique={str(path_for(*j)[0]):j for j in jobs};list(pool.map(arm_job,unique.values()));targets=[]
        for d in decisions:
            p,e,menu,xs,x=table(d['table']);q=p['query']
            target=metric(result(q,d['action'],'final',256),256)-metric(result(q,e['first'],'final',256),256)
            history.append({**d,'target':target});targets.append(10*target)
        advantage=torch.tensor(targets,device=device)-torch.stack(baselines)
        loss=-(torch.stack(logps)*advantage.detach()).mean()+settings()['kl_weight']*torch.stack(kls).mean()-settings()['entropy_weight']*torch.stack(ents).mean()
        if not torch.isfinite(loss):raise FloatingPointError('RL loss')
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True);opt.step()
        save_checkpoint(path,{'identity':identity,'model':model.state_dict(),'optimizer':opt.state_dict(),
            'episodes':off+len(decisions),'history':history,'seconds':elapsed+time.perf_counter()-start,'last_loss':float(loss.detach())})
        print(f'Gated RL seed={s} episodes={off+len(decisions)}',flush=True)
    rows=training_rows('FULL')+[{'features':d['features'],'target':d['target'],'context':d['context'],
        'episode':f'RL:{s}:{d["episode"]}','action':d['action']['id']} for d in history]
    fit_model('FULL_EQUAL',s,rows,device,check_stop,initial=load_model('FULL',s,device))
