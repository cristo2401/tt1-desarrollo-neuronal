"""Fit the acquisition value of a query on TRAIN-only counterfactuals."""
import numpy as np
import torch
from torch import nn

from active_r10 import Committee, FIELD_NAMES
from arena_r10 import ART, POOL, draw_pool, load_banks, rng
from arena_r9 import make
from metric_r9 import load_encoders
from neurodev_galaxy2.durability import load_checkpoint, save_checkpoint, save_json
from organism import Action, Organism
from streams import FIT_IDS, RULES

SEEDS = (619, 1693, 3671)
FIT_EPISODES = 192
CHECK_EPISODES = 24
TRAIN_ROLES = ("fit_branch", "fit_pool", "fit_judge")


def fit_branch(bank, family, rule, gen, steps=12):
    m = Organism(1,"dynamic")
    m.apply(Action("grow",0),0,0)
    for _ in range(steps):
        x,y = make(bank,(family,rule),24,gen)
        m.update(0,x[:16],y[:16],x[16:],y[16:],np.zeros(8,dtype=int))
    return m.common+m.live[0]


def query_target(votes, labels, indices, competent):
    # Each expert predicts its chosen sign with probability .88. A novel rule has probability .5.
    likelihood = np.where(votes==(labels>0)[:,None], .88, .12)
    likelihood = np.column_stack((likelihood,np.full(len(labels),.5)))
    log_weights = .7*np.log(likelihood[indices]).sum(axis=0)
    weights = np.exp(log_weights-log_weights.max())
    weights /= weights.sum()
    correct = np.r_[competent, not np.any(competent)]
    before = weights[correct].sum()
    posterior = likelihood*weights
    after = posterior[:,correct].sum(1)/posterior.sum(1)
    return np.log(after/before)


def make_teacher(rid):
    path = ART/"teacher"/(rid+".json")
    if path.exists():
        load_checkpoint(path,device=torch.device("cpu"))
        return rid
    banks = load_banks(rid,TRAIN_ROLES)
    enc = load_encoders()["proto"]
    rules = np.concatenate((RULES["TRAIN"],1-RULES["TRAIN"]))
    donors = []
    for j, rule in enumerate(rules):
        donors.append([fit_branch(banks["fit_branch"],k,rule,rng("donor",rid,j,k),n)
                       for k,n in (("G",4),("S",8),("M",12))])
    x_rows, targets, masks, in_fit = [], [], [], []
    novel = 0
    for episode in range(FIT_EPISODES+CHECK_EPISODES):
        gen = rng("teacher",rid,episode)
        size = int(gen.integers(2,4))
        ids = gen.choice(len(rules),size=size,replace=False)
        if episode%3==0:
            target_id = int(gen.choice(np.setdiff1d(np.arange(len(rules)),ids)))
        else:
            target_id = int(gen.choice(ids))
        rule = rules[target_id]
        family = ("G","S","M")[int(gen.integers(3))]
        coef = np.stack([donors[j][gen.integers(3)] for j in ids])
        pool,cells = draw_pool(banks["fit_pool"], family, gen, "skew" if episode%4==0 else "uniform")
        labels = 2*rule[cells]-1
        witness,wy = make(banks["fit_judge"],("M",rule),256,gen)
        competence = ((witness[:,1,None]+witness@coef.T>0)==(wy>0)[:,None]).mean(0)>=.90
        novel += int(not competence.any())
        committee = Committee(pool,coef,enc)
        ordering = gen.permutation(POOL)
        for n in (4,8,12):
            ix = ordering[:n]
            f,_ = committee.evidence(ix,labels[ix])
            gain = query_target(committee.scores>0,labels,ix,competence)
            free = np.ones(POOL,dtype=bool)
            free[ix] = False
            x_rows.append(f)
            targets.append((gain-gain[free].mean()).astype(np.float32))
            masks.append(free)
            in_fit.append(episode<FIT_EPISODES)
    save_checkpoint(path,dict(features=torch.from_numpy(np.stack(x_rows)), target=torch.from_numpy(np.stack(targets)),
                        mask=torch.from_numpy(np.stack(masks)), fit=torch.tensor(in_fit), novel=novel))
    return rid


def fit_models(device):
    parts = [load_checkpoint(ART/"teacher"/(rid+".json"),device=torch.device("cpu")) for rid in FIT_IDS]
    x,y,mask,fit = [torch.cat([p[key] for p in parts]).to(device) for key in ("features","target","mask","fit")]
    training = torch.nonzero(fit).flatten()
    stats = []
    for seed in SEEDS:
        path = ART/"models"/f"value_{seed}.json"
        if path.is_file():
            stats.append(load_checkpoint(path,device=torch.device("cpu"))["diagnostic"])
            continue
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(len(FIELD_NAMES),32),nn.Tanh(),nn.Linear(32,1)).to(device)
        opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0002)
        gen = torch.Generator(device=device).manual_seed(seed+1000)
        for _ in range(768):
            ix = training[torch.randint(len(training),(32,),generator=gen,device=device)]
            pred = model(x[ix]).squeeze(-1)
            w = mask[ix]
            # The value is identifiable only up to a within-pool common offset.
            centered = pred-(pred*w).sum(1,keepdim=True)/w.sum(1,keepdim=True)
            loss = ((centered-y[ix]).square()*w).sum()/w.sum()
            if not torch.isfinite(loss):
                raise FloatingPointError("acquisition training")
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            v, target = mask[~fit], y[~fit]
            pred = model(x[~fit]).squeeze(-1)
            centered = pred-(v*pred).sum(1,keepdim=True)/v.sum(1,keepdim=True)
            ix = pred.masked_fill(~v,-torch.inf).argmax(1)
            diagnostics = dict(seed=seed, test_mse=float((centered[v]-target[v]).square().mean()),
                               constant_mse=float(target[v].square().mean()),
                               chosen_advantage=float(target.gather(1,ix[:,None]).mean()))
        save_checkpoint(path,dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},diagnostic=diagnostics))
        stats.append(diagnostics)
    save_json(ART/"models"/"training.json",dict(diagnostics=stats,training_states=int(fit.sum()),
              check_states=int((~fit).sum()),training_queries=int(mask[fit].sum()),updates_per_seed=768,
              donor_lineages=FIT_IDS,parameters_per_model=32*(len(FIELD_NAMES)+1)+33,
              target_absent=sum(p["novel"] for p in parts),features=list(FIELD_NAMES)))


def load_nets():
    rows = []
    for seed in SEEDS:
        state = load_checkpoint(ART/"models"/f"value_{seed}.json",device=torch.device("cpu"))["state"]
        rows.append(tuple(state[k].numpy() for k in ("0.weight","0.bias","2.weight","2.bias")))
    return rows
