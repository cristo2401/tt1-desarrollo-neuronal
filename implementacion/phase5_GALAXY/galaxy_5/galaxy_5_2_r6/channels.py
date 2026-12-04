import copy
from itertools import combinations
from pathlib import Path

import torch
from torch import nn

from arena import KNOWN
from neurodev_galaxy2.durability import derived_seed


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
RESERVED = (32,33,34,35,36,37,39)
ARMS = ("native","late","uniform","shared","both")
DOMAINS = ("known","geometry","channel","joint")
SHOTS = (0,1,4,16,64,256)


def seed(*parts):
    return derived_seed("GALAXY_R6_CHANNELS_V1", *parts)


def sparse_patterns():
    rows=[]
    for rest in combinations(range(1,8),2):
        positive={0,*rest}
        for negative in combinations(sorted(set(range(8))-positive),3):
            rows.append([1 if i in positive else -1 if i in negative else 0 for i in range(8)])
    return rows


SPARSE=sparse_patterns()


def episodes(rid,role,domain,delay,pairs,noise=.30):
    if domain not in DOMAINS:
        raise ValueError(domain)
    rng=torch.Generator().manual_seed(seed(rid,role,domain,delay,noise))
    x=noise*torch.randn(pairs,delay+1,8,48,generator=rng)
    x[:,:,:,47]=0
    x[:,0,:,47]=1
    x[:,-1,:,47]=-1
    bank=torch.tensor(SPARSE if domain in ("geometry","joint") else KNOWN)
    patterns=bank[torch.randint(len(bank),(pairs,),generator=rng)]
    pool=torch.tensor(RESERVED if domain in ("channel","joint") else tuple(range(32)))
    indices=pool[torch.randint(len(pool),(pairs,),generator=rng)].repeat_interleave(2)
    x=x.repeat_interleave(2,0)
    labels=torch.arange(2*pairs)%2
    x[torch.arange(len(x)),0,:,indices]+=1.5*(2*labels[:,None]-1)*patterns.repeat_interleave(2,0)
    return x,labels,indices


def permute(x,kind):
    order=torch.arange(48,device=x.device)
    held=torch.tensor(RESERVED,device=x.device)
    if kind=="known":
        order[:7]=held
        order[held]=torch.arange(7,device=x.device)
    elif kind=="rotate":
        order[held]=held.roll(1)
    else:
        raise ValueError(kind)
    return x[...,order]


class Interface(nn.Module):
    def __init__(self,route,arm,rid):
        super().__init__()
        self.core=copy.deepcopy(route)
        self.arm=arm
        self.front=arm in ("uniform","shared","both")
        self.late=arm in ("late","both")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed(rid,"front"))
            if self.front:
                self.sensor=nn.Sequential(nn.Linear(16,16),nn.GELU(),nn.Linear(16,4))
                self.lift=nn.Linear(4,47)
                if arm=="uniform":
                    self.sensor.requires_grad_(False)
            torch.manual_seed(seed(rid,"late"))
            if self.late:
                self.embed=nn.Sequential(nn.Linear(2,16),nn.GELU(),nn.Linear(16,8))
                self.vote=nn.Linear(8,1)
                self.out=nn.Linear(8,2)
                self.core.head.requires_grad_(False)
                self.core.route.requires_grad_(False)

    def weights(self,sensors):
        # Last two dimensions are physical sensors and the eight spatial cells.
        scores=self.sensor(torch.cat((sensors,sensors.square()),-1))
        if self.arm=="uniform":
            return torch.ones_like(scores)/scores.shape[-2]
        return scores.softmax(-2)

    def encode(self,x):
        if not self.front:
            return x
        sensors=x[...,:47].transpose(-1,-2)
        weights=self.weights(sensors)
        mixed=sensors.transpose(-1,-2) @ weights
        return torch.cat((self.lift(mixed),x[...,47:]),-1)

    def forward(self,x,mode="native"):
        logits,w,h=self.core(self.encode(x),mode)
        if self.late:
            read=h
            if mode=="reset":
                read=torch.zeros_like(h)
            elif mode=="swap":
                read=h[torch.arange(len(h),device=h.device)^1]
            values=self.embed(torch.stack((read,read.square()),-1))
            logits=self.out((values*self.vote(values).softmax(-2)).sum(-2))
        return logits,w,h


def adapt(h,logits,y):
    """Penalized logistic regression with the native log-odds as an offset."""
    h=h.double()
    loc=h.mean(0)
    scale=h.std(0,unbiased=False).clamp_min(.1)
    z=torch.cat(((h-loc)/scale,torch.ones_like(h[:,:1])),1)
    base=(logits[:,1]-logits[:,0]).double()
    y=y.double()
    beta=torch.zeros(z.shape[1],device=h.device,dtype=h.dtype)
    eye=torch.eye(len(beta),device=h.device,dtype=h.dtype)
    def objective(b):
        s=base+z@b
        return (torch.nn.functional.softplus(s)-y*s).mean()+.05*b.square().sum()
    for _ in range(25):
        p=(base+z@beta).sigmoid()
        grad=z.T@(p-y)/len(h)+.1*beta
        if grad.abs().max()<1e-8:
            break
        curvature=(z.T*(p*(1-p)))@z/len(h)+.1*eye
        step=torch.linalg.solve(curvature,grad)
        old=objective(beta)
        rate=1.
        for _ in range(15):
            proposal=beta-rate*step
            if objective(proposal)<=old+1e-13:
                break
            rate*=.5
        beta=proposal
    linear=beta[:-1]/scale
    bias=beta[-1]-loc@linear
    return torch.cat((linear,bias[None]))


def adjusted(logits,h,coeff):
    return (logits[:,1]-logits[:,0]).double()+h.double()@coeff[:-1]+coeff[-1]>0
