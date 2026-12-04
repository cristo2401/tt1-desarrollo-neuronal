import copy
import math

import torch
from torch import nn

from scenes import ARMS, seed


class CueRoute(nn.Module):
    def __init__(self,base,arm,rid):
        super().__init__()
        if arm not in ARMS or base.arm!="shared":
            raise ValueError((arm,base.arm))
        self.base=copy.deepcopy(base)
        self.arm=arm
        if arm in ("fixed","learned"):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed(rid,"compatibility"))
                self.key=nn.Linear(36,32,bias=False)
                self.query=nn.Linear(36,32,bias=False)
            left,right=torch.triu_indices(8,8)
            self.register_buffer("left",left)
            self.register_buffer("right",right)
            if arm=="fixed":
                self.key.requires_grad_(False)
                self.query.requires_grad_(False)
        elif arm=="late":
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed(rid,"late"))
                self.late=nn.Sequential(nn.Linear(40,32),nn.GELU(),nn.Linear(32,32))
                nn.init.zeros_(self.late[-1].weight)
                nn.init.zeros_(self.late[-1].bias)

    def weights(self,sensors,cue):
        features=torch.cat((sensors,sensors.square()),-1)
        scores=self.base.sensor(features)
        if self.arm in ("fixed","learned"):
            keys=self.key(sensors[...,self.left]*sensors[...,self.right]).unflatten(-1,(4,8))
            query=self.query(cue[...,self.left]*cue[...,self.right]).unflatten(-1,(4,8))
            scores=scores+(keys*query.unsqueeze(-3)).sum(-1)/math.sqrt(8)
        return scores.softmax(-2)

    def encode_write(self,x):
        sensors=x[:,:,:47].transpose(1,2)
        cue=x[:,:,48]
        mix=sensors.transpose(1,2)@self.weights(sensors,cue)
        if self.arm=="late":
            delta=self.late(torch.cat((mix.flatten(1),cue),1)).reshape_as(mix)
            mix=mix+delta*cue.abs().amax(1,keepdim=True).unsqueeze(-1)
        return torch.cat((self.base.lift(mix),x[:,:,47:48]),-1)

    def forward(self,x,mode="native"):
        first=self.encode_write(x[:,0])
        later=self.base.encode(x[:,1:,:,:48])
        return self.base.core(torch.cat((first.unsqueeze(1),later),1),mode)
