"""Red visual CIFAR-100 con macros GRID del diccionario histórico."""
import json
import sys
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
PHASE = HERE.parent
sys.path.insert(0, str(PHASE/'cifar100_bloques'))
from galaxy52r2.library import expand
from galaxy4r1.programs import check, row_for, verified
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter

LIBRARY = PHASE/'artifacts/learned/library.json'
MACROS = {
    'espacial': ('51f0bb3af', '96c8866a9'),
    'interaccion': ('e3ad4b54d', '67c3db060', '386187f04'),
    'estado': ('51f0bb3af', '88bca9d83'),
}


@lru_cache(None)
def program(name):
    lib=json.loads(LIBRARY.read_text())
    source=lib['families']['GRID']['macros']
    chosen=[]
    for prefix in MACROS[name]:
        matches=[m for m in source if m['id'].startswith(prefix)]
        assert len(matches)==1
        chosen.append(matches[0])
    spelling=[{'macro':m['id']} for m in chosen]
    genome=expand('GRID',spelling,{m['id']:m for m in chosen})
    row=row_for(genome,lineage='GRID_CIFAR100_600K',origin={'library':lib['version'],'spelling':spelling})
    check(row)
    return row


def conv(i,o,k):
    return nn.Conv2d(i,o,k,padding=k//2,bias=False)


class Residual(nn.Module):
    def __init__(self,i,h,o,k):
        super().__init__()
        self.body=nn.Sequential(conv(i,h,k),nn.BatchNorm2d(h),nn.GELU(),conv(h,o,k),nn.BatchNorm2d(o))
        self.skip=conv(i,o,1) if i!=o else nn.Identity()

    def forward(self,x):
        return F.gelu(self.body(x)+self.skip(x))


class Diccionario600k(nn.Module):
    def __init__(self,familia,variante,seed=0,programa_guardado=None):
        super().__init__()
        torch.manual_seed(seed)
        if familia=='hibrida':
            a,b,c,h=40,88,144,350
            self.encoder=nn.Sequential(conv(3,a,3),nn.BatchNorm2d(a),nn.GELU(),
                Residual(a,a,a,3),nn.AvgPool2d(2),Residual(a,b,b,3),
                nn.AvgPool2d(2),Residual(b,c,c,3),nn.AvgPool2d(2))
        elif familia=='parches':
            a,b,c,h=24,104,168,782
            layers=[]
            i=3
            for w in (a,b,c):
                layers.extend([nn.PixelUnshuffle(2),conv(4*i,w,1),nn.BatchNorm2d(w),nn.GELU(),Residual(w,2*w,w,1)])
                i=w
            self.encoder=nn.Sequential(*layers)
        else:
            raise ValueError(familia)
        self.to_grid=nn.Linear(c,48,bias=familia=='hibrida')
        self.norm=nn.LayerNorm(48)
        self.from_grid=nn.Linear(48,c,bias=False)
        self.gate=nn.Parameter(torch.full((c,),.25))
        self.head=nn.Sequential(nn.Linear(c*2,h,bias=False),nn.BatchNorm1d(h),nn.GELU(),nn.Linear(h,100))
        if variante=='identidad':
            self.dsl=None
        else:
            row=programa_guardado if programa_guardado is not None else program(variante)
            self.dsl=BatchedCheckInterpreter(verified(row),initialization_seed=seed+51)
        self.enabled=True
        if sum(p.numel() for p in self.parameters() if p.requires_grad)!=600000:
            raise ValueError('El presupuesto entrenable debe ser exactamente 600.000')
        self.to(memory_format=torch.channels_last)

    def forward(self,x):
        z=self.encoder(x).flatten(2).transpose(1,2)
        if self.enabled:
            u=self.norm(self.to_grid(z)).float()
            if self.dsl is not None:
                top=self.dsl(u[:,:8],{},require_finite=False)
                bottom=self.dsl(u[:,8:],top.next_state,require_finite=False)
                u=torch.cat([top.output,bottom.output],dim=1)
            update=self.from_grid(u.tanh())
            z=z+update*self.gate.tanh().to(update.dtype)
        return self.head(torch.cat([z.mean(1),z.amax(1)],1))
