"""La entrada es un reordenamiento RGB. La única capa ajena a GRID es la salida lineal."""
from functools import lru_cache
import json
import math
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
PHASE=HERE.parent
sys.path.insert(0,str(PHASE/'cifar100_bloques'))
sys.path.insert(0,str(PHASE/'cifar100_bloques_600k'))

LIB=PHASE/'artifacts/learned/library.json'
MACROS={'promedio':'f70e6b0bb','maximo':'79ceb2222','lineal':'f5ddd1a09',
        'activacion':'945c9c97d','memoria':'51f0bb3af'}
PLANS={'promedio':('promedio','lineal','activacion'),'maximo':('maximo','lineal','activacion'),
       'memoria':('promedio','lineal','memoria'),'control_lineal':('promedio','lineal')}


@lru_cache(None)
def physical(variant):
    from galaxy52r2.library import expand
    from galaxy4r1.programs import check, row_for

    lib=json.loads(LIB.read_text())
    macros=[]
    for part in PLANS[variant]:
        candidates=[m for m in lib['families']['GRID']['macros'] if m['id'].startswith(MACROS[part])]
        if len(candidates)!=1: raise ValueError('Identidad de macro ambigua')
        macros.append(candidates[0])
    names=[{'macro':m['id']} for m in macros]
    g=expand('GRID',names,{m['id']:m for m in macros})
    row=row_for(g,lineage='CIFAR100_SOLO_DICCIONARIO',origin={'library':lib['version'],'spelling':names})
    check(row)
    return row


def topology(seed):
    # A site is a 4x4 raw RGB patch. Local nodes take two feature streams from each of four sites.
    rng=np.random.default_rng(seed)
    source=np.arange(64).repeat(6)
    regions=np.arange(384).reshape(8,8,6)
    links=[]
    for nside,nchannels in ((4,12),(2,20)):
        rows=[]
        for y in range(nside):
            for x in range(nside):
                region=regions[2*y:2*y+2,2*x:2*x+2].reshape(4,-1)
                streams=[np.resize(rng.permutation(ids),nchannels*2).reshape(nchannels,2) for ids in region]
                rows.extend(np.concatenate(streams,axis=1))
        links.append(np.array(rows))
        regions=np.arange(nside*nside*nchannels).reshape(nside,nside,nchannels)
    # Two additional global nodes in the third layer use views of all four quadrants.
    links[-1]=np.concatenate([links[-1],rng.choice(192,(2,8),replace=False)])
    links.append(np.resize(rng.permutation(82),17*8).reshape(17,8))
    for n,edge in zip((384,192,82),links):
        assert np.array_equal(np.unique(edge),np.arange(n))
    return source,links


class MacroBank(nn.Module):
    def __init__(self,n,stage,variant):
        super().__init__()
        self.down=nn.Parameter(torch.empty(n,48,8))
        self.up=nn.Parameter(torch.empty(n,8,48))
        nn.init.normal_(self.down,std=1/math.sqrt(48))
        scale=1.45 if stage==0 or variant=='maximo' else 2.2
        nn.init.normal_(self.up,std=scale/math.sqrt(8))
        self.variant=variant

    def forward(self,tokens,state,replicated=False):
        # The native reduction broadcasts the same value to eight positions. Compute it once.
        z=tokens if replicated else (tokens.amax(2) if self.variant=='maximo' else tokens.mean(2))
        z=torch.bmm(torch.bmm(z.transpose(0,1),self.down),self.up).transpose(0,1)
        if self.variant=='control_lineal':
            return z,z
        out=F.gelu(z)
        if self.variant=='memoria':
            if state is not None: out=out+state
            return out,out
        return out,z


class SoloDiccionario(nn.Module):
    def __init__(self,variant,seed,wiring=731009):
        super().__init__()
        if variant not in PLANS: raise ValueError(variant)
        torch.manual_seed(seed)
        self.variant=variant
        self.leer_estado=True
        first,edges=topology(wiring)
        self.register_buffer('first',torch.tensor(first,dtype=torch.long))
        for i,x in enumerate(edges): self.register_buffer(f'edge{i}',torch.tensor(x,dtype=torch.long))
        self.banks=nn.ModuleList(MacroBank(n,i,variant) for i,n in enumerate((384,192,82,17)))
        self.output=nn.Linear(17*48,100,bias=False)
        assert sum(p.numel() for p in self.banks.parameters())==675*768
        assert sum(p.numel() for p in self.parameters())==600000

    def forward(self,x):
        # Only reindex/copy before the first block. No learned stem, projection or skip to the head.
        patch=x.reshape(-1,3,8,4,8,4).permute(0,2,4,1,3,5).reshape(-1,64,48)
        z,state=self.banks[0](patch[:,self.first],None,replicated=True)
        for i,bank in enumerate(self.banks[1:]):
            edge=getattr(self,f'edge{i}')
            previous=state[:,edge[:,0]] if self.variant=='memoria' and self.leer_estado else None
            z,state=bank(z[:,edge],previous)
        return self.output(z.flatten(1))


class CompartidoDiccionario(nn.Module):
    """Banco GRID compartido entre posiciones, con rutas fijas dentro de cada región."""
    def __init__(self,variant,seed,wiring=731009):
        super().__init__()
        torch.manual_seed(seed)
        rng=np.random.default_rng(wiring)
        self.variant=variant
        self.leer_estado=True
        self.sizes=(16,48,112,260,120,102,17)
        self.banks=nn.ModuleList(MacroBank(n,i,variant) for i,n in enumerate(self.sizes))
        side=8
        for i,(prev,out) in enumerate(zip(self.sizes,self.sizes[1:])):
            # Every parent uses two streams from each quadrant while the image still has quadrants.
            n_sources=side*side*prev
            if side>1:
                spatial=np.arange(side*side).reshape(side,side,1)*prev
                offsets=spatial.reshape(side//2,2,side//2,2).transpose(0,2,1,3).reshape(-1,4)
                streams=[np.resize(rng.permutation(prev),out*2).reshape(out,2) for _ in range(4)]
                routes=np.concatenate([offsets[:,None,j,None]+streams[j][None,:,:] for j in range(4)],axis=2)
                side//=2
            else:
                routes=np.resize(rng.permutation(prev),out*8).reshape(1,out,8)
            assert np.array_equal(np.unique(routes),np.arange(n_sources))
            self.register_buffer(f'route{i}',torch.from_numpy(routes.copy()).long())
        self.output=nn.Linear(17*48,100,bias=False)
        assert sum(p.numel() for p in self.parameters())==600000

    def forward(self,x):
        b=len(x)
        raw=x.reshape(b,3,8,4,8,4).permute(0,2,4,1,3,5).reshape(b*64,1,48)
        z,s=self.banks[0](raw.expand(-1,self.sizes[0],-1),None,replicated=True)
        for i,bank in enumerate(self.banks[1:]):
            edge=getattr(self,f'route{i}')
            positions,out,_=edge.shape
            previous=s.reshape(b,-1,48)[:,edge[:,:,0]].reshape(b*positions,out,48) if self.variant=='memoria' and self.leer_estado else None
            inputs=z.reshape(b,-1,48)[:,edge].reshape(b*positions,out,8,48)
            z,s=bank(inputs,previous)
        return self.output(z.reshape(b,17*48))


def build(architecture,variant,seed):
    if architecture=='local':
        return SoloDiccionario(variant,seed)
    if architecture=='compartida':
        return CompartidoDiccionario(variant,seed)
    raise ValueError(architecture)
