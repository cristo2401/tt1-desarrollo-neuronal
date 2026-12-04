"""Inference from three raw subepisodes, an observed context tag, and a durable R8 state."""
import torch
from torch import nn

import run_r7
from fit_r7 import restore
from neurodev_galaxy2.durability import load_json
from organism import Organism
from streams import ART,EVAL_IDS,ancestry


class Readers(nn.Module):
    def __init__(self,grid,sets):
        super().__init__()
        body=grid.base.core.body
        assert all(torch.equal(p,q) for p,q in zip(sets.body.parameters(),body.parameters(),strict=True))
        sets.body=body
        self.grid=grid
        self.sets=sets
        self.requires_grad_(False)

    def forward(self,source,x):
        if source=="G":
            z=self.grid(x)[0]
        elif source=="S":
            z=self.sets(x)[0]
        else:
            raise ValueError(source)
        return torch.tanh((z[:,1]-z[:,0])*.5)


def readers_group(group,library,selected,device):
    ids,_,sets,old=run_r7.parents("fresh",group,library,selected,device)
    grid=restore(run_r7.create(old,ids,"learned"),ids,"fresh",group,"learned")
    return ids,[Readers(g,s).eval().to(device) for g,s in zip(grid,sets,strict=True)]


@torch.inference_mode()
def predict(readers,state,task,subepisodes,*,cold=True):
    if len(subepisodes)!=3:
        raise ValueError("three subepisodes required")
    a,b,c=[readers(layout,x) for layout,x in subepisodes]
    # Margins and their products are observed at the native float32 precision.
    basis=torch.stack((torch.ones_like(a),a,b,c,a*b,a*c,b*c,a*b*c),dim=-1).double()
    local=state.weights(state.routes.get(task),cold=cold)
    weights=state.common if local is None else state.common+local
    return a+basis@torch.as_tensor(weights,device=a.device)


def load(rid,order,capacity,method,device="cpu"):
    group=EVAL_IDS.index(rid)//4
    ids,readers=readers_group(group,*ancestry(),device)
    data=load_json(ART/"external_traces"/f"{rid}_{order}_{capacity}.json")
    state=Organism.restore(data["arms"][method]["stages"][-1]["post"])
    return readers[ids.index(rid)],state
