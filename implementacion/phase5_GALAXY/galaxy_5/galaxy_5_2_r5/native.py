"""Native task routes with a factorial override at the physical STATE_WRITE node."""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from arena import seed
from design import ART as R3
from galaxy4r1.programs import verified
from galaxy50.runtime import Organism
from galaxy52.audit import PositiveGRU
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.r2_api import ReferenceInterpreter


def interface(program):
    writes = [n for n in program.nodes if n.op.name=="STATE_WRITE"]
    if len(writes)!=1 or len(program.states)!=1 or tuple(program.states[0].tensor_type.shape)!=("B",48):
        return None
    by_name = {n.name:n for n in program.nodes}
    producer = by_name[writes[0].inputs[0]]
    if producer.op.name!="REDUCE_MEAN" or tuple(producer.attr("axes"))!=(1,):
        return None
    return producer.inputs[0], writes[0].attr("slot")


def library():
    rows = []
    used = set()
    for rep in range(3):
        pool = {}
        for p in sorted((R3/"banks").glob(f"*TRAIN_{rep}_GRID_*.json")):
            for triple in load_json(p)["triples"]:
                arm = triple["arms"][1]
                row = arm["row"]
                h = row["program_sha256"]
                if not arm["live"] or h in used or h in pool:
                    continue
                program = verified(row).physical_program
                if interface(program) and not any(n.op.name in ("EXP","DIVIDE_SAFE") for n in program.nodes):
                    pool[h] = (len(program.nodes),h,row)
        n,h,row = min(pool.values(),key=lambda v:v[:2])
        rows.append(dict(rep=rep,nodes=n,hash=h,row=row))
        used.add(h)
    return rows


class Writer(ReferenceInterpreter):
    def __init__(self,row,rid,task,arm):
        super().__init__(verified(row), initialization_seed=seed("program",rid,task,row["program_sha256"]))
        self.source,self.slot = interface(self.verified.physical_program)
        self.position = nn.Parameter(torch.zeros(8))
        self.gate_weight = nn.Parameter(torch.zeros(48))
        self.bias = nn.Parameter(torch.tensor(math.log(9.)))
        self.register_buffer("use_writer",torch.tensor(arm in ("writer","both")))
        self.register_buffer("use_gate",torch.tensor(arm in ("gate","both")))

    def _execute_node(self,node,values,external_input,state):
        normal = super()._execute_node(node,values,external_input,state)
        if node.op.name!="STATE_WRITE":
            return normal
        spatial = 4*self.position.tanh()
        contrast = (values[self.source]*(spatial-spatial.mean())[:,None]).mean(1)
        proposal = torch.where(self.use_writer,normal+contrast,normal)
        alpha = (external_input.mean(1) @ self.gate_weight+self.bias).sigmoid().unsqueeze(1)
        return torch.where(self.use_gate,torch.lerp(state[self.slot],proposal,alpha),proposal)


class Route(nn.Module):
    def __init__(self,rid,task,row=None,arm="original",parent=None):
        super().__init__()
        base = Organism(seed("organism",rid),"GRID")
        self.body = base.body if parent is None else copy.deepcopy(parent.body)
        self.head = base.heads["A"] if parent is None else copy.deepcopy(parent.head)
        if task!="A":
            self.body.requires_grad_(False)
        self.branch = Writer(row,rid,task,arm) if row is not None else None
        if self.branch is not None:
            self.route = nn.Parameter(torch.atanh(torch.tensor(.5)))

    def step(self,x,state):
        if self.branch is None:
            return x,state
        r = self.branch(x,{self.branch.slot:state},require_finite=False)
        return x+self.route.tanh()*(r.output-x),r.next_state[self.branch.slot]

    def forward(self,x,mode="native"):
        state = x.new_zeros(len(x),48)
        write = state
        for i in range(x.shape[1]-1):
            _,state = self.step(x[:,i],state)
            if i==0:
                write=state
        held=state
        if mode=="reset":
            state=torch.zeros_like(state)
        elif mode=="swap":
            state=state[torch.arange(len(x),device=x.device)^1]
        final,_ = self.step(x[:,-1],state)
        logits = self.head((final+self.body(final)).mean(1))
        return logits,write,held


class Conventional(nn.Module):
    """Use the historical GRU parameters, expressed with vmap-compatible operators."""
    def __init__(self,rid):
        super().__init__()
        m=PositiveGRU(dict(id=rid,layout="GRID"))
        self.cell,self.head=m.cell,m.readout

    def step(self,x,h):
        xir,xiz,xin=F.linear(x.flatten(1),self.cell.weight_ih,self.cell.bias_ih).chunk(3,1)
        hr,hz,hn=F.linear(h,self.cell.weight_hh,self.cell.bias_hh).chunk(3,1)
        z=(xiz+hz).sigmoid()
        n=(xin+(xir+hr).sigmoid()*hn).tanh()
        return n+z*(h-n)

    def forward(self,x,mode="native"):
        state=x.new_zeros(len(x),self.cell.hidden_size)
        written=state
        for i in range(x.shape[1]-1):
            state=self.step(x[:,i],state)
            if i==0:
                written=state
        held=state
        if mode=="reset":
            state=torch.zeros_like(state)
        elif mode=="swap":
            state=state[torch.arange(len(x),device=x.device)^1]
        return self.head(self.step(x[:,-1],state)),written,held


class Recipient(nn.Module):
    """Switch tasks with a single shared body and private heads and episodic routes."""
    def __init__(self,a,sets,grid):
        super().__init__()
        self.routes=nn.ModuleDict({"A":a,"SET":sets,"GRID":grid})
        a.body=sets.body=grid.body

    def forward(self,task,x,mode="native"):
        return self.routes[task](x,mode)
