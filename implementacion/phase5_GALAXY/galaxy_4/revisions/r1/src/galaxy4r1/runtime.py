import copy

import torch
from galaxy4.runtime import PatchCarrier, assert_neutral_episode
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter
from neurodev_galaxy2.durability import load_checkpoint

from .programs import verified
from .common import SCHEMA


class Carrier(PatchCarrier):
    def install(self,slot,row=None,*,seed,static_count=None):
        if row is None:return super().install(slot,row,seed=seed,static_count=static_count)
        if static_count is not None or slot not in ('P','Q') or slot in self.slots:
            raise ValueError('invalid slot installation')
        if row['genome']['layout']!=self.layout:raise ValueError('layout')
        v=verified(row)
        self.slots[slot]=BatchedCheckInterpreter(v,initialization_seed=seed).to(next(self.head.parameters()).device)
        self.specs[slot]={'kind':'program','program':copy.deepcopy(row),'seed':seed}
        return self

    def description(self):
        return {**super().description(),'builder_schema':SCHEMA}

    @classmethod
    def from_description(cls,d):
        if d.get('builder_schema')!=SCHEMA:raise ValueError('builder runtime schema')
        return super().from_description(d)


def restore(path,device='cpu'):
    s=load_checkpoint(path,device=torch.device(device))
    m=Carrier.from_description(s['description']).to(device);m.load_state_dict(s['model'])
    return m,s
