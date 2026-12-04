"""Private evaluator for the future M8 trial. The 7.2 process never imports this module."""
import numpy as np
from arena70 import Arena, Move


class ReservedGame(Arena):
    """Collection credit depends on a player's earlier collection zone under the unchanged public interface."""
    def __init__(self,layout):
        super().__init__(layout)
        self.last_zone=np.full((self.batch,2),-1,dtype=np.int8)

    def step(self,actions):
        before=self.scores.copy()
        raw=super().step(actions)
        zone=(self.pos[...,0]>self.size//2).astype(np.int8)
        active=raw.collected.astype(bool)
        valid=active & ((self.last_zone<0)|(zone!=self.last_zone))
        self.last_zone=np.where(active,zone,self.last_zone)
        got=valid.astype(np.int8)
        self.scores=before+got
        self.reward=got-got[:,::-1]
        return Move(got,self.reward.copy(),raw.collision,raw.swap,raw.contested_food)

    def snapshot(self):
        state=super().snapshot()
        return dict(arena=state,last_zone=self.last_zone.tolist(),family_version=1)

    @classmethod
    def restore(cls,state):
        if state["family_version"]!=1:
            raise ValueError("versión")
        base=Arena.restore(state["arena"])
        obj=cls(base.layout)
        obj.__dict__.update(base.__dict__)
        obj.last_zone=np.array(state["last_zone"],dtype=np.int8)
        if obj.last_zone.shape!=(obj.batch,2):
            raise ValueError("memoria de juego")
        return obj
