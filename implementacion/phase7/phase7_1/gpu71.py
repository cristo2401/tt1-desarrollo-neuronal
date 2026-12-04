"""CUDA counterpart of the public reader and actor, used in timing with the actual CPU referee."""
import numpy as np
import torch
from policies70 import DIST, CENTER, NEIGHBOR_Y, NEIGHBOR_X
from arena70 import FOOD, WALL, OPPONENT, NORTH_ZONE, SOUTH_ZONE
from world71 import DIST_CENTER


class CudaActor:
    def __init__(self, model, n):
        self.dev = torch.device("cuda")
        def put(x):
            return torch.as_tensor(x, device=self.dev)
        self.put = put
        w, proto, init, self.tags = model.views()
        self.w, self.proto, self.code = put(w), put(proto), put(model.code)
        self.slot = torch.full((n,),init,dtype=torch.long,device=self.dev)
        self.n = n
        self.dist, self.dc = put(DIST), put(DIST_CENTER)
        self.ny, self.nx = put(NEIGHBOR_Y).long(), put(NEIGHBOR_X).long()
        self.rewards = torch.zeros((4,n),dtype=torch.float64,device=self.dev)
        self.zones = torch.zeros_like(self.rewards)
        self.counts = torch.zeros((n,4),dtype=torch.float64,device=self.dev)
        self.rows = torch.arange(n,device=self.dev)

    def probabilities(self, obs):
        tiles = self.put(obs.tiles)
        local = tiles.reshape(self.n,-1)
        food, rival = (local & FOOD) != 0, (local & OPPONENT) != 0
        near = torch.where(food,self.dc,10).amin(1)
        dist = torch.where(food[:,None],self.dist,10).amin(2)
        direction = (near[:,None]-dist).clamp(-1,1).double()
        direction = torch.where((tiles[:,self.ny,self.nx] & WALL)!=0,-1.5,direction)
        north = (rival & ((local & NORTH_ZONE)!=0)).any(1)
        south = (rival & ((local & SOUTH_ZONE)!=0)).any(1)
        cat = torch.where(north,0,torch.where(south,1,torch.where(rival.any(1),2,3)))
        self.counts[self.rows,cat] += 1
        self.rewards[obs.step%4] = self.put(obs.reward)
        self.zones[obs.step%4] = north.double()-south.double()
        own = ((local[:,CENTER]&NORTH_ZONE)!=0).double()-((local[:,CENTER]&SOUTH_ZONE)!=0).double()
        x = torch.column_stack((torch.ones_like(own),self.rewards.mean(0),direction,self.zones.mean(0),own))
        if obs.step==7 and len(self.tags)>1:
            self.slot = ((self.counts/(obs.step+1))[:,None]-self.proto).abs().sum(2).argmin(1)
        z = x @ self.w[0] if len(self.tags)==1 else torch.einsum("ni,nij->nj",x,self.w[self.slot])
        return ((z+x[:,1,None]) @ self.code.T).softmax(1).cpu().numpy()
