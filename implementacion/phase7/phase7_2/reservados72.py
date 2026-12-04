"""Four opponent implementations that are available only through the frozen judge."""
import numpy as np
from arena70 import DELTA, FOOD, OPPONENT, WALL
from policies70 import OFFSETS, DIST, NEIGHBOR_Y, NEIGHBOR_X, CENTER, draws
from base72 import FAMILIES

RADIAL=np.abs(OFFSETS).sum(1)


class Reserved:
    def __init__(self,name,keys):
        family,number=name.split("/")
        self.family,self.variant=family,int(number)
        if family not in FAMILIES or self.variant not in range(4):
            raise ValueError(name)
        self.keys=np.asarray(keys,dtype=np.uint64)
        self.target=np.zeros((len(keys),2),dtype=int)
        self.ttl=np.zeros(len(keys),dtype=int)
        self.hand=np.where((self.keys%2).astype(bool),1,-1)
        self.heading=(self.keys%4).astype(int)

    def choose(self,obs):
        local=obs.tiles.reshape(len(self.keys),-1)
        food=(local&FOOD)!=0
        food[:,CENTER]=False
        rival=(local&OPPONENT)!=0
        legal=(obs.tiles[:,NEIGHBOR_Y,NEIGHBOR_X]&WALL)==0
        noise=draws(self.keys,obs.step)
        last=obs.previous_action
        straight=(last[:,None]==np.arange(4))
        nearest=np.where(food[:,None],DIST,20).min(2)
        any_food=food.any(1)
        v=self.variant
        if self.family=="densidad":
            # Aggregate the entire visible supply rather than locking onto the closest cell.
            kernel=np.exp(-(.45+.18*v)*DIST)
            score=food.astype(float)@kernel.T
            score+=np.where(any_food[:,None],.01,.15+.04*v)*straight
        elif self.family=="carrera":
            # Project a rival's travel time to each visible resource; rank winnable races first.
            relative=np.abs(OFFSETS[rival.argmax(1),None,:]-OFFSETS[None,:,:]).sum(2)
            advantage=np.where(rival.any(1)[:,None],relative-RADIAL[None,:],0)
            quality=-.65*RADIAL+(.55+.20*v)*np.clip(advantage,-3,3)
            target=np.where(food,quality+noise[:,0,None]*(np.arange(25)/5000),-100).argmax(1)
            score=np.where(any_food[:,None],-DIST[:,target].T+.05*straight,.7*straight)
        elif self.family=="huella":
            # Retain a resource bearing for a few steps outside the window using public path integration.
            rows=np.arange(len(last))
            if obs.step:
                self.target-=DELTA[last]
                self.ttl=np.maximum(0,self.ttl-1)
            fresh=np.where(food,RADIAL,20).argmin(1)
            dist=np.abs(self.target).max(1)
            close=(dist<=2)&(self.ttl>0)
            clipped=np.clip(self.target+2,0,4)
            absent=~food[rows,5*clipped[:,0]+clipped[:,1]]
            self.ttl[close&absent]=0
            replace=any_food & ((self.ttl==0)|(np.abs(self.target).sum(1)>RADIAL[fresh]+1+v%2))
            self.target[replace]=OFFSETS[fresh[replace]]
            self.ttl[replace]=5+2*v
            d=np.abs(self.target[:,None,:]-DELTA[None]).sum(2)
            score=np.where(self.ttl[:,None]>0,-d+.06*straight,.65*straight)
        else:
            # Follow a wall by a left/right-hand priority; pick food opportunistically within reach.
            direction=(np.arange(4)[None,:]-self.heading[:,None])*self.hand[:,None]%4
            wall_follow=np.array([2.,3.,0.,1.])[direction]
            priority=np.where(np.where(food,RADIAL,20).min(1)[:,None]<=1+v%3,-nearest,wall_follow)
            score=priority+.04*straight
        action=np.where(legal,score+(.10+.035*v)*noise[:,:4],-np.inf).argmax(1)
        self.heading=action
        return action
