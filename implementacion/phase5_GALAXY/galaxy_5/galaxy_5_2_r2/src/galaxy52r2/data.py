"""Independent paired episodes, exposing no outer-panel worker API."""
import torch
from galaxy52.data import Panel
from galaxy2_r14.core import LinearAnchor
from neurodev_galaxy2.arena import Mechanism, MechanisticDataset, ArenaSplit
from .common import seed, settings

def paired(q, role, pairs, delay=1):
    if delay not in (1,2,4):
        raise ValueError('delay')
    g = torch.Generator().manual_seed(seed(q['id'],'paired',role,delay))
    x = .5*torch.randn(pairs,delay+1,8,48,generator=g)
    x[:,1:,:,0]=0; x[:,:,:,47]=0
    x[:,0,:,47]=1; x[:,-1,:,47]=-1
    x=x.repeat_interleave(2,0)
    bit=torch.arange(2*pairs)%2
    x[:,0,:,0]=(2*bit-1).float()[:,None]
    if q['layout']=='GRID': x[:,0,4:,0]*=-1
    elif q['layout']!='SET': raise ValueError('layout')
    y=torch.full((2*pairs,delay+1),-1,dtype=torch.long); y[:,-1]=bit
    return Panel(x.contiguous(),y,True,role)

def local(q, task, role):
    d=LinearAnchor(seed(q['id'],task,'data'),'g52r2_'+role,2048 if role=='train' else 1024,q['layout'])
    x,y,_=d.device_tensors(torch.device('cpu'))
    return Panel(x[:,None],y[:,None],False,role)

def original(q,role):
    splits={'train':ArenaSplit.SEARCH_TRAIN,'inner':ArenaSplit.SEARCH_INNER,'outer':ArenaSplit.LOCKED_SELECT}
    d=MechanisticDataset(Mechanism(q['layout']+'_EPISODIC'),splits[role],
                         seed=seed(q['id'],'original'),examples=4096 if role=='train' else 1024)
    x,y,_=d.tensors()
    return Panel(x.reshape(-1,2,8,48),y.reshape(-1,2),False,role)

def panel(q,task,role,delay=1):
    if role not in ('train','inner'): raise ValueError('worker panel role')
    if task=='B': return paired(q,role,settings()[role+'_pairs'],delay)
    if task in ('A','C'): return local(q,task,role)
    if task=='O': return original(q,role)
    raise ValueError('task')
