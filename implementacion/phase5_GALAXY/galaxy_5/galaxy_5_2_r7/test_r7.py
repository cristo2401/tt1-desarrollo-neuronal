import pytest
import torch

from cue_model import CueRoute
from run_r7 import parents
import run_r6 as r6
from scenes import DOMAINS, KNOWN, NOVEL, measures, oracle, scenes
from stats_r7 import rates


def test_templates_are_held_out_by_orbit():
    def keys(bank):
        return {min(tuple(row[1+i:]+row[1:1+i]) for i in range(7)) for row in bank.tolist()}
    assert (len(KNOWN),len(NOVEL))==(140,70)
    assert (len(keys(KNOWN)),len(keys(NOVEL)))==(20,10)
    assert not keys(KNOWN).intersection(keys(NOVEL))
    both=torch.cat((KNOWN,NOVEL))
    assert (both[:,0]==1).all() and (both.sum(1)==0).all() and (both.square().sum(1)==6).all()


@pytest.mark.parametrize("domain",DOMAINS)
def test_data_counterfactuals(domain):
    x,y,other,t,c=scenes("TECH","audit",domain,2,16)
    blocks=x.reshape(16,8,3,8,49)
    assert torch.equal(x[::2,:,:,:48],x[1::2,:,:,:48])
    assert torch.equal(blocks[:,:,1:],blocks[:,:1,1:].expand_as(blocks[:,:,1:]))
    assert not x[:,1:,:,48].any() and torch.equal(y[::2],other[1::2])
    assert torch.equal(t[::2],c[1::2]) and (t!=c).all()
    assert ((t>=40)&(t<47)).all() if domain in ("channel","joint") else (t<32).all()
    sensor=x[:,0,:,:47].transpose(1,2)
    j=torch.arange(len(y))
    assert torch.allclose(sensor[j,t].square().sum(1),sensor[j,c].square().sum(1),rtol=0,atol=1e-5)
    assert torch.allclose((sensor[j,t]*x[:,0,:,48]).sum(1),9*(2*y-1).float(),rtol=0,atol=3e-6)
    assert torch.equal(blocks[:,0,0,:,48],blocks[:,4,0,:,48])
    assert torch.equal(blocks[:,0,0,:,48],blocks[:,2,0,:,48])
    # A single physical value vector changes under either bit intervention.
    for pair,side in ((4,0),(2,1)):
        changed=(blocks[:,0,0,:,:47]!=blocks[:,pair,0,:,:47]).any(1)
        expected=torch.zeros_like(changed)
        expected[torch.arange(16),t[side::8]]=True
        assert torch.equal(changed,expected)


def test_controls_and_counts():
    x,y,other,*_=scenes("TECH","control","joint",4,32,hard=True)
    assert torch.equal(oracle(x),y.bool())
    excellent=rates(measures(y,y))
    assert all(v==1 for v in excellent.values())
    assert rates(measures(other,y))["both_correct"]==0
    blind=y.clone()
    blind[1::2]=blind[::2]
    result=rates(measures(blind,y))
    assert result["both_correct"]==0 and result["correct"]==.75
    g=torch.Generator().manual_seed(53)
    pred=torch.randint(2,(len(y),),generator=g)
    raw=measures(pred,y)
    idx=torch.arange(len(y))
    assert raw["target_flip"]==(pred!=pred[idx^torch.where(idx%2==0,4,2)]).sum().item()//2
    assert raw["other_stable"]==(pred==pred[idx^torch.where(idx%2==0,2,4)]).sum().item()//2
    assert torch.equal(scenes("TECH","control","joint",4,32,hard=True)[0],x)
    assert not torch.equal(scenes("TECH","other","joint",4,32,hard=True)[0],x)


def test_native_controls_at_initialization():
    torch.set_num_threads(1)
    lib,selected=r6.source()
    ids,_,_,base=parents("fresh",0,lib,selected,"cpu")
    x=scenes("TECH","route","joint",2,6)[0]
    m=[CueRoute(base[0],arm,ids[0]) for arm in ("blind","late","fixed","learned")]
    with torch.no_grad():
        assert torch.equal(m[0](x)[0],m[1](x)[0])
        assert torch.equal(m[2](x)[0],m[3](x)[0])
        perm=torch.arange(49)
        perm[:47]=torch.arange(47).roll(6)
        assert torch.allclose(m[3](x)[0],m[3](x[...,perm])[0],rtol=2e-5,atol=3e-5)
        x[...,48]=0
        assert all(torch.allclose(z(x)[0],base[0](x[...,:48])[0],rtol=1e-5,atol=2e-5) for z in m)
    assert not m[2].key.weight.requires_grad and not m[2].query.weight.requires_grad
    assert m[3].key.weight.requires_grad and m[3].query.weight.requires_grad
