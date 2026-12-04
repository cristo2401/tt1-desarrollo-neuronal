import pytest
import torch

from arena import oracle
from channels import ARMS, RESERVED, SPARSE, Interface, adapt, adjusted, episodes, permute
from native import Route
from run_r6 import source
from training import Ensemble


@pytest.fixture(scope="module")
def base():
    _,row=source()
    return Route("TECH_R6","GRID",row,"both")


def test_design():
    assert len({tuple(p) for p in SPARSE})==210
    assert all(p[0]==1 and sum(p)==0 and p.count(0)==2 for p in SPARSE)
    for domain in ("known","geometry","channel","joint"):
        x,y,c=episodes("TECH_R6","check",domain,2,64)
        assert set(c.tolist())<=set(RESERVED if domain in ("joint","channel") else range(32))
        assert torch.equal(oracle(x),y.bool()) and torch.equal(x[::2,1:],x[1::2,1:])
        assert not torch.equal(episodes("TECH_R6","support",domain,2,64)[0],x)
        assert torch.equal(permute(x,"known")[...,47],x[...,47])
        assert torch.equal(permute(permute(x,"known"),"known"),x)


@pytest.mark.parametrize("arm",ARMS)
def test_modes_and_gradients(base,arm):
    m=Interface(base,arm,"TECH_R6")
    x,y,_=episodes("TECH_R6","smoke","joint",2,8)
    z,_,_=m(x)
    if arm in ("shared","uniform","both"):
        torch.testing.assert_close(z,m(permute(x,"known"))[0],atol=2e-5,rtol=2e-5)
    if arm=="native":
        assert torch.equal(z,base(x)[0])
    reset=m(x,"reset")[0]
    assert torch.equal(reset[::2],reset[1::2])
    torch.testing.assert_close(m(x,"swap")[0],z[torch.arange(len(x))^1])
    ens=Ensemble([m],"cpu")
    v=ens.run(x.unsqueeze(0))[0]
    torch.testing.assert_close(v[0],z)
    torch.nn.functional.cross_entropy(z,y).backward()
    if arm in ("shared","both"):
        assert m.sensor[0].weight.grad.abs().max()>0
    if arm in ("late","both"):
        assert m.embed[0].weight.grad.abs().max()>0


def test_few_shot_adapter():
    rng=torch.Generator().manual_seed(811)
    h=torch.randn(128,48,generator=rng)
    y=(h[:,0]>0).long()
    z=torch.zeros(128,2)
    assert (adjusted(z,h,adapt(h,z,y))==y).float().mean()>.90
    assert torch.isfinite(adapt(h[:2]*0,z[:2],torch.tensor([0,1]))).all()
