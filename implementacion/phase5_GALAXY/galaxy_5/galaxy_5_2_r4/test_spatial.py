import pytest
import torch
from torch import nn

from campaign import best_view, select_bank
from spatial import decode, fit_ridge, fresh, score, trace, write_intervention


class SpatialStore(nn.Module):
    """Known mechanism: retain eight individual tokens and silently pool at readout."""
    def __init__(self, forget=False):
        super().__init__()
        self.forget = forget
        self.body = nn.Linear(48,48,bias=False)
        self.heads = nn.ModuleDict({"B":nn.Linear(48,2)})
        self.body.weight.data.zero_()

    def forward(self, x, state):
        saved = state.get("public", {}).get("s")
        if saved is None:
            saved = x
        elif self.forget and (x[:,-1,47]==0).all():
            saved = torch.zeros_like(x)
        z = saved + self.body(saved)
        return self.heads["B"](z.mean(1)), {"public":{"s":saved}}, 1


def recipe(rule=0):
    return dict(id="TECH_R4_ONLY", layout="GRID", channel=13, rule=rule, polarity=-1, noise=.65)


@pytest.mark.parametrize("rule", [0,1])
@pytest.mark.parametrize("delay", [1,2,4])
def test_masks_and_panels(rule, delay):
    q=recipe(rule)
    x,y,h=fresh(q,"cal",delay,"cpu")
    aligned=write_intervention(x,q,"aligned")
    orth=write_intervention(x,q,"orthogonal")
    for t in (aligned,orth):
        assert torch.equal(t[:,1:],x[:,1:]) and torch.equal(t[:,:,:,:13],x[:,:,:,:13])
        assert torch.equal(t[:,:,:,14:],x[:,:,:,14:])
        assert torch.equal(t.abs(),x.abs())
    assert torch.equal(aligned[:,0,:,13].mean(1), -(2*y-1).float())
    assert not x[:,0,:,13].mean(1).any() and not orth[:,0,:,13].mean(1).any()
    assert h != fresh(q,"fit",delay,"cpu")[2]


@pytest.mark.parametrize("forget",[False,True])
@torch.inference_mode()
def test_known_point_of_loss(forget):
    q=recipe()
    model=SpatialStore(forget)
    x,y,_=fresh(q,"fit",2,"cpu")
    f,_,_=trace(model,x)
    readers={k:fit_ridge(v,y) for k,v in f.items()}
    xx,yy,_=fresh(q,"cal",2,"cpu")
    f,n,i=trace(model,xx,guard=True)
    s=score(f,yy,readers,n,i)
    assert s["input"]==s["write"]==len(yy)
    assert s["mean"]==len(yy)//2 and s["reset"]==len(yy)//2
    assert s["hold"]==s["tokens"]==s["row"]==(len(yy)//2 if forget else len(yy))
    assert s["hold_pairs_distinct"]==(0 if forget else len(yy)//2)


def test_calibration_ties_and_coverage():
    assert best_view({"mean":5,"row":5,"col":5})=="mean"
    cal={f"bank_{i:02d}/{mode}/2":{"n":20,"mean":10,"row":10} for i in range(12)
         for mode in ("natural","aligned","orthogonal")}
    views={key:"row" for key in cal}
    cal["bank_07/natural/2"]["row"]=16
    result=select_bank(cal,views)
    assert result["natural/spatial"]=="bank_07"
    assert result["natural/mean"]==result["aligned/spatial"]=="-1"


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA unavailable")
@torch.inference_mode()
def test_cuda_ridge_parity():
    q=recipe(1)
    x,y,_=fresh(q,"fit",2,"cpu")
    xx,yy,_=fresh(q,"cal",2,"cpu")
    for dev in ("cpu","cuda"):
        fit=fit_ridge(x[:,0].flatten(1).to(dev),y.to(dev))
        assert torch.equal(decode(xx[:,0].flatten(1).to(dev),fit).cpu(),yy.bool())
