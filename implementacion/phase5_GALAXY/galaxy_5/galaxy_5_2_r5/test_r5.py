import copy

import pytest
import torch

from arena import KNOWN,NOVEL,episodes,oracle
from native import Conventional,Route,library
from galaxy50.runtime import Organism
from galaxy52.audit import PositiveGRU
from training import Ensemble
from arena import seed


@pytest.fixture(scope="module")
def row():
    return library()[0]["row"]


def test_separation():
    assert len(KNOWN)==21 and len(NOVEL)==14 and len({tuple(p) for p in KNOWN+NOVEL})==35
    assert all(p[0]==1 and sum(p)==0 for p in KNOWN+NOVEL)
    for mask in ([1]*4+[-1]*4,[1,1,-1,-1]*2):
        assert mask in KNOWN and mask not in NOVEL
    for d in ("known","geometry","channel","joint"):
        x,y=episodes("TECH","fit",d,2,256)
        diff=x[1::2,0]-x[::2,0]
        channels=diff.abs().sum(1).argmax(-1)
        pool=set(range(40,47) if d in ("channel","joint") else range(32))
        assert set(channels.tolist())<=pool
        signs=diff[torch.arange(len(diff)),:,channels].sign().tolist()
        assert all(s in (NOVEL if d in ("geometry","joint") else KNOWN) for s in signs)
        assert torch.equal(x[::2,1:],x[1::2,1:]) and torch.equal(oracle(x),y.bool())


def test_original_matches_historical_native(row):
    rid="TECH_PARITY"
    reference=Organism(seed("organism",rid),"GRID")
    reference.add_task("GRID","A")
    reference.install("Q1",row,seed=seed("program",rid,"GRID",row["program_sha256"]))
    reference.configure("isolate","GRID","Q1")
    reference.gates["Q1"].data.fill_(torch.atanh(torch.tensor(.5)).item())
    x,_=episodes(rid,"fit","known",2,8)
    state={}
    route=Route(rid,"GRID",row)
    for k in range(x.shape[1]):
        logits,state,_=reference(x[:,k],state)
        if k==0:
            w=next(iter(state["public"].values()))
        if k==1:
            h=next(iter(state["public"].values()))
    actual,write,hold=route(x)
    torch.testing.assert_close(actual,logits)
    assert torch.equal(w,write) and torch.equal(h,hold)


def test_vmap_and_gradients(row):
    x,y=episodes("TECH","fit","known",2,12)
    models=[Route("TECH","GRID",row,arm) for arm in ("original","writer","gate","both")]
    e=Ensemble(models,"cpu")
    values=e.run(x.expand(4,*x.shape))[0]
    for i,m in enumerate(models):
        single=m(x)[0]
        torch.testing.assert_close(single,values[i],atol=2e-5,rtol=2e-5)
    values.square().sum().backward()
    writer=e.p["branch.position"].grad.abs().sum(1)
    gate=e.p["branch.gate_weight"].grad.abs().sum(1)
    assert (writer>0).tolist()==[False,True,False,True]
    assert (gate>0).tolist()==[False,False,True,True]
    native=e.run(x.expand(4,*x.shape),"reset")[0]
    assert torch.equal(native[:,::2],native[:,1::2])


def test_positive_control():
    x,_=episodes("TECH","fit","known",2,10)
    m=Conventional("TECH")
    ref=PositiveGRU(dict(id="TECH",layout="GRID"))
    state={}
    for step in x.unbind(1):
        z,state,_=ref(step,state)
    torch.testing.assert_close(m(x)[0],z)
