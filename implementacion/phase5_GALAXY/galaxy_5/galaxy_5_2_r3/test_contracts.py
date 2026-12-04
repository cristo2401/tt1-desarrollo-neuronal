import numpy as np
import pytest
import torch
from design import contexts,panel,seed
from selector import omp,dictionary,nominations,winner
from statistics_r3 import ci

@pytest.mark.parametrize('family',['SET','GRID'])
@pytest.mark.parametrize('d',[1,2,4])
@pytest.mark.parametrize('rule',[0,1])
def test_twins(family,d,rule):
    q=dict(id='TECH',layout=family,channel=11,rule=rule,noise=.65,polarity=-1)
    p=panel(q,'B','inner',d,pairs=20)
    assert torch.equal(p.x[::2,1:],p.x[1::2,1:])
    assert torch.equal(p.y[::2,-1],1-p.y[1::2,-1])
    assert (p.x[0,0,:,11]!=p.x[1,0,:,11]).any()
    assert torch.equal(p.x[0,0,:,0],p.x[1,0,:,0])
    assert not p.x[:,1:,:,11].any()
    assert p.sha256!=panel(q,'B','outer',d,pairs=20).sha256

def test_sparse_code_and_determinism():
    x=np.random.default_rng(19).normal(size=(72,8))
    a,e=dictionary(x,np.random.default_rng(33))
    z=omp(x,a)
    assert (abs(z)>1e-9).sum(1).max()<=4 and np.isfinite(e).all()
    np.testing.assert_allclose(a,dictionary(x,np.random.default_rng(33))[0])

def test_budget_and_matching():
    d=dict(q=dict(id='TECH'),x=np.zeros((36,3)),keys=[str(i) for i in range(36)],
           y=np.full(36,.5),live=np.zeros(36,dtype=bool))
    base,_=nominations(d,'BASE');ctx,_=nominations(d,'CONTEXT',np.arange(36))
    assert len(set(base))==len(set(ctx))==3 and base[-1]==ctx[-1]
    assert winner(d,ctx)==-1
    fallback,used=nominations(d,'CONTEXT',np.arange(36),np.ones(36),.06)
    assert used and fallback==base

def test_context_bootstrap():
    qs=contexts('EVAL')
    assert len(qs)==48 and len(set(q['id'] for q in qs))==48
    assert ci([0]*48,qs,'zero')['ci']==[0,0]
