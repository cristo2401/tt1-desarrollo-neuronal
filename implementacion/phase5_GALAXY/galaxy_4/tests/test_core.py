import copy

import pytest
import torch
from galaxy35.common import initialize, capture_rng, restore_rng
from galaxy35.runtime import transaction
from galaxy35.training import fit
from galaxy35r1.runtime import BootstrapCarrier
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.generation import ProgramGenome, Gene, GeneKind
from neurodev_galaxy2.r2_api import Layout
from neurodev_galaxy2.twins import module_sha256
from galaxy2_r14.core import panels

from galaxy4.common import settings
from galaxy4.programs import row_for, apply_edit, PatchProposal, check_resources
from galaxy4.runtime import PatchCarrier, assert_neutral_episode, restore
from galaxy4.catalog import design, queries, seeds
from galaxy4.experiment import receiver_features


@pytest.fixture(autouse=True)
def setup():
    initialize()


def piece(layout='SET', state=False):
    genes = [Gene(GeneKind.LINEAR,8),Gene(GeneKind.TANH)]
    if state:
        genes += [Gene(GeneKind.ADD_STATE),Gene(GeneKind.WRITE_STATE)]
    g = ProgramGenome(Layout(layout),SearchStratum.CROSS_CALL_STATE if state else SearchStratum.STATELESS,tuple(genes))
    return row_for(g,lineage='technical_only')


@pytest.mark.parametrize('layout',['SET','SEQUENCE','GRID'])
@pytest.mark.parametrize('site',['PRE_BODY','POST_BODY'])
def test_same_site_legacy_exact(layout,site):
    old=BootstrapCarrier(42,site,layout=layout)
    new=PatchCarrier(42,site,layout=layout)
    for slot in ('P','Q'):
        old.install(slot,piece(layout,True),seed=44)
        new.install(slot,piece(layout,True),seed=44)
        old.gates[slot].data.fill_(0.2)
        new.gates[slot].data.fill_(0.2)
    a,b={},{}
    for _ in range(2):
        x=torch.randn(8,8,48)
        za,a,wa=old(x,a)
        zb,b,wb=new(x,b)
        assert torch.equal(za,zb) and wa==wb
        for channel in a:
            assert a[channel].keys()==b[channel].keys()
            assert all(torch.equal(v,b[channel][k]) for k,v in a[channel].items())


@pytest.mark.parametrize('site',['PRE_BODY','POST_BODY'])
def test_independent_site_neutral_restore_gradient(site):
    p=PatchCarrier(5,layout='SET').install('P',piece(state=True),seed=7)
    p.gates['P'].data.fill_(0.3)
    q=copy.deepcopy(p)
    q.q_site=site
    q.install('Q',piece(state=True),seed=8)
    assert assert_neutral_episode(p,q,[torch.randn(8,8,48),torch.randn(8,8,48)])['public_and_output_neutral']
    rebuilt=PatchCarrier.from_description(q.description())
    rebuilt.load_state_dict(q.state_dict())
    assert module_sha256(rebuilt)==module_sha256(q)
    opt=torch.optim.AdamW(q.parameters(),lr=0.01)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        q(torch.randn(16,8,48),{})[0].square().mean().backward()
        opt.step()
    assert any(v.grad is not None and v.grad.abs().sum()>0 for v in q.slots['Q'].parameters())


def test_patch_edits_and_stale_parent():
    source=piece()
    edit={'family':'INSERT','index':1,'gene':{'kind':'RELU','value':0}}
    g=apply_edit(ProgramGenome.from_dict(source['genome']),edit)
    row=row_for(g,lineage='technical')
    p=PatchProposal('parent','genome','ADD_Q','POST_BODY',row,source,(edit,),0.1,1)
    p.validate('parent')
    assert len(p.identity())==64
    with pytest.raises(ValueError): p.validate('stale')
    with pytest.raises(ValueError):
        PatchProposal('parent','genome','ADD_Q','POST_BODY',source,source,(edit,),0.1,1).validate('parent')


@pytest.mark.parametrize('edit',[
    {'family':'DELETE','index':-1,'gene':None},
    {'family':'INSERT','index':50,'gene':{'kind':'RELU','value':0}},
    {'family':'ATTRIBUTE','index':0,'gene':{'kind':'RELU','value':0}},
])
def test_invalid_edit(edit):
    with pytest.raises(ValueError): apply_edit(ProgramGenome.from_dict(piece()['genome']),edit)


def test_rollback_optimizer_rng_and_structure():
    p=PatchCarrier(5,layout='SET').install('P',piece(),seed=7)
    opt=torch.optim.AdamW(p.parameters())
    x=torch.randn(8,8,48)
    p(x,{})[0].sum().backward();opt.step()
    before=module_sha256(p)
    rng=capture_rng()
    with pytest.raises(RuntimeError):
        with transaction(p,opt):
            p.install('Q',piece(),seed=9)
            p.q_site='POST_BODY'
            torch.rand(10)
            p.gates['P'].data.add_(3)
            raise RuntimeError('technical interruption')
    assert module_sha256(p)==before and p.q_site=='PRE_BODY' and set(p.slots)=={'P'}
    assert torch.equal(torch.get_rng_state(),rng['torch'])
    assert all(any(v is p0 for p0 in p.parameters()) for v in opt.param_groups[0]['params'])


def test_resume_exact(tmp_path):
    q={'block':'technical','role':'technical','mechanism':'SET_COMPOSITION','init':0,'q_site':'PRE_BODY','layout':'SET'}
    data=panels(123,'SET_COMPOSITION',settings())
    p=PatchCarrier(20,layout='SET').install('P',piece(),seed=10)
    a,b=copy.deepcopy(p),copy.deepcopy(p)
    kwargs=dict(updates=20,seed=22,cfg=settings())
    fit(a,data['a_train'],data['a_qual'],directory=tmp_path/'a',**kwargs)
    fit(b,data['a_train'],data['a_qual'],directory=tmp_path/'b',pause_after=16,**kwargs)
    b=copy.deepcopy(p)
    fit(b,data['a_train'],data['a_qual'],directory=tmp_path/'b',**kwargs)
    assert module_sha256(a)==module_sha256(b)
    restored,saved=restore(tmp_path/'b/checkpoint.json')
    assert saved['update']==20 and module_sha256(restored)==module_sha256(a)
    before=module_sha256(b)
    f=receiver_features(b,q)
    assert f['organism_example_calls']==128 and f['updates']==0
    assert module_sha256(b)==before


def test_design_and_resource_failures():
    rows=design()
    assert len(rows)==36 and sum(r['pilot'] for r in rows)==12
    for b in rows:
        qs=queries(b)
        assert len(qs)==8
        assert seeds(qs[0])==seeds(qs[1]) # Q site is not a parent confound.
    with pytest.raises(ValueError): check_resources(piece(),parameter_target=1536)
    assert check_resources(piece()).resident_parameters==768
