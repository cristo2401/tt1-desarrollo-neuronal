"""Reproducible, fail-closed R1 technical certification (no scientific fits)."""
from __future__ import annotations

import copy
import math
import tempfile
import time
import traceback
from collections import Counter
from pathlib import Path

import torch
from galaxy4r1.common import ART, OLD, ROOT, initialize_worker, put, seed, settings
from galaxy4r1.programs import Genome, row_for, verified, root, mutate
from galaxy4r1.runtime import Carrier, restore, assert_neutral_episode
from galaxy35.runtime import transaction
from galaxy35.training import fit
from galaxy2_r14.core import panels, ActiveStatic
from galaxy4.common import verify as verify_old
from neurodev_galaxy2.r2_api import ReferenceInterpreter, verify_program, Layout, CORE_WHEEL_ACTIVE
from neurodev_galaxy2.contracts import SearchStratum, canonical_sha256
from neurodev_galaxy2.durability import load_json, load_checkpoint
from neurodev_galaxy2.provenance import file_sha256
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter
from neurodev_galaxy2.twins import module_sha256
from neurodev_galaxy1_core.backend import compile_verified, copy_parameters
from .fixtures import FAMILIES,witness


def same(a,b,*,exact=True):
    if a is None or b is None:
        assert a is None and b is None
        return
    assert a.shape==b.shape and a.dtype==b.dtype
    assert bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())
    assert torch.equal(a,b) if exact else torch.allclose(a,b,atol=2e-6,rtol=2e-6)


def states(a,b):
    assert a.keys()==b.keys()
    for k in a:same(a[k],b[k])


def differential(g,device,index,compiled=False):
    v=verify_program(g.to_program());s=seed('technical','diff',index)
    a=ReferenceInterpreter(v,initialization_seed=s).to(device)
    b=BatchedCheckInterpreter(v,initialization_seed=s).to(device)
    cpu=torch.Generator().manual_seed(seed('technical','x',index))
    x=torch.randn(2,8,48,generator=cpu).to(device).requires_grad_()
    y=x.detach().clone().requires_grad_()
    ra=a(x,{});rb=b(y,{})
    same(ra.output,rb.output);states(ra.next_state,rb.next_state)
    aa=a(x*.7,ra.next_state);bb=b(y*.7,rb.next_state)
    same(aa.output,bb.output);states(aa.next_state,bb.next_state)
    aa.output.square().mean().backward();bb.output.square().mean().backward()
    same(x.grad,y.grad)
    assert dict(a.named_parameters()).keys()==dict(b.named_parameters()).keys()
    for n,p in a.named_parameters():same(p.grad,dict(b.named_parameters())[n].grad)
    assert sum(p.numel() for p in a.parameters())==v.cost.resident_parameters
    actual=sum(t.numel()*t.element_size() for t in ra.next_state.values())//len(x)
    assert actual==v.cost.persistent_state_bytes_per_example
    if compiled:
        c=compile_verified(v,initialization_seed=s);c.graph_module.to(device);copy_parameters(a,c)
        z=x.detach().clone().requires_grad_()
        out,cs=c.forward(z,{})
        same(ra.output,out);states(ra.next_state,cs)
        second,cs2=c.forward(z*.7,cs)
        same(aa.output,second);states(aa.next_state,cs2)
        second.square().mean().backward();same(x.grad,z.grad)
        for n,p in a.named_parameters():same(p.grad,dict(c.graph_module.named_parameters())[n].grad)
    return v.program_sha256


def common_adapter():
    counts=Counter();attempts=0
    while sum(counts.values())<1000 and attempts<10000:
        i=attempts;attempts+=1;lay=('SET','SEQUENCE','GRID')[i%3]
        rng=torch.Generator().manual_seed(seed('technical','adapter',i))
        g=root(rng,lay,SearchStratum.CROSS_CALL_STATE,None,'G0')
        try:v=verify_program(g.base.to_program())
        except (ValueError,TypeError):continue
        n=verify_program(g.to_program())
        assert v.program_sha256==n.program_sha256
        assert v.physical_program.to_dict()==n.physical_program.to_dict()
        assert v.cost.to_dict()==n.cost.to_dict()
        try:differential(g,'cpu',i)
        except FloatingPointError:continue
        counts[lay]+=1
    assert sum(counts.values())==1000
    return {'valid':1000,'attempts':attempts,'layouts':dict(counts),'exact_physics':True}


def families(device,n):
    counts={};hashes=set()
    for family in FAMILIES:
        layouts=[l for l in ('SET','SEQUENCE','GRID')
                 if not (family=='local' and l=='SET') and not(family=='pairs' and l=='SEQUENCE')]
        for i in range(n):
            layout=layouts[i%len(layouts)]
            hashes.add(differential(witness(family,layout,i),device,seed(family,i),compiled=i<16*len(layouts)))
        counts[family]={'cases':n,'layouts':layouts,'compiled_cases':16*len(layouts)}
    return {'device':device,'counts':counts,'unique_physical_hashes':len(hashes),
            'outputs_state_input_and_parameter_gradients_exact':True}


def projection_static():
    errors=[]
    for layout in ('SET','SEQUENCE','GRID'):
        for i in range(16):
            g=witness('hidden_projection',layout,0);v=verify_program(g.to_program())
            model=BatchedCheckInterpreter(v,initialization_seed=i)
            control=ActiveStatic(768,i)
            with torch.no_grad():
                model.parameters_by_id['p0'].copy_(control.down.weight.T)
                model.parameters_by_id['p1'].copy_(control.up.weight.T)
            x=torch.randn(3,8,48,generator=torch.Generator().manual_seed(i)).requires_grad_()
            y=x.detach().clone().requires_grad_()
            a,b=model(x,{}).output,control(y)
            same(a,b,exact=False);errors.append(float((a-b).abs().max().detach()))
            a.square().mean().backward();b.square().mean().backward()
            same(x.grad,y.grad,exact=False)
            same(model.parameters_by_id['p0'].grad,control.down.weight.grad.T,exact=False)
            same(model.parameters_by_id['p1'].grad,control.up.weight.grad.T,exact=False)
            assert not torch.allclose(a,b+1e-3,atol=2e-6,rtol=2e-6)
            assert v.cost.forward_macs_per_example==control.profile()['logical_forward_macs']
    return {'cases':48,'max_absolute_error':max(errors),'tolerance':2e-6,
            'parameter_map':{'p0':'down.weight.T','p1':'up.weight.T'},'near_misses_detected':48,
            'claim':'G1 expresses this static form at equal parameters/MAC; not a utility result'}


def carrier_checks(device):
    checked=0
    for layout in ('SET','SEQUENCE','GRID'):
        for site in ('PRE_BODY','POST_BODY'):
            g=witness('state',layout);row=row_for(g,lineage='technical',origin='sealed')
            parent=Carrier(71,layout=layout).to(device)
            model=copy.deepcopy(parent).install('Q',row,seed=73);model.q_site=site
            x=torch.randn(4,8,48,generator=torch.Generator().manual_seed(74)).to(device)
            y=x*.8
            report=assert_neutral_episode(parent,model,(x,y))
            assert report['public_and_output_neutral'] and report['private_peak_bytes']>0
            z1,state,_=model(x,{})
            assert not state['public'] and state['private']
            z2,_,_=model(y,state)
            z2.square().mean().backward()
            assert model.gates['Q'].grad is not None and model.gates['Q'].grad.abs()>0
            # At a closed gate internal weight gradients are correctly zero.
            for p in model.slots['Q'].parameters():assert p.grad is not None and not p.grad.count_nonzero()
            model.zero_grad(set_to_none=True)
            with torch.no_grad():model.gates['Q'].fill_(.2)
            x=x.detach().requires_grad_();a,st,_=model(x,{})
            b,_,_=model(y,st);b.square().mean().backward()
            assert x.grad is not None and x.grad.abs().sum()>0
            assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.slots['Q'].parameters())
            before=module_sha256(model);description=model.description()
            with transaction(model):
                model.install('P',None,seed=9,static_count=768)
                with torch.no_grad():next(model.parameters()).add_(1)
            assert before==module_sha256(model) and model.description()==description
            restored=Carrier.from_description(description).to(device);restored.load_state_dict(model.state_dict())
            same(model(y,{})[0],restored(y,{})[0])
            checked+=1
    return {'device':device,'cases':checked,'neutral_private_bootstrap_gradient_rollback':True}


def resume_check(device):
    from galaxy35.common import capture_rng,restore_rng
    cfg={**settings(),'checkpoint_interval':16,'curve_interval':16}
    data=panels(seed('technical','resume'),'SET_EPISODIC',cfg)
    row=row_for(witness('state','SET'),lineage='technical',origin='sealed')
    base=Carrier(911,layout='SET').install('Q',row,seed=912).to(device)
    a,b=copy.deepcopy(base),copy.deepcopy(base);rng=capture_rng()
    with tempfile.TemporaryDirectory(prefix='galaxy4r1-resume-') as name:
        d=Path(name)
        fit(a,data['b_train'],data['b_qual'],updates=32,seed=913,directory=d/'full',device=device,cfg=cfg,horizons=[16,32])
        restore_rng(rng)
        fit(b,data['b_train'],data['b_qual'],updates=32,seed=913,directory=d/'split',device=device,cfg=cfg,horizons=[16,32],pause_after=16)
        # Recreate from the original identity, as in the actual runner.
        b=copy.deepcopy(base)
        fit(b,data['b_train'],data['b_qual'],updates=32,seed=913,directory=d/'split',device=device,cfg=cfg,horizons=[16,32])
        assert module_sha256(a)==module_sha256(b)
        aa=load_checkpoint(d/'full/checkpoint.json',device=torch.device('cpu'))
        bb=load_checkpoint(d/'split/checkpoint.json',device=torch.device('cpu'))
        assert aa['identity']==bb['identity'] and aa['horizons']==bb['horizons']
        def compare(x,y):
            if isinstance(x,torch.Tensor):same(x,y)
            elif isinstance(x,dict):
                assert x.keys()==y.keys()
                for k in x:compare(x[k],y[k])
            elif isinstance(x,(list,tuple)):
                assert len(x)==len(y)
                for u,v in zip(x,y):compare(u,v)
            else:assert x==y
        compare(aa['optimizer'],bb['optimizer']);compare(aa['rng']['torch'],bb['rng']['torch'])
    return {'device':device,'updates':32,'pause_at':16,'weights_optimizer_horizons_exact':True}


def provenance():
    old=verify_old();manifest=load_json(OLD/'artifacts/delivery_manifest.json')
    bad=[p for p,h in manifest['files'].items() if file_sha256(OLD/p)!=h]
    assert not bad,bad[:8]
    rows=[];selected=[];occupancy=[]
    for p in (OLD/'artifacts/factory').rglob('proposal.json'):
        r=load_json(p)
        if r['program'] is not None and r['reason'] is None:rows.append(r['program'])
    for p in (OLD/'artifacts/factory').rglob('selection.json'):
        r=load_json(p);selected.extend(x['program'] for x in r['selected'] if x['program'] is not None)
        if r['method']=='MAP_ELITES':occupancy.append(len(r['policy_state']['cells']))
    def count(items):
        kinds=[{g['kind'] for g in r['genome']['genes']} for r in items]
        return {'valid':len(items),'pair_apply':sum('PAIR_APPLY' in k for k in kinds),
                'write_and_read':sum('WRITE_STATE' in k and bool(k&{'ADD_STATE','MULTIPLY_STATE'}) for k in kinds)}
    a,b=count(rows),count(selected)
    assert a=={'valid':839,'pair_apply':8,'write_and_read':72}
    assert b=={'valid':72,'pair_apply':0,'write_and_read':8}
    assert len(occupancy)==12 and min(occupancy)==1 and max(occupancy)==8
    return {'old_freeze_files':len(old['files']),'delivery_files':len(manifest['files']),
            'altered_files':bad,'proposals':a,'transferred':b,'map_cells':occupancy,
            'delivery_manifest_sha256':file_sha256(OLD/'artifacts/delivery_manifest.json')}


def run():
    initialize_worker('cuda')
    assert CORE_WHEEL_ACTIVE
    started=time.perf_counter();results={};failures=[]
    actions=[('provenance',provenance),('common_adapter',common_adapter),
             ('cpu_differential',lambda:families('cpu',256)),
             ('cuda_differential',lambda:families('cuda',64)),
             ('static_equivalence',projection_static),
             ('cpu_carrier',lambda:carrier_checks('cpu')),('cuda_carrier',lambda:carrier_checks('cuda')),
             ('cpu_resume',lambda:resume_check('cpu')),('cuda_resume',lambda:resume_check('cuda'))]
    for name,fn in actions:
        t=time.perf_counter()
        try:results[name]=fn();print(name,'PASS',round(time.perf_counter()-t,2),flush=True)
        except Exception as e:
            failures.append({'test':name,'exception':type(e).__name__,'message':str(e),'trace':traceback.format_exc()})
            print(name,'FAIL',traceback.format_exc(),flush=True)
    report={'results':results,'failures':failures,'seconds':time.perf_counter()-started,
            'gate':{'passed':not failures,'scope':'calculation tests only; isolation and task audits additionally required'}}
    return report


if __name__=='__main__':
    import json
    report=run()
    put(ART/'technical_certification.json',report)
    print(json.dumps({'passed':report['gate']['passed'],'seconds':report['seconds'],'failures':len(report['failures'])}))
