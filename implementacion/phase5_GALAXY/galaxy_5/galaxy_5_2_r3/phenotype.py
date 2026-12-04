"""Train the inherited organism. Persist independent fits and their optimizer state."""
import time
import torch
from torch.nn import functional as F
from galaxy50.runtime import Organism, snapshot, fingerprint
from galaxy52.runtime import restore
from galaxy52.training import forward_episode, measure
from neurodev_galaxy2.durability import save_checkpoint, load_checkpoint, load_json
from galaxy35.common import resource_guard
from design import ART, path_for, panel, seed, put

def fit(m,q,task,where,updates):
    started=time.perf_counter()
    where.mkdir(parents=True,exist_ok=True)
    final=where/'done.json'
    if final.exists():return restore(where/'model.json')[0]
    panels=[panel(q,task,'train',d) for d in ((1,2) if task=='B' else (1,))]
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.0007,
                          weight_decay=.00008,foreach=False)
    stream=torch.Generator().manual_seed(seed(q['id'],task,'minibatches'))
    ids=torch.randint(len(panels[0].x),(updates,32),generator=stream)
    ck=where/'progress.json'; start=0; elapsed=0.
    identity=(fingerprint(m),task,updates,q['id'])
    if ck.exists():
        saved=load_checkpoint(ck,device=torch.device('cpu'))
        assert tuple(saved['identity'])==identity
        start=saved['step'];elapsed=saved['seconds']
        m.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer'])
    for i in range(start,updates):
        p=panels[i%len(panels)];x=p.x[ids[i]];y=p.y[ids[i]]
        out=forward_episode(m,x);mask=y>=0
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(out[mask],y[mask])
        if not torch.isfinite(loss):raise FloatingPointError('training loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),3.,error_if_nonfinite=True)
        opt.step()
        if (i+1)%256==0 or i+1==updates:
            save_checkpoint(ck,dict(model=m.state_dict(),optimizer=opt.state_dict(),step=i+1,
                                    identity=identity,seconds=elapsed+time.perf_counter()-started))
            resource_guard(ART)
            if (ART/'STOP').exists():raise RuntimeError('STOP at checkpoint')
    snapshot(where/'model.json',m)
    put(final,dict(updates=updates,seconds=elapsed+time.perf_counter()-started,identity=list(identity)))
    return m

def parent_job(q):
    where=ART/'fits'/q['id']/'A'
    fit(Organism(seed(q['id'],'organism'),q['layout']),q,'A',where,256)
    return q['id']

def get_parent(q):
    return restore(ART/'fits'/q['id']/'A/model.json')[0]

def candidate(q,bank,index,task):
    m=get_parent(q);m.add_task(task,'A')
    if index>=0:
        triple=bank['triples'][index//3];arm=triple['arms'][index%3]
        m.install('Q1',arm['row'],seed=triple['init'])
    m.configure('isolate',task,'Q1')
    return m

def long_job(q):
    bank=load_json(path_for('banks',q));decision=load_json(path_for('decisions',q))
    for idx in sorted(set(decision['long'].values())|{-1}):
        where=ART/'fits'/q['id']/str(idx)
        m=fit(candidate(q,bank,idx,'B'),q,'B',where/'B',1024)
        m.add_task('C','A');m.configure('isolate','C')
        fit(m,q,'C',where/'C',256)
        fit(candidate(q,bank,idx,'O'),q,'O',where/'O',1024)
    return q['id']

def audit_job(q):
    assert (ART/'decision_seal.json').exists()
    path=path_for('audit',q)
    if path.exists():return load_json(path)
    decision=load_json(path_for('decisions',q))
    a=panel(q,'A','outer');c=panel(q,'C','outer');o=panel(q,'O','outer')
    test={str(d):panel(q,'B','outer',d) for d in (1,2,4)}
    parent=measure(get_parent(q),'A',a)['intact']['correct']
    out={}
    for idx in sorted(set(decision['long'].values())|{-1}):
        where=ART/'fits'/q['id']/str(idx)
        models={k:restore(where/k/'model.json')[0] for k in ('B','C','O')}
        results={k:measure(models['B'],'B',p,interventions=True) for k,p in test.items()}
        assert all(r['reset_exact_chance'] and r['sham_exact'] and r['swap_exact'] for r in results.values())
        out[str(idx)]=dict(B=results,A_after=measure(models['C'],'A',a)['intact']['correct'],
            C=measure(models['C'],'C',c)['intact']['correct'],
            B_after={k:measure(models['C'],'B',p)['intact']['final_correct'] for k,p in test.items()},
            original=measure(models['O'],'O',o,interventions=True),params=models['B'].parameters_count())
    return put(path,dict(query=q,initial_A=parent,results=out,long=decision['long']))
