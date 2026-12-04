from collections import Counter
import time
import torch
from galaxy4r1.programs import root, mutate, row_for, check
from neurodev_galaxy2.contracts import SearchStratum
from .common import ART, put, seed, settings, resource_guard
from .features import probe
from .library import decorate

def generate(q, kind, *, library=None, forbidden=(), cache=None):
    began=time.perf_counter();cache={} if cache is None else cache
    bank={}; rejects=Counter(); forbidden=set(forbidden)
    for attempt in range(settings()['bank_attempts']):
        if attempt%128==0: resource_guard(ART)
        rng=torch.Generator().manual_seed(seed(q['id'],'root',attempt))
        try:
            g=root(rng,q['layout'],SearchStratum.CROSS_CALL_STATE,768,'G1');edits=[]
            for _ in range((0,1,2,4)[attempt%4]):
                g,tr=mutate(g,rng,'G1','M1');edits.append(tr)
            trace=None
            if kind!='RAW' and attempt%2:
                if kind not in ('LIBRARY','SHUFFLED'):raise ValueError('factory kind')
                mrng=torch.Generator().manual_seed(seed(q['id'],'macro',attempt))
                g,trace=decorate(g,library,mrng,shuffle=kind=='SHUFFLED')
            row=row_for(g,lineage=q['id'],origin=dict(factory=kind,attempt=attempt,edits=edits,macro=trace))
            check(row);h=row['program_sha256']
            if h in forbidden: rejects['seen_training_or_calibration']+=1;continue
            if h in bank: rejects['duplicate']+=1;continue
            if h not in cache:cache[h]=probe(row)
            bank[h]=dict(id=h,program=row,features=cache[h])
        except (ValueError,TypeError,FloatingPointError) as e:
            rejects[type(e).__name__+':'+str(e)]+=1
        if len(bank)==settings()['bank_size']:break
    ordered=[bank[h] for h in sorted(bank)]
    return dict(query=q,kind=kind,bank=ordered,attempts=attempt+1,rejected=dict(rejects),
                complete=len(ordered)==settings()['bank_size'],seconds=time.perf_counter()-began,
                live=sum(a['features']['live'] for a in ordered),
                macro_programs=sum(a['program']['origin']['macro'] is not None for a in ordered))

def stratified(bank, size, live_target, rng):
    n=len(bank);size=min(size,n)
    live=[i for i,a in enumerate(bank) if a['features']['live']]
    k=min(live_target,len(live),size)
    chosen=[live[i] for i in torch.randperm(len(live),generator=rng)[:k].tolist()]
    rest=[i for i in range(n) if i not in chosen];r=size-k
    chosen += [rest[i] for i in torch.randperm(len(rest),generator=rng)[:r].tolist()]
    remprob=r/(n-k) if n>k else 0.
    p={a['id']:(k/len(live)+(1-k/len(live))*remprob if i in live else remprob)
       for i,a in enumerate(bank)}
    return chosen,p

def menu(q, bank, retriever, predictions=None, *, training=False, factory='RAW'):
    rng=torch.Generator().manual_seed(seed(q['id'],'menu',factory,retriever,'train' if training else 'eval'))
    size=settings()['train_menu' if training else 'eval_menu']
    if retriever=='BASE':
        selected,prob=stratified(bank,size,8 if training else 3,rng)
    else:
        if predictions is None or len(predictions)!=len(bank):raise ValueError('scores')
        selected=sorted(range(len(bank)),key=lambda i:(-predictions[i],bank[i]['id']))[:min(4,len(bank))]
        rest=[i for i in range(len(bank)) if i not in selected]
        random_count=min(size-len(selected),len(rest))
        prob={a['id']:1. if i in selected else random_count/len(rest) for i,a in enumerate(bank)}
        selected += [rest[i] for i in torch.randperm(len(rest),generator=rng)[:random_count].tolist()]
    return dict(ids=['NOOP']+[bank[i]['id'] for i in selected],inclusion_probabilities=prob,
                retriever=retriever,factory=factory,scores=predictions,
                planned=size+1,missing=max(0,size-len(selected)),selection_uses_outer=False)
