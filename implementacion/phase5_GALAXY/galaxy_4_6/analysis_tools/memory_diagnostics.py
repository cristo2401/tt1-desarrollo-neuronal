"""Post-hoc, read-only causal checks of the already trained sealed controls."""
import concurrent.futures as cf
import multiprocessing as mp
import numpy as np
import torch
from galaxy46.common import OUT,put,seed,initialize_worker
from galaxy46.diagnostics import Expert
from galaxy46.experiment import panels
from galaxy4r1.runtime import Carrier
from galaxy4r1.probes import memory_probe
from neurodev_galaxy2.durability import load_json,load_checkpoint
from neurodev_galaxy2.twins import module_sha256

def job(r):
    initialize_worker('cpu');q=r['query'];k=r['kind'];n=r['train_n']
    folder=OUT/'diagnostics'/q['id']/k/str(n)
    ck=load_checkpoint(folder/'horizon_1024.json',device=torch.device('cpu'))
    model=Carrier.from_description(ck['description']) if k=='DSL_WITNESS' else Expert(k,q['layout'],seed(q['id'],k,'init'))
    model.load_state_dict(ck['model']);before=module_sha256(model);d=panels(q,outer=True,train_n=n)['b_eval']
    if k=='DSL_WITNESS':
        p=memory_probe(model,d,slot=None);natural=p['second_natural']['accuracy'];reset=p['second_reset']['accuracy']
        perm=float(np.mean([x['accuracy'] for x in p['second_permuted']]))
    else:
        x,y,_=d.tensors();x=x.reshape(-1,2,8,48);y=y.reshape(-1,2)
        with torch.inference_mode():
            _,state,_=model(x[:,0],{});z,_,_=model(x[:,1],state);zz,_,_=model(x[:,1],{})
            natural=float((z.argmax(-1)==y[:,1]).float().mean());reset=float((zz.argmax(-1)==y[:,1]).float().mean())
            values=[]
            for i in range(8):
                order=torch.arange(len(x)).roll(max(1,(i+1)*len(x)//9));s={k:v[order] for k,v in state.items()}
                z,_,_=model(x[:,1],s);values.append(float((z.argmax(-1)==y[:,1]).float().mean()))
            perm=float(np.mean(values))
    assert module_sha256(model)==before
    return {'context':q['id'],'mechanism':q['mechanism'],'kind':k,'n':n,'second_natural_percent':100*natural,
        'natural_minus_reset_pp':100*(natural-reset),'natural_minus_permuted_pp':100*(natural-perm)}

if __name__=='__main__':
    rows=[r for r in load_json(OUT/'diagnostics.json')['rows'] if r['query']['mechanism'].endswith('EPISODIC')]
    with cf.ProcessPoolExecutor(max_workers=12,mp_context=mp.get_context('spawn')) as ex:measured=list(ex.map(job,rows))
    means={}
    for r in measured:
        key=r['mechanism']+'/'+r['kind']+'/'+str(r['n'])
        rs=[x for x in measured if x['mechanism']==r['mechanism'] and x['kind']==r['kind'] and x['n']==r['n']]
        means[key]={k:float(np.mean([x[k] for x in rs])) for k in ('second_natural_percent','natural_minus_reset_pp','natural_minus_permuted_pp')}
    value={'scope':'posthoc diagnostic, frozen weights, zero training, no search access','rows':measured,'means':means}
    put(OUT/'diagnostic_memory.json',value)
    for k,v in means.items():
        if '/4096' in k:print(k,v)
