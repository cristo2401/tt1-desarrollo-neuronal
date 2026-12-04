"""Auditor-only human controls. Never mounted in the scientific sandbox."""
import time
import concurrent.futures as cf
import multiprocessing as mp
import torch
from torch import nn
from galaxy35.training import fit,measure
from galaxy4r1.runtime import Carrier
from galaxy4r1.programs import Genome,row_for
from neurodev_galaxy2.generation import Gene,GeneKind as K,ProgramGenome
from neurodev_galaxy2.contracts import SearchStratum as S
from neurodev_galaxy2.r2_api import Layout
from neurodev_galaxy2.durability import load_json,load_checkpoint,worker_lock
from .common import ART,OUT,put,seed,design,initialize_worker,settings,verify,guard
from .experiment import panels

class Expert(nn.Module):
    def __init__(self,kind,layout,s):
        super().__init__();self.kind=kind;self.layout=layout;self.s=s;self.gates=nn.ParameterDict()
        width=48 if kind=='MEAN' or layout=='SET' else 384
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(s)
            if kind=='RECURRENT':self.body=nn.GRUCell(width,64)
            else:self.body=nn.Sequential(nn.Linear(width,64),nn.Tanh())
            self.readout=nn.Linear(64,2)
    def description(self):return {'kind':self.kind,'layout':self.layout,'seed':self.s}
    def forward(self,x,state=None):
        value=x.mean(1) if self.kind=='MEAN' or self.layout=='SET' else x.flatten(1)
        if self.kind=='RECURRENT':
            h=self.body(value,None if not state else state.get('h'));return self.readout(h),{'h':h},1
        return self.readout(self.body(value)),{},0

def human_witness(q):
    episodic=q['mechanism'].endswith('EPISODIC')
    if episodic:genes=(Gene(K.LINEAR,8),Gene(K.ADD_STATE),Gene(K.WRITE_STATE))
    elif q['layout']=='SET':genes=(Gene(K.LINEAR,8),Gene(K.ADD_INPUT))
    else:genes=(Gene(K.SHIFT,-1),Gene(K.LINEAR,8),Gene(K.ADD_INPUT))
    g=ProgramGenome(Layout(q['layout']),S.CROSS_CALL_STATE if episodic else S.STATELESS,genes)
    edges=tuple(('TANH',) if x.kind==K.LINEAR else () for x in genes)
    return row_for(Genome(g,edges),lineage='sealed_human',origin={'search_forbidden':True})

def job(payload):
    q,kind,n=payload;initialize_worker('cpu');folder=OUT/'diagnostics'/q['id']/kind/str(n);out=folder/'result.json'
    if out.exists():return load_json(out)
    with worker_lock(folder/'.lock'):
        d=panels(q,outer=True,train_n=n)
        if kind=='DSL_WITNESS':
            model=Carrier(seed(q['id'],'witness_host'),layout=q['layout']).install('Q',human_witness(q),seed=seed(q['id'],'witness_Q'))
        else:model=Expert(kind,q['layout'],seed(q['id'],kind,'init'))
        tr=fit(model,d['b_train'],d['b_qual'],updates=1024,seed=seed(q['id'],'diagnostic_schedule'),directory=folder,
            cfg=settings(),horizons=[256,1024])
        metrics={}
        for h in (256,1024):
            ck=load_checkpoint(folder/f'horizon_{h}.json',device=torch.device('cpu'));model.load_state_dict(ck['model'])
            metrics[str(h)]={'inner':measure(model,d['b_qual'],torch.device('cpu')),
                'outer':measure(model,d['b_eval'],torch.device('cpu')),'train':measure(model,d['b_train'],torch.device('cpu'))}
        return put(out,{'query':q,'kind':kind,'train_n':n,'parameters':sum(p.numel() for p in model.parameters()),
            'measurements':metrics,'seconds':tr['seconds'],'updates':1024,'panels':{k:v.manifest() for k,v in d.items()},
            'human_control_only':True,'parameter_matched':False})

def run():
    verify();guard()
    if (OUT/'diagnostics.json').exists():return load_json(OUT/'diagnostics.json')
    start=time.perf_counter();jobs=[(q,k,n) for q in design('diagnostic') for k in ('MEAN','ORDERED','RECURRENT','DSL_WITNESS') for n in (512,4096)]
    with cf.ProcessPoolExecutor(max_workers=12,mp_context=mp.get_context('spawn')) as ex:
        rows=[]
        for i,r in enumerate(ex.map(job,jobs),1):
            rows.append(r)
            if i%12==0:print(f'diagnostic {i}/{len(jobs)}',flush=True);guard()
    seconds=time.perf_counter()-start
    put(ART/'diagnostic_budget.json',{'seconds':seconds,'outcomes_exported':False})
    return put(OUT/'diagnostics.json',{'rows':rows,'session_seconds':seconds,'search_access':False})
