"""External outcomes: never mounted in the scientific worker."""
import concurrent.futures as cf
import multiprocessing as mp
import sys,time
from pathlib import Path
import torch
from torch import nn
from galaxy52.runtime import restore
from galaxy52.training import measure
from neurodev_galaxy2.durability import load_json
from .common import ART,OUT,design,settings,put,initialize_worker,POLICIES,CONTINUOUS,file_sha256,seed
from .data import paired,local,original,panel
from .training import fit
from .statistics import interval,stratified

def outer(q,task,delay=1):
    if not (OUT/'decision_seal.json').exists():raise RuntimeError('unsealed decisions')
    if task=='B':return paired(q,'outer',settings()['outer_pairs'],delay)
    if task in ('A','C'):return local(q,task,'outer')
    if task=='O':return original(q,'outer')
    raise ValueError('task')

class PositiveGRU(nn.Module):
    """Audit-only conventional control, inaccessible to search and meta learning."""
    def __init__(self,q):
        super().__init__();self.q=q;self.active_task='B'
        with torch.random.fork_rng():
            torch.manual_seed(seed(q['id'],'positive_gru'))
            hidden,channels=(16,48) if q['layout']=='SET' else (4,384)
            self.cell=nn.GRUCell(channels,hidden);self.readout=nn.Linear(hidden,2)
    def description(self):return dict(schema='G52R2_AUDIT_ONLY_GRU',query=self.q)
    def forward(self,tokens,state=None):
        x=tokens.mean(1) if self.q['layout']=='SET' else tokens.flatten(1)
        h=self.cell(x,(state or {}).get('public',{}).get('h'))
        return self.readout(h),dict(public=dict(h=h),private={}),1

def positive(q):
    directory=OUT/'positive_controls'/q['id'];path=directory/'result.json'
    if path.exists():return load_json(path)
    m=PositiveGRU(q)
    r=fit(m,'B',panel(q,'B','train'),{d:panel(q,'B','inner',d) for d in (1,2)},
          updates=settings()['updates'],stream=seed(q['id'],'B_stream'),directory=directory,
          alternate=panel(q,'B','train',2))
    return put(path,dict(fit=r,parameters=sum(p.numel() for p in m.parameters()),
                         metrics={str(d):measure(m,'B',outer(q,'B',d),interventions=True) for d in (1,2,4)}))

def context(q):
    initialize_worker('cpu');path=OUT/'contexts'/f"{q['id']}.json"
    if path.exists():return load_json(path)
    r=load_json(ART/'contexts'/f"{q['id']}.json")
    panels={d:outer(q,'B',d) for d in (1,2,4)};candidates={}
    # Counterfactual menu ceilings are diagnostic only, after decisions are sealed.
    for h,c in r['candidates'].items():
        if c['status']!='COMPLETE':
            candidates[h]=dict(status=c['status']);continue
        m,_=restore(c['fit']['checkpoint'])
        candidates[h]={str(d):measure(m,'B',p,interventions=h in r['selected'].values()) for d,p in panels.items()}
    trajectories={};bridges={}
    parent,_=restore(r['parent']['fit']['checkpoint'])
    initial_A=measure(parent,'A',outer(q,'A'))
    for name,t in r['continuations'].items():
        m,_=restore(t['final'])
        trajectories[name]=dict(A=measure(m,'A',outer(q,'A')),C=measure(m,'C',outer(q,'C')),
                                B={str(d):measure(m,'B',p,interventions=True) for d,p in panels.items()})
    for name,b in r['bridges'].items():
        m,_=restore(b['fit']['checkpoint']);bridges[name]=measure(m,'O',outer(q,'O'),interventions=True)
    return put(path,dict(query=q,candidates=candidates,selected=r['selected'],initial_A=initial_A,
                         trajectories=trajectories,bridges=bridges,positive=positive(q)))

def count(r,policy,delay,mode='intact'):
    return r['candidates'][r['selected'][policy]][str(delay)][mode]['final_correct']

def score(r,policy):return count(r,policy,1)+count(r,policy,2)

def summarize():
    records=[load_json(OUT/'contexts'/f"{q['id']}.json") for q in design('EVAL')]
    n=2*settings()['outer_pairs'];families={}
    for layout in ('SET','GRID'):
        rr=[r for r in records if r['query']['layout']==layout];policies={}
        for policy in POLICIES:
            d={str(delay):interval([count(r,policy,delay) for r in rr],n,tag=(layout,policy,delay)) for delay in (1,2,4)}
            d['primary']=interval([score(r,policy) for r in rr],2*n,tag=(layout,policy,'primary'))
            d['reset_drop']=interval([score(r,policy)-count(r,policy,1,'reset')-count(r,policy,2,'reset') for r in rr],2*n,tag=(layout,policy,'reset'))
            d['permute_drop']=interval([score(r,policy)-count(r,policy,1,'permute')-count(r,policy,2,'permute') for r in rr],2*n,tag=(layout,policy,'permute'))
            d['contexts_at_least_80']=sum(score(r,policy)>=.8*2*n for r in rr)
            if policy in CONTINUOUS:
                d['A_retention']=interval([r['trajectories'][policy]['A']['intact']['correct']-r['initial_A']['intact']['correct'] for r in rr],1024,tag=(layout,policy,'A'))
                d['B_retention']=interval([sum(r['trajectories'][policy]['B'][str(t)]['intact']['final_correct'] for t in (1,2))-score(r,policy) for r in rr],2*n,tag=(layout,policy,'B'))
                d['bridge_gain']=interval([r['bridges'][policy]['intact']['final_correct']-r['bridges']['NOOP']['intact']['final_correct'] for r in rr],512,tag=(layout,policy,'bridge'))
            policies[policy]=d
        families[layout]=policies
    comparisons={}
    contrasts=[('dictionary','RAW_SPARSE','RAW_DIRECT'),('library_order','LIBRARY_BASE','SHUFFLED_BASE'),
               ('combined','LIBRARY_SPARSE','RAW_BASE')]
    for name,a,b in contrasts:
        values={layout:[score(r,a)-score(r,b) for r in records if r['query']['layout']==layout] for layout in ('SET','GRID')}
        r=stratified(values,2*n,tag=name)
        comparisons[name]=dict(**r,a=a,b=b,positive=r['ci'][0]>0 and r['mean']>=.02,
            families={k:interval(v,2*n,tag=(name,k)) for k,v in values.items()})
    invariants=True
    for r in records:
        for h in set(r['selected'].values()):
            for d in ('1','2','4'):
                m=r['candidates'][h][d]
                invariants &= m['sham_exact'] and m['swap_exact'] and m['reset_exact_chance']
    completeness={}
    for policy in POLICIES:
        planned=completed=0
        for q in design('EVAL'):
            r=load_json(ART/'contexts'/f"{q['id']}.json");mm=r['menus'][policy]
            planned+=mm['planned'];completed+=sum(r['candidates'][h]['status']=='COMPLETE' for h in mm['ids'])
        completeness[policy]=dict(planned=planned,completed=completed,fraction=completed/planned)
    adoption=comparisons['combined']['positive'] and invariants and completeness['LIBRARY_SPARSE']['fraction']>=.9
    for layout in families:
        p=families[layout]['LIBRARY_SPARSE']
        adoption &= p['A_retention']['ci'][0]>=-.02 and p['B_retention']['ci'][0]>=-.02 and p['reset_drop']['ci'][0]>.10
    return put(OUT/'summary.json',dict(families=families,primary_contrasts=comparisons,
                completeness=completeness,invariants=bool(invariants),combined_adoption_gate=bool(adoption),
                phase5_closed=False,external_contexts=len(records)))

def main():
    seal=load_json(OUT/'decision_seal.json')
    for p,h in seal['files'].items():assert file_sha256(Path(p))==h,p
    began=time.perf_counter()
    with cf.ProcessPoolExecutor(max_workers=settings()['workers'],mp_context=mp.get_context('spawn')) as ex:
        for r in ex.map(context,design('EVAL')):print(dict(context=r['query']['id'],audited=True),flush=True)
    r=summarize();print(dict(seconds=time.perf_counter()-began,invariants=r['invariants'],
                            contrasts={k:v['positive'] for k,v in r['primary_contrasts'].items()}),flush=True)

if __name__=='__main__':main()
