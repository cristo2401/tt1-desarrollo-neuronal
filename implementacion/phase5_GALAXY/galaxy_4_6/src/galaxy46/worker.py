import os
import sys
import time
import concurrent.futures as cf
import multiprocessing as mp
import torch
from galaxy45.experiment import metric,response
from galaxy45.construction import features as old_features
from galaxy45.learning import load_model as old_model
from galaxy4dna.learning import load_policy
from galaxy4dna.construction import action_features
from neurodev_galaxy2.durability import load_json,save_json,worker_lock
from .common import ART,KINDS,put,settings,seed,design,guard,initialize,verify
from .construction import menu,pool
from .experiment import parent_job,arm_job,path_for,result
from .learning import fit_models,verify_models,scores

BEGAN=0.;PREVIOUS=0.
def check_stop():
    guard()
    if PREVIOUS+time.perf_counter()-BEGAN>settings()['max_seconds']:raise RuntimeError('time budget reached; resumable')

def parallel(fn,jobs):
    jobs=list(jobs)
    with cf.ProcessPoolExecutor(max_workers=12,mp_context=mp.get_context('spawn')) as ex:
        fs=[ex.submit(fn,j) for j in jobs];out=[]
        for i,f in enumerate(cf.as_completed(fs),1):
            out.append(f.result())
            if i%48==0 or i==len(fs):print(f'{fn.__name__}: {i}/{len(fs)}',flush=True);check_stop()
    return out

def parents(split):
    path=ART/f'parents_{split}.json'
    if not path.exists():
        rs=parallel(parent_job,design(split));ids=sorted(r['query']['id'] for r in rs if r['qualified'])
        put(path,{'qualified_ids':ids,'total':len(rs),'coverage':len(ids)/len(rs)})
    r=load_json(path);ps=[load_json(ART/'parents'/i/'result.json') for i in r['qualified_ids']]
    if r['coverage']<.9 or len({p['query']['mechanism'] for p in ps})!=6:raise RuntimeError('parent qualification coverage failed')
    return ps

def unique_jobs(jobs):
    return list({str(path_for(*j)[0]):j for j in jobs}.values())

def pool_job(p):return pool(p)

def collect(split):
    ps=parents(split);parallel(pool_job,ps);jobs=[]
    for p in ps:
        b=pool(p)
        for a in [b['NOOP']]+b['LOCAL']+b['DIVERSE']:jobs.append((p['query'],a,'probe',256,None))
    parallel(arm_job,unique_jobs(jobs))
    if split=='evaluation':decide(ps)
    jobs=[]
    for p in ps:
        b=pool(p)
        for a in [b['NOOP']]+b['LOCAL']+b['DIVERSE']:jobs.append((p['query'],a,'final',512,None))
    if split=='evaluation':
        for r in load_json(ART/'decisions_evaluation.json')['rows']:
            if r['method']=='FUNCTIONAL' and r['action']['program'] is not None:
                p=next(p for p in ps if p['query']['id']==r['context']);a=r['action']
                jobs.append((p['query'],a,'final',512,a['program']['cost']['resident_parameters']))
    parallel(arm_job,unique_jobs(jobs));put(ART/f'complete_{split}.json',{'complete':True,'blocks':len(ps)})

def decide(ps):
    verify_models();rows=[]
    for p in ps:
        q=p['query'];b=pool(p)
        for factory in ('LOCAL','DIVERSE'):
            aa=[b['NOOP']]+b[factory]
            for k in (*KINDS,'BEST256','SIZE','RANDOM'):
                if k in KINDS:values=scores(p,aa,k,b['NOOP']);i=max(range(len(aa)),key=lambda j:values[j])
                elif k=='BEST256':values=[metric(result(q,a,'probe',256),256) for a in aa];i=max(range(len(aa)),key=lambda j:values[j])
                elif k=='SIZE':values=[0 if a['program'] is None else a['program']['cost']['resident_parameters'] for a in aa];i=max(range(len(aa)),key=lambda j:values[j])
                else:values=[];i=int(torch.randint(len(aa),(1,),generator=torch.Generator().manual_seed(seed(q['id'],factory,'random'))))
                rows.append({'context':q['id'],'factory':factory,'method':k,'action':aa[i],'scores':values,
                    'logical_updates':9*256+512,'selection_uses_outer':False})
    return put(ART/'decisions_evaluation.json',{'rows':rows,'models_sealed':True,'finals_not_used':True})

def inherited(parent,s,sample=False):
    aa=menu(parent)['actions'];m=load_policy('B',s,'SUP_EQUAL')
    a=torch.tensor([action_features(x) for x in aa]);c=torch.tensor(parent['context']).expand(len(aa),-1)
    with torch.no_grad():v=m(a,c)
    if not sample:return aa[int(v.argmax())]
    probs=.8*torch.softmax(v/.2,0)+.2/len(aa)
    rng=torch.Generator().manual_seed(seed(parent['query']['id'],s,'independent'))
    return aa[int(torch.multinomial(probs,1,generator=rng))]

def replicate():
    ps=parents('replication');initial=[];jobs=[]
    for p in ps:
        q=p['query'];no=menu(p)['actions'][0]
        jobs.append((q,no,'probe',256,None))
        for s in (4501,4502,4503):
            first=inherited(p,s);ind=inherited(p,s,True)
            initial.append({'context':q['id'],'seed':s,'first':first,'independent':ind})
            jobs.append((q,first,'probe',256,None))
    put(ART/'replication_initial.json',{'rows':initial});parallel(arm_job,unique_jobs(jobs));proposals=[];jobs=[]
    for p in ps:
        q=p['query'];no=menu(p)['actions'][0]
        for r in [r for r in initial if r['context']==q['id']]:
            first=r['first'];obs=response(result(q,first,'probe',256),result(q,no,'probe',256),256,first)
            aa=menu(p,first)['actions']
            for kind in ('FULL','BLIND','INDEPENDENT'):
                if kind=='INDEPENDENT':second=r['independent']
                else:
                    x=torch.tensor([old_features(p,first,a,obs,kind) for a in aa]);m=old_model(kind,r['seed'])
                    with torch.no_grad():v=m(x)
                    second=aa[int(v.argmax())]
                proposals.append({**r,'method':kind,'second':second});jobs.append((q,second,'probe',256,None))
    put(ART/'replication_proposals.json',{'rows':proposals});parallel(arm_job,unique_jobs(jobs));decisions=[];jobs=[]
    for p in ps:
        q=p['query'];no=menu(p)['actions'][0]
        for r in [r for r in proposals if r['context']==q['id']]:
            aa=[no,r['first'],r['second']];a=max(aa,key=lambda a:metric(result(q,a,'probe',256),256))
            decisions.append({'context':q['id'],'seed':r['seed'],'method':r['method'],'action':a,'logical_updates':1024})
            jobs.append((q,a,'final',256,None))
    put(ART/'decisions_replication.json',{'rows':decisions});parallel(arm_job,unique_jobs(jobs))
    put(ART/'complete_replication.json',{'complete':True,'blocks':len(ps)})

def main(stage):
    global BEGAN,PREVIOUS
    if os.environ.get('GALAXY46_ISOLATED')!='1':raise RuntimeError('scientific sandbox required')
    initialize();guard();BEGAN=time.perf_counter()
    path=ART/'sessions.json';sessions=load_json(path) if path.exists() else {'rows':[]}
    # An interrupted session is charged its last recorded live duration, plus its full allowance if unclosed.
    PREVIOUS=sum(r.get('seconds',settings()['max_seconds']) for r in sessions['rows'])
    if (ART/'diagnostic_budget.json').exists():PREVIOUS+=load_json(ART/'diagnostic_budget.json')['seconds']
    with worker_lock(ART/'.campaign.lock'):
        r={'stage':stage,'started_unix':time.time()};sessions['rows'].append(r);save_json(path,sessions)
        try:
            check_stop()
            if stage in ('train','evaluation'):
                if stage=='evaluation':verify_models()
                collect(stage)
            elif stage=='fit':fit_models(check_stop)
            elif stage=='replication':replicate()
            else:raise ValueError(stage)
            r['complete']=True
        finally:r['seconds']=time.perf_counter()-BEGAN;save_json(path,sessions)

if __name__=='__main__':main(sys.argv[1])
