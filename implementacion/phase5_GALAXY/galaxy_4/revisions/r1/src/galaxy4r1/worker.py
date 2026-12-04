"""Scientific coordinator. Entry point requires the physically isolated launcher."""
import concurrent.futures as cf
import multiprocessing as mp
import os
import time
from pathlib import Path

from neurodev_galaxy2.durability import load_json
from .common import ART,put,require,session,guard
from .catalog import prepare,prepare_bank,query
from .experiment import parent_job,parent_path,arm_job,control_specs
from .search import search_job,FACTORS


def dispatch(fn,tasks,workers,stop,label):
    if not tasks:return True
    with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        iterator=iter(tasks);pending={};done=0;exhausted=False
        while pending or not exhausted:
            if stop():exhausted=True
            while not exhausted and len(pending)<workers:
                guard()
                try:item=next(iterator)
                except StopIteration:exhausted=True;break
                pending[pool.submit(fn,item)]=item
            if not pending:break
            ready,_=cf.wait(pending,timeout=1,return_when=cf.FIRST_COMPLETED)
            for future in ready:
                future.result();del pending[future];done+=1
                if done==1 or done%24==0 or done==len(tasks):print(f'{label}: {done}/{len(tasks)}',flush=True)
        return done==len(tasks)


def bank(seconds):
    require('A');bank=prepare_bank();blocks=bank['blocks']
    bench=load_json(ART/'hardware_benchmark.json');device=bench['selected']['device'];workers=bench['selected']['workers']
    if not bench['fits_budget_with_margin']:raise RuntimeError('B exceeds estimated budget; no partial-prefix science')
    with session('B',seconds) as stop:
        parents=[(b,query(b,i),device) for b in blocks for i in range(2) if not(parent_path(query(b,i))/'result.json').exists()]
        if not dispatch(parent_job,parents,workers,stop,'B parents'):return {'status':'PAUSED'}
        jobs={};refs=[]
        for b in blocks:
            for init in range(2):
                q=query(b,init);parent=load_json(parent_path(q)/'result.json')
                base=ART/'bank'/b['id']/f'init_{init}'
                if parent['qualified']:
                    jobs[str(base/'NOOP')]=(q,None,str(base/'NOOP'),device,None,1024,None)
                for item in [x for x in bank['attempts'] if x['block']==b['id']]:
                    row=item['program'];path=base/item['grammar']/f"candidate_{item['index']:02d}"
                    record={'block':b['id'],'query':q,'grammar':item['grammar'],'index':item['index'],
                            'program':row,'path':str(path/'Q'),'noop':str(base/'NOOP'),'controls':{},
                            'reason':item['reason'],'qualified_parent':parent['qualified']}
                    if row is not None and parent['qualified']:
                        jobs[str(path/'Q')]=(q,row,str(path/'Q'),device,None,1024,None)
                        for label,count in control_specs(row).items():
                            if count is None:record['controls'][label]=None;continue
                            p=path/f'STATIC_{count}';record['controls'][label]=str(p)
                            jobs[str(p)]=(q,row,str(p),device,count,1024,None)
                    refs.append(record)
        put(ART/'references_B.json',{'references':refs,'planned_attempt_init_rows':768,'unique_execution_paths':len(jobs)})
        jobs=[j for p,j in jobs.items() if not(Path(p)/'result_1024.json').exists()]
        if not dispatch(arm_job,jobs,workers,stop,'B fits'):return {'status':'PAUSED'}
        return put(ART/'completed_B.json',{'status':'COMPUTE_COMPLETE','blocks':12,'device':device,'workers':workers,
                    'outer_analysis_pending':True})


def development(seconds):
    require('A');require('B');blocks=prepare('C')['blocks']
    bench=load_json(ART/'hardware_benchmark.json');device=bench['selected']['device'];workers=bench['selected']['workers']
    with session('C',seconds) as stop:
        parents=[(b,query(b),device) for b in blocks if not(parent_path(query(b))/'result.json').exists()]
        if not dispatch(parent_job,parents,workers,stop,'C parents'):return {'status':'PAUSED'}
        noops=[(query(b),None,str(ART/'search'/b['id']/'NOOP'),device,None,512,None) for b in blocks
               if load_json(parent_path(query(b))/'result.json')['qualified'] and not(ART/'search'/b['id']/'NOOP'/'result_512.json').exists()]
        if not dispatch(arm_job,noops,workers,stop,'C shared NOOP'):return {'status':'PAUSED'}
        jobs=[(b,f,'walk',device) for b in blocks for f in FACTORS if not(ART/'search'/b['id']/'walk'/f/'selection.json').exists()]
        if not dispatch(search_job,jobs,workers,stop,'C searches'):return {'status':'PAUSED'}
        return put(ART/'completed_C.json',{'status':'COMPUTE_COMPLETE','blocks':12,'searches':96,'device':device,
                    'outer_analysis_pending':True})


def confirmation(seconds):
    require('C');chosen=load_json(ART/'chosen_correction.json')['factor']
    if chosen not in ('G1M0F0','G0M1F0','G0M0F1'):raise ValueError('not a minimal correction')
    # Freeze a deterministic inner-only reuse policy before constructing any D panels.
    reuse_path=ART/'D_reuse_policy.json'
    if not reuse_path.exists():
        candidates=[]
        for b in load_json(ART/'catalog_C.json')['blocks']:
            s=load_json(ART/'search'/b['id']/'walk'/'G0M0F0'/'selection.json')
            if s['champion']:candidates.append({'block':b['id'],'layout':b['layout'],**s['champion']})
        put(reuse_path,{'candidates':candidates,'rule':'maximum inner among layout/resource compatible C baseline champions; block ID tie','D_labels_used':False})
    reuse=load_json(reuse_path)['candidates'];blocks=prepare('D')['blocks']
    bench=load_json(ART/'hardware_benchmark.json');device=bench['selected']['device'];workers=bench['selected']['workers']
    from .common import settings
    from .programs import check
    def transfer_queries(b):
        return [query(b,i,mechanism=m,site=s,role='transfer') for m in settings()['pilot_mechanisms'][b['layout']]
                for i in range(2) for s in ('PRE_BODY','POST_BODY')]
    def source_factor(f,m):return 'G0M0F0' if m=='uniform' and chosen=='G0M1F0' else f
    with session('D',seconds) as stop:
        parents={}
        for b in blocks:
            for q in [query(b),*transfer_queries(b)]:
                if not(parent_path(q)/'result.json').exists():parents[str(parent_path(q))]=(b,q,device)
        if not dispatch(parent_job,list(parents.values()),workers,stop,'D parents'):return {'status':'PAUSED'}
        noops=[(query(b),None,str(ART/'search'/b['id']/'NOOP'),device,None,512,None) for b in blocks
               if load_json(parent_path(query(b))/'result.json')['qualified'] and not(ART/'search'/b['id']/'NOOP'/'result_512.json').exists()]
        if not dispatch(arm_job,noops,workers,stop,'D shared NOOP'):return {'status':'PAUSED'}
        searches={}
        for b in blocks:
            for method in ('walk','uniform','map'):
                for factor in ('G0M0F0',chosen):
                    f=source_factor(factor,method);p=ART/'search'/b['id']/method/f/'selection.json'
                    if not p.exists():searches[str(p)]=(b,f,method,device)
        if not dispatch(search_job,list(searches.values()),workers,stop,'D searches'):return {'status':'PAUSED'}
        jobs={};refs=[]
        for b in blocks:
            choices=[]
            for method in ('walk','uniform','map'):
                for factor in ('G0M0F0',chosen):
                    f=source_factor(factor,method);s=load_json(ART/'search'/b['id']/method/f/'selection.json')
                    for role in ('champion','nonchampion'):
                        choices.append({'method':method,'factor':factor,'source_factor':f,'role':role,
                                        'program':None if s[role] is None else s[role]['program']})
            eligible=[]
            for x in reuse:
                if x['layout']!=b['layout']:continue
                try:check(x['program'],b['target'])
                except ValueError:continue
                eligible.append(x)
            recovered=min(eligible,key=lambda x:(-x['final_inner'],x['block'])) if eligible else None
            choices.append({'method':'recovered','factor':'C_G0M0F0','source_factor':'C_G0M0F0','role':'champion',
                            'program':None if recovered is None else recovered['program']})
            for q in transfer_queries(b):
                from .catalog import key
                base=ART/'transfer'/key(q);qualified=load_json(parent_path(q)/'result.json')['qualified']
                if qualified:jobs[str(base/'NOOP')]=(q,None,str(base/'NOOP'),device,None,256,None)
                for c in choices:
                    p=base/c['method']/c['source_factor']/c['role'];row=c['program']
                    ref={**c,'block':b['id'],'query':q,'path':str(p/'Q'),'noop':str(base/'NOOP'),
                         'controls':{},'qualified_parent':qualified}
                    if row is not None and qualified:
                        jobs[str(p/'Q')]=(q,row,str(p/'Q'),device,None,256,None)
                        for label,count in control_specs(row).items():
                            ref['controls'][label]=None if count is None else str(p/f'STATIC_{count}')
                            if count is not None:jobs[ref['controls'][label]]=(q,row,ref['controls'][label],device,count,256,None)
                    refs.append(ref)
        put(ART/'references_D.json',{'references':refs,'contexts':192,'chosen':chosen,'unique_execution_paths':len(jobs)})
        tasks=[j for p,j in jobs.items() if not(Path(p)/'result_256.json').exists()]
        if not dispatch(arm_job,tasks,workers,stop,'D transfer fits'):return {'status':'PAUSED'}
        return put(ART/'completed_D.json',{'status':'COMPUTE_COMPLETE','blocks':24,'device':device,'outer_analysis_pending':True})


def main():
    import argparse,json
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('B','C','D'));parser.add_argument('--seconds',type=int,default=7200)
    args=parser.parse_args()
    if os.environ.get('GALAXY4_R1_ISOLATED')!='1':raise RuntimeError('use the isolation launcher')
    result={'B':bank,'C':development,'D':confirmation}[args.stage](args.seconds)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
