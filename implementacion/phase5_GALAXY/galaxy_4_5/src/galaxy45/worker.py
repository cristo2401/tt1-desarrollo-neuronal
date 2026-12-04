"""Prospective bounded refinement; this process has no exterior outcome access."""
import argparse
import concurrent.futures as cf
import multiprocessing as mp
import os
import signal
import time
from pathlib import Path
import numpy as np
import torch
from neurodev_galaxy2.durability import load_json,save_json,worker_lock
from neurodev_galaxy2.provenance import file_sha256
from .common import ART,TECH,SEEDS,KINDS,design,settings,seed,put,guard,initialize
from .construction import menu_for,admissible,validate
from .experiment import parent_job,arm_job,path_for,result,metric,response
from .learning import inherited_choice,training_rows,fit_model,choose_horizon,scored_candidates
from .reward import fit_reward


def menu_job(p):
    menu_for(p)
    return p['query']['id']


def material(split,pool,check_stop):
    rows=list(pool.map(parent_job,design(split)));qualified=[p for p in rows if p['qualified']]
    gate=len(qualified)/len(rows)>=.8 and len({p['query']['mechanism'] for p in qualified})==6
    put(ART/f'parents_{split}.json',{'queries':[r['query'] for r in rows],
        'qualified_ids':[p['query']['id'] for p in qualified],'fraction':len(qualified)/len(rows),'passed':gate})
    if not gate:raise RuntimeError('qualification coverage failed; no replacement')
    list(pool.map(menu_job,qualified));check_stop();return qualified


def dispatch(pool,jobs,check_stop):
    unique={str(path_for(*j)[0]):j for j in jobs};values=list(unique.values())
    for off in range(0,len(values),settings()['workers']):
        check_stop();list(pool.map(arm_job,values[off:off+settings()['workers']]))
    return len(unique)


def seal(name,kinds):
    paths=[p for k in kinds for p in (ART/'models'/k).rglob('*') if p.is_file()]
    return put(ART/(name+'.json'),{'files':{str(p):file_sha256(p) for p in sorted(paths)},
        'kinds':list(kinds),'seeds':list(SEEDS),'final_evaluation_seen':False})


def verify_models(name='model_seal'):
    r=load_json(ART/(name+'.json'))
    for p,h in r['files'].items():
        if file_sha256(Path(p))!=h:raise ValueError(f'frozen model changed: {p}')
    return r


def corpus(parents):
    path=ART/'corpus.json'
    if path.exists():return load_json(path)
    episodes=[]
    for ix,p in enumerate(parents):
        q=p['query'];menu=menu_for(p)['actions'];rng=torch.Generator().manual_seed(seed('corpus',q['id']))
        learned,_=inherited_choice(p,SEEDS[ix%3])
        uniform=menu[1+int(torch.randint(len(menu)-1,(),generator=rng))]
        for j,first in enumerate((learned,uniform)):
            local=menu_for(p,first)['actions'];n=min(settings()['successors_per_initial'],len(local)-1)
            indices=(torch.randperm(len(local)-1,generator=rng)[:n]+1).tolist()
            keep=next(a for a in local if a['id']==first['id'])
            seconds={a['id']:a for a in [local[0],keep]+[local[i] for i in indices]}
            for a in seconds.values():validate(p,a)
            episodes.append({'id':f'{q["id"]}:{j}','context':q['id'],'first':first,
                'first_origin':'inherited_SUP_EQUAL' if j==0 else 'uniform',
                'first_probability':1. if j==0 else 1/(len(menu)-1),
                'seconds':list(seconds.values()),'sampled_indices':indices,'menu_size':len(local),
                'conditional_probabilities':[1/(len(local)-1-i) for i in range(n)],
                'seconds_sampling':'uniform without replacement plus deterministic first/NOOP',
                'all_outcomes_unseen_at_commit':True})
    return put(path,{'episodes':episodes,'no_final_or_development_data':True})


def train(pool,check_stop):
    if (ART/'model_seal.json').exists():verify_models();return
    parents=material('train',pool,check_stop);byid={p['query']['id']:p for p in parents}
    episodes=corpus(parents)['episodes'];jobs=[]
    for e in episodes:
        q=byid[e['context']]['query']
        for a in [e['first']]+e['seconds']:
            jobs.extend((q,a,phase,256,None) for phase in ('probe','final'))
    print(f'Training corpus: {len(episodes)} episodes',flush=True)
    dispatch(pool,jobs,check_stop);h=choose_horizon();print(f'Probe horizon: {h["chosen"]}',flush=True)
    device=load_json(TECH/'benchmark.json')['selected']
    for kind in KINDS:
        rows=training_rows(kind)
        for s in SEEDS:
            print(f'Fit {kind} seed={s} on {device}, rows={len(rows)}',flush=True)
            fit_model(kind,s,rows,device,check_stop)
    seal('model_seal',KINDS)


def initial_plans(parents,split):
    path=ART/f'initial_plans_{split}.json'
    if path.exists():return load_json(path)['rows']
    rows=[]
    for p in parents:
        for s in SEEDS:
            for fixed in (False,True):
                first,_=inherited_choice(p,s,fixed=fixed)
                independent,prob=inherited_choice(p,s,sample=True,fixed=fixed)
                local=menu_for(p,first)['actions'];ids=admissible(local,fixed)
                rng=torch.Generator().manual_seed(seed('local_random',p['query']['id'],s,fixed))
                random=local[ids[int(torch.randint(len(ids),(),generator=rng))]]
                rows.append({'context':p['query']['id'],'seed':s,'fixed':fixed,'first':first,
                    'independent':independent,'independent_probability':prob,'random':random,
                    'random_probability':1/len(ids),'first_probe_unseen_at_commit':True})
    put(path,{'rows':rows,'sampling_namespace':settings()['namespace']});return rows


def choose_final(q,first,second,noop,h,conservation=False):
    # Explicit tie priority NOOP -> first -> second; no failed candidate is eligible.
    actions=list({a['id']:a for a in (noop,first,second)}.values())
    valid=[a for a in actions if not result(q,a,'probe',h)['failure']]
    if not valid:raise RuntimeError('no finite finalist')
    if conservation:
        floor=metric(result(q,noop,'probe',h),h)-settings()['conservation_B_tolerance']
        valid=[a for a in valid if metric(result(q,a,'probe',h),h)>=floor]
        return max(valid,key=lambda a:(metric(result(q,a,'probe',h),h,'A'),metric(result(q,a,'probe',h),h)))
    return max(valid,key=lambda a:metric(result(q,a,'probe',h),h))


def evaluate(split,pool,check_stop):
    verify_models()
    if (ART/f'complete_{split}.json').exists():return
    if split!='development':verify_models('final_model_seal')
    parents=material(split,pool,check_stop);byid={p['query']['id']:p for p in parents}
    h=load_json(ART/'horizon.json')['chosen'];plans=initial_plans(parents,split)
    jobs=[]
    for r in plans:
        p=byid[r['context']];q=p['query'];noop=menu_for(p)['actions'][0]
        jobs.extend((q,a,'probe',h,None) for a in (r['first'],noop))
    dispatch(pool,jobs,check_stop)
    proposals=[];jobs=[];timings=[]
    optional=[] if split=='development' else load_json(ART/'adaptation_gate.json')['additional_methods']
    for plan in plans:
        p=byid[plan['context']];q=p['query'];noop=menu_for(p)['actions'][0];first=plan['first'];fixed=plan['fixed'];s=plan['seed']
        obs=response(result(q,first,'probe',h),result(q,noop,'probe',h),h,first)
        kinds=('FULL','BLIND') if fixed else KINDS+tuple(optional)
        choices=[]
        for kind in kinds:
            tick=time.perf_counter()
            a,pred=scored_candidates(p,first,obs,kind,s,fixed=fixed);choices.append((kind,a,pred))
            timings.append({'context':q['id'],'seed':s,'method':kind,'fixed':fixed,
                'seconds':time.perf_counter()-tick,'device':'cpu','includes':'encoding, model load, menu cache read, scoring'})
        choices.append(('INDEPENDENT',plan['independent'],None))
        if not fixed:
            choices.append(('LOCAL_RANDOM',plan['random'],None))
            largest=max(menu_for(p,first)['actions'],key=lambda a:0 if a['program'] is None else a['program']['cost']['resident_parameters'])
            choices.append(('SIZE_LOCAL',largest,None))
        for kind,a,pred in choices:
            validate(p,a)
            proposals.append({'context':q['id'],'seed':s,'method':kind+('_FIXED' if fixed else ''),
                'first':first,'second':a,'predicted_delta':pred,'feedback':obs,
                'logical_probe_budget':3*h,'horizon':h,'includes_common_NOOP':True,
                'second_probability':plan['independent_probability'] if kind=='INDEPENDENT' else plan['random_probability'] if kind=='LOCAL_RANDOM' else 1.,
                'selection_reason':'inherited independent sample' if kind=='INDEPENDENT' else 'uniform local' if kind=='LOCAL_RANDOM' else 'maximum parameter count' if kind=='SIZE_LOCAL' else 'refiner argmax',
                'invalid_policy':'raise and stop, no unlogged replacement'})
            jobs.append((q,a,'probe',h,None))
    put(ART/f'proposals_{split}.json',{'rows':proposals,'second_probe_unseen_at_commit':True,'outer_unseen':True})
    if not (ART/f'inference_timing_{split}.json').exists():put(ART/f'inference_timing_{split}.json',{'rows':timings})
    dispatch(pool,jobs,check_stop)
    decisions=[];jobs=[]
    for r in proposals:
        p=byid[r['context']];q=p['query'];noop=menu_for(p)['actions'][0]
        for conservation in (False,True):
            a=choose_final(q,r['first'],r['second'],noop,h,conservation)
            decisions.append({'context':q['id'],'seed':r['seed'],'method':r['method']+('_CONSERVE' if conservation else ''),
                'action':a,'static_count':None,'logical_probe_updates':3*h,'logical_final_updates':256})
            jobs.append((q,a,'final',256,None))
        # Predeclared audit-only counterfactuals for prediction calibration, never used for a decision.
        if r['method']=='FULL':
            jobs.extend((q,a,'final',256,None) for a in (r['first'],r['second']))
            if split=='evaluation':
                cal=load_json(ART/'calibration.json');accept=r['predicted_delta']-cal['absolute_error_radius']>0
                a=choose_final(q,r['first'],r['second'] if accept else r['first'],noop,h)
                decisions.append({'context':q['id'],'seed':r['seed'],'method':'CAUTIOUS','action':a,'static_count':None,
                    'logical_probe_updates':3*h,'logical_final_updates':256,'allow_revision':bool(accept)})
                jobs.append((q,a,'final',256,None))
    for p in parents:
        q=p['query'];noop=menu_for(p)['actions'][0]
        decisions.append({'context':q['id'],'seed':0,'method':'NOOP','action':noop,'static_count':None,
                          'logical_probe_updates':0,'logical_final_updates':256})
        jobs.append((q,noop,'final',256,None))
        for s in SEEDS:
            for kind,method in (('SUP_EQUAL','SINGLE'),('GLOBAL','GLOBAL_SINGLE'),('RL','RL_SINGLE')):
                a,_=inherited_choice(p,s,kind)
                decisions.append({'context':q['id'],'seed':s,'method':method,'action':a,'static_count':None,
                                  'logical_probe_updates':0,'logical_final_updates':256})
                jobs.append((q,a,'final',256,None))
    for r in list(decisions):
        if r['method']!='FULL':continue
        a=r['action'];q=byid[r['context']]['query']
        for control in ('PARAM','MAC'):
            if a['program'] is None:count=None
            else:
                cost=a['program']['cost'];mac=cost['forward_macs_per_example']
                count=cost['resident_parameters'] if control=='PARAM' else (mac//8 if mac%8==0 else None)
                if count is None:continue
            decisions.append({**r,'method':'FULL_'+control,'static_count':count})
            jobs.append((q,a,'final',256,count))
    put(ART/f'decisions_{split}.json',{'rows':decisions,'all_final_fit_outcomes_unseen_at_commit':True,
        'selection_panel':'B SEARCH_INNER and A qualification only','reinitialized_from_original_parent':True})
    dispatch(pool,jobs,check_stop);verify_models()
    put(ART/f'complete_{split}.json',{'complete':True,'parents':len(parents),'proposals':len(proposals),'decisions':len(decisions)})


def adapt(pool,check_stop):
    verify_models();load_json(ART/'complete_development.json')
    if (ART/'final_model_seal.json').exists():verify_models('final_model_seal');return
    rows=load_json(ART/'decisions_development.json')['rows'];group={}
    for r in rows:
        if r['method'] not in ('FULL','INDEPENDENT','BLIND'):continue
        q=load_json(ART/'parents'/r['context']/'result.json')['query']
        group.setdefault((r['context'],r['method']),[]).append(metric(result(q,r['action'],'final',256),256))
    ids=load_json(ART/'parents_development.json')['qualified_ids']
    diffs={k:[float(np.mean(group[i,'FULL'])-np.mean(group[i,k])) for i in ids] for k in ('INDEPENDENT','BLIND')}
    layouts={l:float(100*np.mean([v for i,v in zip(ids,diffs['INDEPENDENT']) if load_json(ART/'parents'/i/'result.json')['query']['layout']==l])) for l in ('SET','SEQUENCE','GRID')}
    passed=100*np.mean(diffs['INDEPENDENT'])>=.5 and np.mean(diffs['BLIND'])>0 and sum(x>0 for x in layouts.values())>=2
    additional=['FULL_RL','FULL_EQUAL'] if passed else []
    put(ART/'adaptation_gate.json',{'passed':bool(passed),'additional_methods':additional,
        'FULL_minus_independent_pp':float(100*np.mean(diffs['INDEPENDENT'])),
        'FULL_minus_blind_pp':float(100*np.mean(diffs['BLIND'])),'layouts_pp':layouts,
        'uses':'development inner final scores only; no outer/final cohort access',
        'rule':'>=0.5pp versus independent, >0 versus blind, positive on >=2 layouts',
        'primary_method_unchanged':'FULL supervised'})
    if passed:
        device=load_json(TECH/'benchmark.json')['selected']
        for s in SEEDS:fit_reward(s,device,pool,check_stop)
    seal('final_model_seal',KINDS+tuple(additional))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['train','development','adapt','calibration','evaluation']);args=parser.parse_args()
    if os.environ.get('GALAXY45_ISOLATED')!='1':raise RuntimeError('use isolated launcher')
    initialize();guard();stopped=[False]
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *_:stopped.__setitem__(0,True))
    with worker_lock(ART/'.campaign.lock'):
        ledgerpath=ART/'sessions.json';ledger=load_json(ledgerpath) if ledgerpath.exists() else {'sessions':[]}
        for r in ledger['sessions']:
            if r['status']=='RUNNING':r.update(status='INTERRUPTED_CONSERVATIVE_CHARGE',seconds=r['reserved'])
        remaining=settings()['max_seconds']-sum(r.get('seconds',0) for r in ledger['sessions'])
        if remaining<=0:raise RuntimeError('campaign budget exhausted')
        row={'stage':args.stage,'status':'RUNNING','reserved':remaining};ledger['sessions'].append(row);save_json(ledgerpath,ledger)
        start=time.perf_counter()
        def check_stop():
            if stopped[0] or time.perf_counter()-start>remaining:raise TimeoutError('paused at durable boundary')
            guard()
        try:
            with cf.ProcessPoolExecutor(max_workers=settings()['workers'],mp_context=mp.get_context('spawn')) as pool:
                if args.stage=='train':train(pool,check_stop)
                elif args.stage=='adapt':adapt(pool,check_stop)
                else:evaluate(args.stage,pool,check_stop)
            row['status']='FINISHED'
        except TimeoutError:row['status']='PAUSED'
        except BaseException:row['status']='FAILED';raise
        finally:
            row['seconds']=time.perf_counter()-start;save_json(ledgerpath,ledger)
    if row['status']!='FINISHED':raise SystemExit(75)


if __name__=='__main__':main()
