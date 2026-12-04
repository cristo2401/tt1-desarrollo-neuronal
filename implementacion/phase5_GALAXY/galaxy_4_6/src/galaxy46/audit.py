"""Held-out outcomes and human diagnostics; excluded from scientific workers."""
from collections import defaultdict
import concurrent.futures as cf
import multiprocessing as mp
import numpy as np
import torch
from galaxy35.training import measure
from galaxy4r1.runtime import restore
from galaxy4r1.probes import memory_probe
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256
from neurodev_galaxy2.twins import module_sha256
from .common import ROOT,ART,OUT,settings,put,seed,verify,initialize_worker
from .experiment import path_for,panels
from .learning import verify_models

def measurement(payload):
    q,a,total,count=payload;initialize_worker('cpu')
    path=ART/'parents'/q['id'] if a is None else path_for(q,a,'final',total,count)[0]
    out=OUT/'measurements'/q['id']/(path.name+'.json')
    if out.exists():return load_json(out)
    r=load_json(path/'result.json')
    if r.get('failure'):return put(out,{'A':0.,'B':0.,'parameters':r['resident_parameters'],'failure':r['failure'],'source':str(path)})
    m,_=restore(path/'checkpoint.json');expected=r['parent_hash'] if a is None else r['model_hash']
    if module_sha256(m)!=expected:raise ValueError('checkpoint changed')
    d=panels(q,outer=True);result={'query':q,'A':measure(m,d['a_eval'],torch.device('cpu'))['accuracy'],
        'B':measure(m,d['b_eval'],torch.device('cpu'))['accuracy'],'parameters':sum(v.numel() for v in m.parameters()),
        'source':str(path),'failure':None,'A_panel':d['a_eval'].manifest(),'B_panel':d['b_eval'].manifest()}
    if q['split']=='evaluation' and d['b_eval'].mechanism.episodic:
        result['memory_Q']=memory_probe(m,d['b_eval']);result['memory_all']=memory_probe(m,d['b_eval'],slot=None)
    return put(out,result)

def key(q,a,total=512,count=None):return str(ART/'parents'/q['id'] if a is None else path_for(q,a,'final',total,count)[0])

def bootstrap(x,tasks):
    x=np.asarray(x);rng=np.random.default_rng(seed('bootstrap',len(x)));draws=[]
    for t in sorted(set(tasks)):
        g=x[np.asarray(tasks)==t];draws.append(g[rng.integers(len(g),size=(20000,len(g)))].mean(1))
    draws=np.stack(draws).mean(0)
    return {'mean_pp':float(100*x.mean()),'ci95_pp':(100*np.quantile(draws,[.025,.975])).tolist(),'blocks':len(x)}

def analyze():
    verify();verify_models();jobs={};ps={};pools={}
    for split in ('evaluation','replication'):
        load_json(ART/f'complete_{split}.json')
        for qid in load_json(ART/f'parents_{split}.json')['qualified_ids']:
            p=load_json(ART/'parents'/qid/'result.json');q=p['query'];ps[qid]=p
            jobs[key(q,None)]=(q,None,512,None)
            if split=='evaluation':
                b=load_json(ART/'pools'/(qid+'.json'));pools[qid]=b
                for a in [b['NOOP']]+b['LOCAL']+b['DIVERSE']:jobs[key(q,a)]=(q,a,512,None)
        for r in load_json(ART/f'decisions_{split}.json')['rows']:
            q=ps[r['context']]['query'];a=r['action'];total=512 if split=='evaluation' else 256
            jobs[key(q,a,total)]=(q,a,total,None)
            if split=='evaluation' and r['method']=='FUNCTIONAL' and a['program'] is not None:
                n=a['program']['cost']['resident_parameters'];jobs[key(q,a,total,n)]=(q,a,total,n)
    with cf.ProcessPoolExecutor(max_workers=12,mp_context=mp.get_context('spawn')) as ex:
        values=list(ex.map(measurement,jobs.values()))
    measured=dict(zip(jobs,values));group=defaultdict(list);dec=load_json(ART/'decisions_evaluation.json')['rows']
    for r in dec:
        q=ps[r['context']]['query'];a=r['action'];name=r['factory']+'/'+r['method']
        group[name,q['id']].append(measured[key(q,a)])
        if r['method']=='FUNCTIONAL':
            n=None if a['program'] is None else a['program']['cost']['resident_parameters']
            group[r['factory']+'/STATIC',q['id']].append(measured[key(q,a,512,n)])
    for qid,b in pools.items():
        q=ps[qid]['query'];group['PARENT',qid].append(measured[key(q,None)]);group['NOOP',qid].append(measured[key(q,b['NOOP'])])
        for factory in ('LOCAL','DIVERSE'):
            values=[measured[key(q,a)] for a in [b['NOOP']]+b[factory]]
            group[factory+'/ORACLE',qid].append(max(values,key=lambda r:r['B']))
    for r in load_json(ART/'decisions_replication.json')['rows']:
        q=ps[r['context']]['query'];group['REPLICATION/'+r['method'],q['id']].append(measured[key(q,r['action'],256)])
    block={k:{m:float(np.mean([v[m] for v in vs])) for m in ('A','B','parameters')} for k,vs in group.items()}
    names=sorted({k[0] for k in block});means={}
    for name in names:
        ids=[qid for m,qid in block if m==name]
        means[name]={'A_percent':100*np.mean([block[name,i]['A'] for i in ids]),'B_percent':100*np.mean([block[name,i]['B'] for i in ids]),
            'parameters':np.mean([block[name,i]['parameters'] for i in ids]),'blocks':len(ids),
            'by_mechanism_B_percent':{t:100*np.mean([block[name,i]['B'] for i in ids if ps[i]['query']['mechanism']==t]) for t in sorted({ps[i]['query']['mechanism'] for i in ids})}}
    pairs=[('DIVERSE/FUNCTIONAL',f'DIVERSE/{k}') for k in ('SNAPSHOT','CURVE','BLIND','BEST256','SIZE','RANDOM','STATIC','ORACLE')]
    pairs += [('LOCAL/FUNCTIONAL','LOCAL/SNAPSHOT'),('DIVERSE/BEST256','LOCAL/BEST256'),('DIVERSE/FUNCTIONAL','NOOP'),
        ('REPLICATION/FULL','REPLICATION/INDEPENDENT'),('REPLICATION/FULL','REPLICATION/BLIND')]
    comparisons={}
    for a,b in pairs:
        ids=[i for n,i in block if n==a and(b,i) in block];tasks=[ps[i]['query']['mechanism'] for i in ids]
        comp={metric:bootstrap([block[a,i][metric]-block[b,i][metric] for i in ids],tasks) for metric in ('A','B')}
        comp['B']['layouts_pp']={l:100*np.mean([block[a,i]['B']-block[b,i]['B'] for i in ids if ps[i]['query']['layout']==l]) for l in ('SET','SEQUENCE','GRID')}
        comparisons[a+' minus '+b]=comp
    primary=comparisons['DIVERSE/FUNCTIONAL minus DIVERSE/SNAPSHOT']['B']
    coverage=load_json(ART/'parents_evaluation.json')['coverage']
    passed=bool(primary['mean_pp']>=.5 and primary['ci95_pp'][0]>0 and sum(v>0 for v in primary['layouts_pp'].values())>=2 and coverage>=.9)
    memories={}
    for name in ('LOCAL/FUNCTIONAL','DIVERSE/FUNCTIONAL','NOOP'):
        vs=[v for (m,i),vals in group.items() if m==name for v in vals if 'memory_Q' in v]
        memories[name]={slot:{'second_natural_percent':100*np.mean([v[slot]['second_natural']['accuracy'] for v in vs]),
            'natural_minus_reset_pp':100*np.mean([v[slot]['second_natural']['accuracy']-v[slot]['second_reset']['accuracy'] for v in vs]),
            'natural_minus_permuted_pp':100*np.mean([v[slot]['second_natural']['accuracy']-np.mean([z['accuracy'] for z in v[slot]['second_permuted']]) for v in vs])}
            for slot in ('memory_Q','memory_all')}
    rows=[{'method':m,'context':i,'mechanism':ps[i]['query']['mechanism'],**v} for (m,i),v in block.items()]
    return put(OUT/'analysis.json',{'primary':primary,'primary_passed':passed,'coverage':coverage,'means':means,'comparisons':comparisons,
        'beats_best_probe_supported':bool(passed and comparisons['DIVERSE/FUNCTIONAL minus DIVERSE/BEST256']['B']['ci95_pp'][0]>0),
        'per_block':rows,'memory':memories,'outer_models':len(measured),'numerical_failures':sum(v['failure'] is not None for v in measured.values()),
        'replication_seeds_averaged_within_block':True,'oracle_scope':'hindsight on each finite 8-candidate pool plus NOOP, not a search-space bound','galaxy5_open':False})

def final_audit():
    freeze=verify();verify_models();old=ROOT.parent/'galaxy_4_5';manifest=load_json(old/'auditor_artifacts/delivery_manifest.json')
    bad=[p for p,h in manifest['files'].items() if file_sha256(old/p)!=h]
    if bad:raise ValueError(f'historical changes: {bad[:3]}')
    arms=[load_json(p) for p in (ART/'arms').glob('*/*/result.json')]
    parents=[load_json(p) for p in (ART/'parents').glob('*/result.json')]
    old_hashes=set()
    for p in (old/'artifacts/parents').glob('*/result.json'):
        old_hashes.update(v['dataset_sha256'] for v in load_json(p)['panels'].values())
    new_hashes={v['dataset_sha256'] for r in parents for v in r['panels'].values()}
    overlap=old_hashes&new_hashes
    if overlap:raise ValueError('dataset overlap')
    for split in ('evaluation','replication'):
        timestamp=(ART/f'decisions_{split}.json').stat().st_mtime
        for p in (ART/'arms').glob('*/*/result.json'):
            r=load_json(p)
            if r['identity']['query']['split']==split and r['identity']['phase']=='final' and p.stat().st_mtime<timestamp:
                raise ValueError('final trained before decisions seal')
    diagnostics=load_json(OUT/'diagnostics.json');sessions=load_json(ART/'sessions.json')
    time_total=sum(r['seconds'] for r in sessions['rows'])+diagnostics['session_seconds']
    costs={}
    for split in ('train','evaluation','replication'):
        rs=[r for r in arms if r['identity']['query']['split']==split]
        costs[split]={'unique_fits':len(rs),'organism_updates':sum(r.get('updates',0) for r in rs),
            'sum_worker_fit_seconds':sum(r.get('seconds',0) for r in rs)}
    mac_rows=[]
    for r in load_json(ART/'decisions_evaluation.json')['rows']:
        p=load_json(ART/'parents'/r['context']/'result.json');b=load_json(ART/'pools'/(r['context']+'.json'))
        def mac(a):return 8*(48*16+16*48)+48*2+p['P']['cost']['forward_macs_per_example']+(0 if a['program'] is None else a['program']['cost']['forward_macs_per_example'])
        proxy=256*32*sum(mac(a) for a in [b['NOOP']]+b[r['factory']])+512*32*mac(r['action'])
        mac_rows.append({'context':r['context'],'method':r['factory']+'/'+r['method'],'forward_MAC_proxy':proxy,'logical_updates':2816})
    return put(OUT/'final_validation.json',{'science_files_verified':len(freeze['files']),'historical_45_files_verified':len(manifest['files']),
        'historical_changed':bad,'dataset_hash_overlap':len(overlap),'new_inner_dataset_hashes':len(new_hashes),
        'parents':len(parents),'unqualified':sum(not r['qualified'] for r in parents),'numerical_failures':sum(r.get('failure') is not None for r in arms),
        'costs':costs,'diagnostic_updates':sum(r['updates'] for r in diagnostics['rows']),'parent_updates':256*len(parents),
        'active_seconds_including_diagnostics':time_total,'within_time_ceiling':time_total<=7200,'MAC_proxy_rows':mac_rows,
        'MAC_proxy_excludes_nonmatmul_and_backward':True,'equal_updates_not_equal_MACs':True,
        'selection_preceded_final_training':True,'sessions_complete':all(r.get('complete') for r in sessions['rows']),
        'vllm_restarted':False,'galaxy5_open':False})
