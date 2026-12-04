"""Exterior audit: imports scientific code, but cannot be imported inside its sandbox."""
from collections import defaultdict,Counter
from pathlib import Path
import concurrent.futures as cf
import multiprocessing as mp
import math
import numpy as np
import torch
from galaxy35.training import measure
from galaxy4r1.runtime import restore
from galaxy4r1.probes import memory_probe
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256
from neurodev_galaxy2.twins import module_sha256
from .common import ROOT,ART,OUT,OLD,SEEDS,settings,seed,put,initialize_worker,verify
from .experiment import panels,path_for
from .worker import verify_models


def exterior_job(payload):
    q,a,count,need_memory=payload;initialize_worker('cpu')
    path=ART/'parents'/q['id'] if a is None else path_for(q,a,'final',256,count)[0]
    out=OUT/'measurements'/q['id']/(('parent' if a is None else path.name)+'.json')
    if out.exists():
        r=load_json(out)
        if need_memory and 'memory' not in r:raise ValueError('memory audit request changed after seal')
        return r
    r=load_json(path/'result.json')
    if r.get('failure'):return put(out,{'A':0.,'B':0.,'failure':r['failure'],'source':str(path),
        'resident_parameters':r.get('resident_parameters',0),'memory':{'applicable':False,'reason':'numerical_failure'}})
    model,_=restore(path/'checkpoint.json')
    expected=r['parent_hash'] if a is None else r['model_hash']
    if module_sha256(model)!=expected:raise ValueError('model hash mismatch')
    d=panels(q,outer=True)
    record={'A':measure(model,d['a_eval'],torch.device('cpu'))['accuracy'],
        'B':measure(model,d['b_eval'],torch.device('cpu'))['accuracy'],'failure':None,
        'source':str(path),'action':a,'static_count':count,'resident_parameters':sum(v.numel() for v in model.parameters()),
        'A_panel':d['a_eval'].manifest(),'B_panel':d['b_eval'].manifest()}
    if need_memory:record['memory']=memory_probe(model,d['b_eval'])
    return put(out,record)


def measurement_key(q,a,count=None):
    return str(ART/'parents'/q['id']) if a is None else str(path_for(q,a,'final',256,count)[0])


def collect(split):
    verify();verify_models('final_model_seal');load_json(ART/f'complete_{split}.json')
    ids=load_json(ART/f'parents_{split}.json')['qualified_ids'];parents={i:load_json(ART/'parents'/i/'result.json') for i in ids}
    decisions=load_json(ART/f'decisions_{split}.json')['rows'];proposals=load_json(ART/f'proposals_{split}.json')['rows'];jobs={}
    for i,p in parents.items():jobs[measurement_key(p['query'],None)]=(p['query'],None,None,False)
    for r in decisions:
        q=parents[r['context']]['query'];a=r['action'];key=measurement_key(q,a,r['static_count']);old=jobs.get(key)
        need=r['method']=='FULL' or(old is not None and old[3]);jobs[key]=(q,a,r['static_count'],need)
    for r in proposals:
        if r['method']!='FULL':continue
        q=parents[r['context']]['query']
        for a in (r['first'],r['second']):
            key=measurement_key(q,a);old=jobs.get(key);jobs[key]=(q,a,None,old is not None and old[3])
    with cf.ProcessPoolExecutor(max_workers=12,mp_context=mp.get_context('spawn')) as pool:
        measured=list(pool.map(exterior_job,jobs.values()))
    return parents,decisions,proposals,dict(zip(jobs,measured))


def bootstrap(values,tasks):
    x=np.array(values,dtype=float);rng=np.random.default_rng(seed('bootstrap',len(values)));draws=[]
    for task in sorted(set(tasks)):
        g=x[np.array(tasks)==task];draws.append(g[rng.integers(len(g),size=(20000,len(g)))].mean(1))
    samples=np.stack(draws).mean(0)
    return {'mean_pp':float(100*x.mean()),'ci95_pp':[float(v) for v in 100*np.quantile(samples,[.025,.975])],
        'blocks':len(x),'replicates':20000,'stratified_by':'six mechanisms; seeds averaged within block'}


def prediction_errors(parents,proposals,measured):
    rows=[]
    for r in proposals:
        if r['method']!='FULL':continue
        q=parents[r['context']]['query'];a=measured[measurement_key(q,r['first'])];b=measured[measurement_key(q,r['second'])]
        rows.append({'context':q['id'],'seed':r['seed'],'prediction':r['predicted_delta'],
            'observed_delta':b['B']-a['B'],'error':abs(r['predicted_delta']-(b['B']-a['B'])),
            'layout':q['layout'],'mechanism':q['mechanism']})
    return rows


def calibrate():
    parents,decisions,proposals,measured=collect('calibration');rows=prediction_errors(parents,proposals,measured)
    blockmax=[max(r['error'] for r in rows if r['context']==i) for i in parents]
    k=min(len(blockmax),math.ceil((len(blockmax)+1)*settings()['calibration_level']))
    radius=float(sorted(blockmax)[k-1])
    put(OUT/'calibration_detail.json',{'rows':rows,'block_max_errors':blockmax,'order_statistic':k})
    return put(ART/'calibration.json',{'absolute_error_radius':radius,'blocks':len(blockmax),'nominal_level':.9,
        'aggregation':'maximum absolute error over 3 seeds within each block',
        'criterion':'allow second proposal only if predicted delta minus radius > 0',
        'limitations':'12 stratified blocks, selected-policy errors, empirical risk only; no OOD or distribution-free guarantee',
        'models_updated':False,'final_evaluation_seen':False})


def analyze():
    parents,decisions,proposals,measured=collect('evaluation');ids=list(parents);grouped=defaultdict(list);counts=defaultdict(Counter)
    for r in decisions:
        q=parents[r['context']]['query'];v=measured[measurement_key(q,r['action'],r['static_count'])]
        grouped[r['method'],q['id']].append(v)
        for field in ('action','site','plasticity'):counts[r['method']][r['action'][field]]+=1
    for i,p in parents.items():grouped['PARENT',i].append(measured[measurement_key(p['query'],None)])
    means={k:{m:float(np.mean([v[m] for v in vs])) for m in ('A','B','resident_parameters')} for k,vs in grouped.items()}
    summaries={}
    for method in sorted({k[0] for k in means}):
        keys=[i for i in ids if (method,i) in means]
        summaries[method]={m:100*float(np.mean([means[method,i][m] for i in keys])) for m in ('A','B')}
        summaries[method].update(blocks=len(keys),parameters=float(np.mean([means[method,i]['resident_parameters'] for i in keys])),actions=dict(counts[method]))
    pairs=[('FULL',m) for m in ('INDEPENDENT','BLIND','COMPACT','NO_RECEIVER','LOCAL_RANDOM','SIZE_LOCAL','SINGLE','GLOBAL_SINGLE','RL_SINGLE','NOOP','FULL_PARAM','FULL_MAC')]
    pairs += [('FULL_FIXED','INDEPENDENT_FIXED'),('FULL_FIXED','BLIND_FIXED'),('FULL_CONSERVE','FULL'),('CAUTIOUS','FULL')]
    if 'FULL_RL' in summaries:pairs += [('FULL_RL','FULL_EQUAL'),('FULL_RL','FULL')]
    comparisons={}
    for a,b in pairs:
        keys=[i for i in ids if (a,i) in means and(b,i) in means]
        if not keys:continue
        entry={}
        for m in ('A','B'):
            diff=[means[a,i][m]-means[b,i][m] for i in keys]
            comp=bootstrap(diff,[parents[i]['query']['mechanism'] for i in keys])
            comp['layouts_pp']={l:100*float(np.mean([v for v,i in zip(diff,keys) if parents[i]['query']['layout']==l])) for l in ('SET','SEQUENCE','GRID')}
            entry[m]=comp
        comparisons[a+' minus '+b]=entry
    primary=comparisons['FULL minus INDEPENDENT']['B'];feedback=comparisons['FULL minus BLIND']['B'];coverage=len(ids)/settings()['blocks']['evaluation']
    favorable=primary['mean_pp']>=.5 and primary['ci95_pp'][0]>0 and sum(v>0 for v in primary['layouts_pp'].values())>=2 and coverage>=.9
    feedback_ok=favorable and feedback['ci95_pp'][0]>0
    errs=prediction_errors(parents,proposals,measured);radius=load_json(ART/'calibration.json')['absolute_error_radius']
    caution=[r for r in decisions if r['method']=='CAUTIOUS'];raw=[]
    for (m,i),v in means.items():
        raw.append({'method':m,'context':i,'mechanism':parents[i]['query']['mechanism'],'layout':parents[i]['query']['layout'],**v,
            'A_before':means['PARENT',i]['A'],'B_before':means['PARENT',i]['B']})
    # State use on selected FULL, exact paired reset; seeds are not independent organisms.
    memory_blocks=[]
    for i,p in parents.items():
        vs=grouped['FULL',i];mem=[r['memory'] for r in vs if r.get('memory',{}).get('applicable')]
        if mem:memory_blocks.append({'context':i,'natural_minus_reset_pp':100*float(np.mean([v['second_natural']['accuracy']-v['second_reset']['accuracy'] for v in mem])),
            'natural_minus_permuted_pp':100*float(np.mean([v['second_natural']['accuracy']-np.mean([z['accuracy'] for z in v['second_permuted']]) for v in mem])),
            'state_present_fraction':float(np.mean([v['state_present'] for v in mem]))})
    violations=[means['FULL_CONSERVE',i]['B']<means['NOOP',i]['B']-.01 for i in ids]
    stagnation={}
    for method in sorted({r['method'] for r in proposals}):
        rs=[r for r in proposals if r['method']==method]
        stagnation[method]={'repeated_first_fraction':float(np.mean([r['first']['id']==r['second']['id'] for r in rs])),
            'mean_second_edits':float(np.mean([len(r['second']['edits']) for r in rs]))}
    return put(OUT/'analysis.json',{'primary':primary,'primary_favorable':bool(favorable),
        'feedback_attribution_supported':bool(feedback_ok),'coverage':coverage,'summaries_percent':summaries,
        'comparisons':comparisons,'per_block':raw,'stagnation':stagnation,'prediction_errors':errs,
        'calibration_test':{'radius_pp':100*radius,'individual_coverage':float(np.mean([r['error']<=radius for r in errs])),
            'block_simultaneous_coverage':float(np.mean([max(r['error'] for r in errs if r['context']==i)<=radius for i in ids])),
            'allow_revision_fraction':float(np.mean([r['allow_revision'] for r in caution]))},
        'conservation':{'B_constraint_violation_block_fraction':float(np.mean(violations)),
            'constraint_is_inner_only':True,'no_joint_learning_claim_from_A_alone':True},
        'memory':{'blocks':memory_blocks,'mean_Q_reset_effect_pp':float(np.mean([r['natural_minus_reset_pp'] for r in memory_blocks])) if memory_blocks else None},
        'unique_exterior_models':len(measured),'numerical_failures':sum(v['failure'] is not None for v in measured.values()),
        'galaxy5_executed':False,'interpretation':'one preregistered primary; feedback conditional; other contrasts exploratory'})


def history_integrity():
    from galaxy4dna.audit import history_integrity as prior_history
    r=prior_history();manifest=load_json(OLD/'auditor_artifacts/delivery_manifest.json')
    bad=[p for p,h in manifest['files'].items() if file_sha256(OLD/p)!=h]
    if bad:raise ValueError(f'DNA pilot historical files changed: {bad[:3]}')
    plan=manifest['galaxy45_plan']
    if file_sha256(Path(plan['path']))!=plan['sha256']:raise ValueError('historical plan changed')
    return {**r,'pilot_files_verified':len(manifest['files']),'old_plan_unchanged':True}


def final_audit():
    verify();models=verify_models('final_model_seal');hist=history_integrity()
    arms=[load_json(p) for p in (ART/'arms').glob('*/*/result.json')]
    parents=[load_json(p) for p in (ART/'parents').glob('*/result.json')]
    sessions=load_json(ART/'sessions.json')
    bysplit={}
    for split in ('train','development','calibration','evaluation'):
        rs=[r for r in arms if r['identity']['query']['split']==split]
        bysplit[split]={'arms':len(rs),'updates':sum(r.get('updates',0) for r in rs),'fit_seconds_sum':sum(r.get('seconds',0) for r in rs)}
    h=load_json(ART/'horizon.json')['chosen'];dec=load_json(ART/'decisions_evaluation.json')['rows'];proposals=load_json(ART/'proposals_evaluation.json')['rows']
    budgets={}
    for r in dec:
        m=r['method'];b=budgets.setdefault(m,{'logical_probe_updates':0,'logical_final_updates':0,'decisions':0})
        b['logical_probe_updates']+=r['logical_probe_updates'];b['logical_final_updates']+=r['logical_final_updates'];b['decisions']+=1
    # Declared program MACs, excluding elementwise/non-MAC ops and backward pass; not hardware FLOPs.
    pmacs=[]
    for r in proposals:
        if r['method'] not in ('FULL','INDEPENDENT','BLIND'):continue
        p=load_json(ART/'parents'/r['context']/'result.json');base=p['P']['cost']['forward_macs_per_example']+8*(48*16+16*48)+48*2
        values=[base+(a['program']['cost']['forward_macs_per_example'] if a['program'] else 0) for a in (r['first'],r['second'])]+[base]
        pmacs.append({'method':r['method'],'context':r['context'],'seed':r['seed'],'probe_forward_MAC_proxy':sum(values)*h*settings()['batch_size']})
    return put(OUT/'delivery_audit.json',{**hist,'parents':len(parents),'unique_adaptations':len(arms),
        'updates':256*len(parents)+sum(r.get('updates',0) for r in arms),'numerical_failures':sum(r['failure'] is not None for r in arms),
        'by_split':bysplit,'sessions':sessions,'wall_active_seconds':sum(r['seconds'] for r in sessions['sessions']),
        'models':len(models['kinds'])*3,'logical_test_budgets':budgets,'probe_forward_MAC_proxy':pmacs,
        'cost_scope':'equal update/example/query budgets, not exact equal MACs; capacity controls separately; meta-training charged separately',
        'fit_seconds_sum':sum(r.get('seconds',0) for r in arms)+sum(r['training_seconds'] for r in parents),
        'bytes':sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file()),'galaxy5_open':False})
