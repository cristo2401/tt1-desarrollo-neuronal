"""Exterior labels and decision analysis, physically absent from search workers."""
from __future__ import annotations

import concurrent.futures as cf
import multiprocessing as mp
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata,spearmanr
from galaxy35.training import measure
from galaxy4r1.common import ART,ROOT,put,seed,settings,initialize_worker
from galaxy4r1.experiment import data_for,parent_path
from galaxy4r1.catalog import query
from galaxy4r1.runtime import restore
from galaxy4r1.probes import memory_probe,learning_probe,descriptor
from galaxy4r1.search import FACTORS,promotion
from neurodev_galaxy2.durability import load_json

AUDIT=ROOT/'auditor_artifacts'


def evaluated_path(path):return AUDIT/Path(path).relative_to(ART)/'exterior.json'


def evaluate(payload):
    path,q,horizons,device,diagnostics=payload;initialize_worker(device);path=Path(path);out=evaluated_path(path)
    identity={'query':q,'path':str(path),'horizons':horizons,'device':device,'diagnostics':diagnostics}
    if out.exists():
        r=load_json(out)
        if r['identity']!=identity:raise ValueError('audit identity changed')
        return r
    data=data_for(q,outer=True);r={'identity':identity,'horizons':{}}
    for h in horizons:
        model,s=restore(path/f'horizon_{h}.json',device)
        if s['update']!=h:raise ValueError('wrong horizon checkpoint')
        row={'inner':s['horizons'][str(h)]['inner'],'A':measure(model,data['a_eval'],torch.device(device)),
             'B':measure(model,data['b_eval'],torch.device(device)),'model_hash':s['horizons'][str(h)]['model_sha256'],
             'gates':s['horizons'][str(h)]['gates'],'seconds':s['seconds'],'examples':s['examples'],'updates':h}
        if diagnostics:
            row['memory_Q']=memory_probe(model,data['b_eval'],slot='Q')
            row['memory_all']=memory_probe(model,data['b_eval'],slot=None)
            row['learning']=learning_probe(model,data['b_train'])
            if 'Q' in model.specs and model.specs['Q']['kind']=='program':
                row['learned_descriptor']=descriptor(model.specs['Q']['program'],learned_module=model.slots['Q'])
        r['horizons'][str(h)]=row
    return put(out,r)


def run_evaluations(tasks):
    if not tasks:return
    workers=load_json(ART/'hardware_benchmark.json')['selected']['workers']
    with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        for i,_ in enumerate(pool.map(evaluate,tasks),1):
            if i==1 or i%48==0 or i==len(tasks):print(f'exterior audit {i}/{len(tasks)}',flush=True)


def paired_summary(rows,*,confidence=.95):
    if len({r['block'] for r in rows})!=len(rows):raise ValueError('aggregate repeated observations within block first')
    groups={layout:[float(r['delta_pp']) for r in rows if r['layout']==layout] for layout in ('SET','SEQUENCE','GRID')}
    if any(not v for v in groups.values()):return {'complete_layouts':False,'n_blocks':len(rows),'mean_pp':None,'ci_pp':None}
    means={k:float(np.mean(v)) for k,v in groups.items()};rng=np.random.default_rng(settings()['bootstrap_seed'])
    boot=[]
    for values in groups.values():
        a=np.asarray(values);boot.append(a[rng.integers(len(a),size=(settings()['bootstrap_replicates'],len(a)))].mean(1))
    distribution=np.stack(boot).mean(0);alpha=(1-confidence)/2
    return {'complete_layouts':True,'n_blocks':len(rows),'mean_pp':float(np.mean(list(means.values()))),
            'layout_means_pp':means,'ci_pp':np.quantile(distribution,[alpha,1-alpha]).tolist(),
            'confidence':confidence,'bootstrap_unit':'paired block stratified by layout','positive_layouts':sum(v>0 for v in means.values())}


def bank():
    if not(ART/'completed_B.json').exists():raise RuntimeError('B compute incomplete')
    refs=load_json(ART/'references_B.json')['references'];tasks={};incomplete=[];failures=[]
    device=load_json(ART/'hardware_benchmark.json')['selected']['device']
    for ref in refs:
        if not ref['qualified_parent'] or ref['program'] is None:continue
        for path in {ref['path'],ref['noop'],*ref['controls'].values()}-{None}:
            result=Path(path)/'result_1024.json'
            if not result.exists():incomplete.append(path);continue
            r=load_json(result)
            if r['failure']:failures.append(path);continue
            tasks[path]=(path,ref['query'],[64,256,512,1024],device,True)
    run_evaluations([p for p in tasks.values() if not evaluated_path(p[0]).exists()])
    by=defaultdict(list);atlas=[]
    for ref in refs:
        if ref['program'] is None or not ref['qualified_parent'] or not evaluated_path(ref['path']).exists():continue
        exterior=load_json(evaluated_path(ref['path']))['horizons']
        item={**ref,'exterior':exterior}
        by[(ref['block'],ref['grammar'],ref['query']['init'])].append(item)
        atlas.append({'block':ref['block'],'grammar':ref['grammar'],'index':ref['index'],'init':ref['query']['init'],
                      'physical_hash':ref['program']['program_sha256'],'cost':ref['program']['cost'],
                      'result_path':str(evaluated_path(ref['path'])),'program_path':ref['path'],
                      'retained_all_horizons':True})
    rankings=[]
    for (block,grammar,init),items in sorted(by.items()):
        xs=[[r['exterior'][str(h)]['inner']['accuracy'] for r in items] for h in (64,256,512,1024)]
        correlations={}
        for j,h in enumerate((64,256,512)):
            correlations[str(h)]=None if len(set(xs[j]))<2 or len(set(xs[-1]))<2 else float(spearmanr(xs[j],xs[-1]).statistic)
        candidate_rows=[{'index':r['index'],'inner':r['exterior']['64']['inner']['accuracy']} for r in items]
        promoted={x['index'] for x in promotion(candidate_rows,torch.Generator().manual_seed(seed('B','promotion',block,grammar,init)))}
        # Include every tie at the quartile boundary; do not invent an ordering for tied scores.
        cutoff=float(np.quantile(xs[-1],.75));top={r['index'] for r in items if r['exterior']['1024']['inner']['accuracy']>=cutoff}
        champions={str(h):min(items,key=lambda r:(-r['exterior'][str(h)]['inner']['accuracy'],r['index'])) for h in (64,256,512,1024)}
        rankings.append({'block':block,'grammar':grammar,'init':init,'valid':len(items),'spearman_to_1024':correlations,
                         'top_quartile_count':len(top),'top_quartile_missed_fraction':len(top-promoted)/len(top),
                         'winner_indices':{h:r['index'] for h,r in champions.items()},
                         'inner_selected_outer_accuracy':{h:r['exterior'][h]['B']['accuracy'] for h,r in champions.items()},
                         'outer_maximum_retrospective_only':max(r['exterior']['1024']['B']['accuracy'] for r in items)})
    blocks=load_json(ART/'catalog_B.json')['blocks'];coverage=[];qualified=[]
    for b in blocks:
        counts=[len(by.get((b['id'],g,i),[])) for g in ('G0','G1') for i in range(2)]
        coverage.append({'block':b['id'],'minimum_valid':min(counts),'ranking_supported':min(counts)>=8})
        for i in range(2):qualified.append({'layout':b['layout'],**load_json(parent_path(query(b,i))/'result.json')})
    qualified_fraction=sum(x['qualified'] for x in qualified)/24
    fraction=sum(x['ranking_supported'] for x in coverage)/12
    reasons=[]
    if incomplete:reasons.append('incomplete execution matrix')
    if fraction<.8:reasons.append('insufficient valid ranking coverage')
    if qualified_fraction<.8 or any(not any(q['qualified'] for q in qualified if q['layout']==l) for l in ('SET','SEQUENCE','GRID')):reasons.append('parent qualification coverage')
    # All published aggregates are descriptive; repeated candidates/init are not independent replicates.
    block_miss=[]
    for b in blocks:
        values=[r['top_quartile_missed_fraction'] for r in rankings if r['block']==b['id']]
        if values:block_miss.append({'block':b['id'],'layout':b['layout'],'fraction':float(np.mean(values))})
    mean_miss=float(np.mean([r['fraction'] for r in block_miss])) if block_miss else None
    initialization_stability=[]
    for b in blocks:
        for grammar in ('G0','G1'):
            a={r['index']:r for r in by.get((b['id'],grammar,0),[])}
            c={r['index']:r for r in by.get((b['id'],grammar,1),[])}
            shared=sorted(a.keys()&c.keys());record={'block':b['id'],'grammar':grammar,'shared_candidates':len(shared),'horizons':{}}
            for h in (64,256,512,1024):
                x=[a[i]['exterior'][str(h)]['inner']['accuracy'] for i in shared]
                y=[c[i]['exterior'][str(h)]['inner']['accuracy'] for i in shared]
                record['horizons'][str(h)]={'spearman':None if len(set(x))<2 or len(set(y))<2 else float(spearmanr(x,y).statistic),
                    'winner_agreement':None if not shared else min(shared,key=lambda i:(-a[i]['exterior'][str(h)]['inner']['accuracy'],i))==min(shared,key=lambda i:(-c[i]['exterior'][str(h)]['inner']['accuracy'],i))}
            initialization_stability.append(record)
    paired=[]
    for (block,grammar,init),items in by.items():
        winner=min(items,key=lambda r:(-r['exterior']['1024']['inner']['accuracy'],r['index']))
        q=winner['exterior']['1024'];noop=load_json(evaluated_path(winner['noop']))['horizons']['1024']
        r={'block':block,'layout':winner['query']['layout'],'grammar':grammar,'init':init,
           'B_vs_NOOP_pp':100*(q['B']['accuracy']-noop['B']['accuracy']),
           'A_vs_NOOP_pp':100*(q['A']['accuracy']-noop['A']['accuracy'])}
        for label,p in winner['controls'].items():
            r['B_vs_'+label+'_pp']=None if p is None or not evaluated_path(p).exists() else 100*(q['B']['accuracy']-load_json(evaluated_path(p))['horizons']['1024']['B']['accuracy'])
        if q['memory_Q']['applicable']:
            m=q['memory_Q'];r['Q_memory_reset_pp']=100*(m['second_natural']['accuracy']-m['second_reset']['accuracy'])
            r['Q_memory_permuted_pp']=100*(m['second_natural']['accuracy']-np.mean([x['accuracy'] for x in m['second_permuted']]))
        paired.append(r)
    comparisons={}
    for grammar in ('G0','G1'):
        comparisons[grammar]={}
        for metric in ('B_vs_NOOP_pp','A_vs_NOOP_pp','B_vs_PARAM_pp','B_vs_MAC_pp','Q_memory_reset_pp','Q_memory_permuted_pp'):
            rows=[]
            for b in blocks:
                vals=[r[metric] for r in paired if r['block']==b['id'] and r['grammar']==grammar and r.get(metric) is not None]
                if vals:rows.append({'block':b['id'],'layout':b['layout'],'delta_pp':float(np.mean(vals))})
            comparisons[grammar][metric]=paired_summary(rows)
    result={'stage':'B','gate':{'passed':not reasons,'reasons':reasons},'ranking_coverage_fraction':fraction,
            'qualified_parent_fraction':qualified_fraction,'coverage':coverage,'rankings':rankings,'numerical_failures':sorted(set(failures)),
            'incomplete_paths':sorted(set(incomplete)),'completed_candidate_initializations':len(atlas),'unique_audited_paths':len(tasks),
            'top_quartile_missed_block_mean':mean_miss,'block_misses':block_miss,'hypothesis_H3_not_a_gate':True,
            'inner_selected_comparisons_descriptive':comparisons,'inner_selected_records':paired,
            'initialization_stability':initialization_stability,
            'no_utility_or_ADN_pass_claim':True}
    put(AUDIT/'atlas_B.json',{'entries':atlas,'rejected_attempts':[r for r in load_json(ART/'bank_B.json')['attempts'] if r['reason']]})
    put(AUDIT/'analysis_B.json',result)
    # Only an aggregate eligibility/diagnostic is exposed to the next fixed stage.
    put(ART/'stage_B.json',{'stage':'B','gate':result['gate'],'ranking_coverage_fraction':fraction,
                           'qualified_parent_fraction':qualified_fraction,'top_quartile_missed_block_mean':mean_miss})
    return result


def confirmation():
    if not(ART/'completed_D.json').exists():raise RuntimeError('D compute incomplete')
    manifest=load_json(ART/'references_D.json');refs=manifest['references'];chosen=manifest['chosen']
    device=load_json(ART/'hardware_benchmark.json')['selected']['device'];tasks={};failures=[]
    for ref in refs:
        if not ref['qualified_parent']:continue
        paths={ref['noop']}
        if ref['program'] is not None:paths.update([ref['path'],*ref['controls'].values()])
        for p in paths-{None}:
            result=Path(p)/'result_256.json'
            if not result.exists():raise RuntimeError('D execution matrix incomplete')
            r=load_json(result)
            if r['failure']:failures.append(p);continue
            tasks[p]=(p,ref['query'],[64,256],device,True)
    run_evaluations([p for p in tasks.values() if not evaluated_path(p[0]).exists()])
    outcomes=[]
    for ref in refs:
        if not ref['qualified_parent'] or not evaluated_path(ref['noop']).exists():continue
        noop=load_json(evaluated_path(ref['noop']))['horizons']['256']
        raw=None if ref['program'] is None or not evaluated_path(ref['path']).exists() else load_json(evaluated_path(ref['path']))['horizons']['256']
        selected=raw if raw is not None and raw['inner']['accuracy']>noop['inner']['accuracy'] else noop
        row={k:ref[k] for k in ('block','query','factor','method','role')}
        row.update(policy_B=selected['B']['accuracy'],policy_A=selected['A']['accuracy'],
                   choice='Q' if selected is raw else 'NOOP',raw_B=None if raw is None else raw['B']['accuracy'],
                   noop_B=noop['B']['accuracy'],missing_piece=raw is None,
                   physical_hash=None if ref['program'] is None else ref['program']['program_sha256'])
        row['statics']={}
        for label,p in ref['controls'].items():
            if p is None or not evaluated_path(p).exists():row['statics'][label]=None;continue
            s=load_json(evaluated_path(p))['horizons']['256'];static_selected=s if s['inner']['accuracy']>noop['inner']['accuracy'] else noop
            row['statics'][label]={'policy_B':static_selected['B']['accuracy'],'raw_B':s['B']['accuracy']}
        outcomes.append(row)
    def context_key(r):
        q=r['query'];return(r['block'],q['mechanism'],q['init'],q['q_site'])
    base={context_key(r):r for r in outcomes if r['factor']=='G0M0F0' and r['method']=='walk' and r['role']=='champion'}
    corrected={context_key(r):r for r in outcomes if r['factor']==chosen and r['method']=='walk' and r['role']=='champion'}
    common=sorted(base.keys()&corrected.keys());deltas=[]
    for b in load_json(ART/'catalog_D.json')['blocks']:
        keys=[k for k in common if k[0]==b['id']]
        if keys:deltas.append({'block':b['id'],'layout':b['layout'],'pool_type':b['pool_type'],
                              'delta_pp':float(np.mean([100*(corrected[k]['policy_B']-base[k]['policy_B']) for k in keys])),
                              'contexts':len(keys)})
    summary=paired_summary(deltas);coverage=len(common)/192
    parents=[]
    for b in load_json(ART/'catalog_D.json')['blocks']:
        parents.append({'layout':b['layout'],**load_json(parent_path(query(b))/'result.json')})
        for m in settings()['pilot_mechanisms'][b['layout']]:
            for i in range(2):parents.append({'layout':b['layout'],**load_json(parent_path(query(b,i,mechanism=m,role='transfer'))/'result.json')})
    qualification=sum(r['qualified'] for r in parents)/120
    passed=bool(summary['complete_layouts'] and summary['mean_pp']>=.5 and summary['ci_pp'][0]>0 and summary['positive_layouts']>=2 and coverage>=.9 and qualification>=.8
                and all(any(r['qualified'] for r in parents if r['layout']==l) for l in ('SET','SEQUENCE','GRID')))
    sensitivity=[{'excluded':r['block'],**paired_summary([x for x in deltas if x['block']!=r['block']])} for r in deltas]
    result={'stage':'D','gate':{'passed':passed,'scope':'minimal factory correction only; no automatic ADN pass'},
            'chosen':chosen,'primary_contrast':summary,'blocks':deltas,'coverage':coverage,'qualified_parent_fraction':qualification,
            'leave_one_block_out':sensitivity,'numerical_failures':sorted(set(failures)),'outcomes':outcomes,
            'capacity_summaries':{p:paired_summary([r for r in deltas if r['pool_type']==p]) for p in ('mixed','matched')},
            'full_R1_complete':True,'ADN_trained':False,'GALAXY5_authorized':False}
    put(AUDIT/'analysis_D.json',result)
    put(ART/'stage_D.json',{k:result[k] for k in ('stage','gate','chosen','primary_contrast','coverage','qualified_parent_fraction','full_R1_complete','ADN_trained')})
    return result


def development():
    if not(ART/'completed_C.json').exists():raise RuntimeError('C compute incomplete')
    blocks=load_json(ART/'catalog_C.json')['blocks'];device=load_json(ART/'hardware_benchmark.json')['selected']['device']
    table=[];tasks={};selections={};coverage=[]
    for b in blocks:
        q=query(b);qualified=load_json(parent_path(q)/'result.json')['qualified'];coverage.append(qualified)
        if not qualified:continue
        noop=ART/'search'/b['id']/'NOOP';tasks[str(noop)]=(str(noop),q,[512],device,False)
        for factor in FACTORS:
            selection=load_json(ART/'search'/b['id']/'walk'/factor/'selection.json');selections[(b['id'],factor)]=selection
            champ=selection['champion'];path=noop if champ is None else ART/'search'/b['id']/'walk'/factor/f"attempt_{champ['index']:03d}"/'fit'
            tasks[str(path)]=(str(path),q,[512],device,False)
            table.append({'block':b['id'],'layout':b['layout'],'pool_type':b['pool_type'],'factor':factor,
                          'path':str(path),'champion':champ,'noop':str(noop),'updates':selection['updates'],
                          'measured_training_seconds':selection['measured_training_seconds']})
    run_evaluations([p for p in tasks.values() if not evaluated_path(p[0]).exists()])
    for row in table:
        result=load_json(evaluated_path(row['path']))['horizons']['512'];row.update(outer_B=result['B']['accuracy'],outer_A=result['A']['accuracy'],inner=result['inner']['accuracy'])
    indexed={(r['block'],r['factor']):r for r in table};contrasts={}
    for factor in ('G1M0F0','G0M1F0','G0M0F1'):
        deltas=[{'block':b['id'],'layout':b['layout'],'pool_type':b['pool_type'],
                 'delta_pp':100*(indexed[(b['id'],factor)]['outer_B']-indexed[(b['id'],'G0M0F0')]['outer_B'])}
                for b in blocks if(b['id'],factor) in indexed]
        summary=paired_summary(deltas,confidence=1-.05/3)
        summary['blocks']=deltas;summary['capacity_summaries']={p:paired_summary([r for r in deltas if r['pool_type']==p],confidence=1-.05/3) for p in ('mixed','matched')}
        if factor=='G1M0F0':
            count=sum(bool(r['champion'] and any(op!='IDENTITY' for ops in r['champion']['program']['builder']['edges'] for op in ops)) for r in table if r['factor']==factor)
            coherent=count>0;diagnosis={'champions_with_nonidentity_inner_ops':count,'access_certificate':'technical_certification.static_equivalence'}
        elif factor=='G0M1F0':
            d={}
            for f in ('G0M0F0','G0M1F0'):
                rec=[r for (b,ff),s in selections.items() if ff==f for r in s.get('records',[]) if r['mutation']]
                valid=[r for r in rec if r['reason'] is None]
                d[f]={'delete_fraction':sum(r['mutation']['family']=='DELETE' for r in rec)/max(1,len(rec)),
                      'valid_mean_genes':float(np.mean([len(r['builder']['base']['genes']) for r in valid])) if valid else 0}
            coherent=d['G0M1F0']['delete_fraction']<d['G0M0F0']['delete_fraction'] and d['G0M1F0']['valid_mean_genes']>d['G0M0F0']['valid_mean_genes']
            diagnosis=d
        else:
            miss=load_json(ART/'stage_B.json')['top_quartile_missed_block_mean'];coherent=miss is not None and miss>0
            diagnosis={'bank_top_quartile_missed':miss,'F1_initial_horizon':256,'F0_initial_horizon':64}
        summary['mechanistic_coherence']=coherent;summary['diagnosis']=diagnosis
        summary['eligible']=bool(len(deltas)==12 and summary['complete_layouts'] and summary['mean_pp']>=.5 and summary['ci_pp'][0]>0 and summary['positive_layouts']>=2 and coherent)
        summary['consumed_updates']=sum(r['updates'] for r in table if r['factor']==factor)
        summary['measured_training_seconds']=sum(r['measured_training_seconds'] for r in table if r['factor']==factor)
        contrasts[factor]=summary
    effects={}
    for pos,label in ((0,'G'),(2,'M'),(4,'F')):
        deltas=[]
        for b in blocks:
            rows=[r for r in table if r['block']==b['id']]
            if len(rows)!=8:continue
            means=[np.mean([r['outer_B'] for r in rows if r['factor'][pos+1]==str(i)]) for i in (0,1)]
            deltas.append({'block':b['id'],'layout':b['layout'],'delta_pp':100*(means[1]-means[0])})
        effects[label]=paired_summary(deltas,confidence=1-.05/3)
    eligible=[f for f,c in contrasts.items() if c['eligible']]
    chosen=min(eligible,key=lambda f:(-contrasts[f]['ci_pp'][0],contrasts[f]['measured_training_seconds'],('G1M0F0','G0M1F0','G0M0F1').index(f))) if eligible else None
    interactions={}
    for positions,label in (((0,2),'G:M'),((0,4),'G:F'),((2,4),'M:F'),((0,2,4),'G:M:F')):
        deltas=[]
        for b in blocks:
            rows=[r for r in table if r['block']==b['id']]
            if len(rows)!=8:continue
            contrast=sum(np.prod([1 if r['factor'][p+1]=='1' else -1 for p in positions])*r['outer_B'] for r in rows)
            contrast*=2**len(positions)/8
            deltas.append({'block':b['id'],'layout':b['layout'],'delta_pp':100*contrast})
        interactions[label]=paired_summary(deltas)
    result={'stage':'C','gate':{'passed':chosen is not None,'reason':'one minimal intervention eligible' if chosen else 'no minimal intervention satisfies preregistered gate'},
            'chosen':chosen,'contrasts':contrasts,'main_effects_exploratory':effects,'interactions_exploratory':interactions,'table':table,'qualified_parent_fraction':sum(coverage)/12,
            'full_R1_complete':chosen is None,'D_labels_opened':False,'ADN_trained':False}
    put(AUDIT/'analysis_C.json',result)
    put(ART/'stage_C.json',{k:result[k] for k in ('stage','gate','chosen','qualified_parent_fraction','full_R1_complete','D_labels_opened','ADN_trained')})
    if chosen:put(ART/'chosen_correction.json',{'factor':chosen,'selection_rule':'max adjusted lower bound; cost; G/M/F','contrasts':contrasts})
    return result
