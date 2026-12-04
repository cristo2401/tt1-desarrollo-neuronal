"""Post-seal diagnostics and accounting, never imported by the worker."""
from collections import Counter
import statistics
import numpy as np
from galaxy52r2.common import ART,OUT,design,settings,POLICIES,CONTINUOUS,FACTORIES,put
from galaxy52r2.auditor import score,count
from galaxy52r2.statistics import interval
from neurodev_galaxy2.durability import load_json

def main():
    assert (OUT/'decision_seal.json').exists() and (OUT/'summary.json').exists()
    records=[load_json(OUT/'contexts'/f"{q['id']}.json") for q in design('EVAL')]
    internal={q['id']:load_json(ART/'contexts'/f"{q['id']}.json") for q in design('EVAL')}
    library=load_json(ART/'learned/library.json');learned=load_json(ART/'learned/final.json')
    n=2*settings()['outer_pairs'];secondary={};families={};costs={}
    def add(category,fit):
        c=costs.setdefault(category,dict(fits=0,updates=0,presentations=0,summed_fit_seconds=0.))
        c['fits']+=1;c['updates']+=fit['updates'];c['presentations']+=fit['presentations'];c['summed_fit_seconds']+=fit['seconds']
    for stage in ('TRAIN','CAL','EVAL'):
        for q in design(stage):
            add(stage+'_parents',load_json(ART/'parents'/q['id']/'result.json')['fit'])
            for p in sorted((ART/'candidates'/q['id']).glob('*/result.json')):
                r=load_json(p)
                if r['status']=='COMPLETE':add(stage+'_candidates',r['fit'])
    for r in internal.values():
        for t in r['continuations'].values():add('EVAL_C',t['fit'])
        for t in r['bridges'].values():add('EVAL_bridge',t['fit'])
    for r in records:add('AUDIT_GRU',r['positive']['fit'])
    for layout in ('SET','GRID'):
        rr=[r for r in records if r['query']['layout']==layout]
        comparisons={}
        for a,b in [('LIBRARY_BASE','RAW_BASE'),('LIBRARY_SPARSE','LIBRARY_DIRECT'),
                    ('RAW_SPARSE','RAW_RIDGE'),('LIBRARY_SPARSE','LIBRARY_RIDGE'),
                    ('LIBRARY_SPARSE','SHUFFLED_SPARSE'),('LIBRARY_DIRECT','RAW_DIRECT')]:
            comparisons[a+'__minus__'+b]=interval([score(r,a)-score(r,b) for r in rr],2*n,tag=(layout,a,b))
        comparisons['factorial_interaction_secondary']=interval([
            score(r,'LIBRARY_SPARSE')-score(r,'LIBRARY_BASE')-score(r,'RAW_SPARSE')+score(r,'RAW_BASE')
            for r in rr],2*n,tag=(layout,'interaction'))
        secondary[layout]=comparisons
        perpolicy={}
        for policy in POLICIES:
            samples=[];params=[];macs=[];macro_uses=0;seconds=updates=presentations=0
            for r in rr:
                q=r['query'];ir=internal[q['id']];mm=ir['menus'][policy];chosen=r['selected'][policy]
                valid=[h for h in mm['ids'] if ir['candidates'][h]['status']=='COMPLETE']
                ceiling=max(sum(r['candidates'][h][str(d)]['intact']['final_correct'] for d in (1,2)) for h in valid)
                samples.append(dict(context=q['id'],selected=chosen,score_correct=score(r,policy),
                                    menu_ceiling_correct=ceiling,regret_correct=ceiling-score(r,policy)))
                params.append(ir['candidates'][chosen]['parameters'])
                f=policy.split('_')[0];bank=load_json(ART/'banks/EVAL'/f"{q['id']}_{f}.json")
                action=next((a for a in bank['bank'] if a['id']==chosen),None)
                if action is not None:
                    macs.append(action['program']['cost']['forward_macs_per_example'])
                    macro_uses+=action['program']['origin']['macro'] is not None
                else:macs.append(0)
                for h in valid:
                    fit=ir['candidates'][h]['fit'];seconds+=fit['seconds'];updates+=fit['updates'];presentations+=fit['presentations']
            perpolicy[policy]=dict(samples=samples,mean_selected_parameters=statistics.mean(params),
                maximum_selected_parameters=max(params),mean_selected_piece_macs=statistics.mean(macs),
                selected_macro_count=macro_uses,imputed_candidate_fit_seconds=seconds,
                imputed_candidate_updates=updates,imputed_candidate_presentations=presentations,
                finite_menu_regret=interval([s['regret_correct'] for s in samples],2*n,tag=(layout,policy,'regret')))
        bankstats={}
        for f in FACTORIES:
            bb=[load_json(ART/'banks/EVAL'/f"{r['query']['id']}_{f}.json") for r in rr]
            rejected=Counter();allprograms=[]
            for b in bb:rejected.update(b['rejected']);allprograms.extend(b['bank'])
            bankstats[f]=dict(programs=len(allprograms),attempts=sum(b['attempts'] for b in bb),
                macro_programs=sum(b['macro_programs'] for b in bb),live=sum(b['live'] for b in bb),
                mean_piece_parameters=statistics.mean(a['program']['cost']['resident_parameters'] for a in allprograms),
                mean_piece_macs=statistics.mean(a['program']['cost']['forward_macs_per_example'] for a in allprograms),
                summed_generation_seconds=sum(b['seconds'] for b in bb),rejected=dict(rejected))
        positive={str(d):interval([r['positive']['metrics'][str(d)]['intact']['final_correct'] for r in rr],n,
                                  tag=(layout,'gru',d)) for d in (1,2,4)}
        pruning={p:dict(attempts=sum(internal[r['query']['id']]['continuations'][p]['pruning']['attempted'] for r in rr),
                        removed=sum(internal[r['query']['id']]['continuations'][p]['pruning']['removed'] for r in rr)) for p in CONTINUOUS}
        families[layout]=dict(policies=perpolicy,banks=bankstats,positive_control=positive,pruning=pruning,
            initial_A=interval([r['initial_A']['intact']['correct'] for r in rr],1024,tag=(layout,'initialA')),
            C={p:interval([r['trajectories'][p]['C']['intact']['correct'] for r in rr],1024,tag=(layout,p,'C')) for p in CONTINUOUS})
    totals={k:sum(c[k] for c in costs.values()) for k in ('fits','updates','presentations','summed_fit_seconds')}
    macros={layout:[dict(id=m['id'],score=m['score'],support=m['support'],gain=m['compression_gain'],
                        excess_utility=m['mean_excess_utility'],tokens=m['tokens'])
                     for m in library['families'][layout]['macros']] for layout in ('SET','GRID')}
    qualified=sum(load_json(ART/'parents'/q['id']/'result.json')['qualified'] for stage in ('TRAIN','CAL','EVAL') for q in design(stage))
    result=dict(families=families,secondary=secondary,costs=costs,totals=totals,qualified_anchors=qualified,
                learned_macros=macros,representation={k:dict(diagnostics=v['dictionary_diagnostics'],
                    calibration=v['calibration_scores'],selected=v['selected']) for k,v in learned['families'].items()},
                cost_note='summed fit time is not wall time; cache shares compute across policies; generation timing is order-dependent',
                learning_replicates=1,conditional_on_frozen_learned_models=True)
    put(OUT/'diagnostics.json',result)
    print(dict(totals=totals,qualified=qualified,macros={k:len(v) for k,v in macros.items()}))

if __name__=='__main__':main()
