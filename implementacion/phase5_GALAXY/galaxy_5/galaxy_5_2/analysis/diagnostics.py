"""Post-seal descriptive analysis. Never consumed by selection or training."""
from collections import Counter
from pathlib import Path
import statistics
from galaxy52.common import ART, OUT, design, put, initialize_worker
from galaxy52.runtime import restore
from galaxy52.audit import outer
from galaxy52.training import measure
from galaxy52.statistics import interval
from neurodev_galaxy2.durability import load_json

def hit(fit, target):
    for r in fit['curves']:
        if r['metrics']['intact']['final_accuracy'] >= target:
            return r['update']
    return None

def main():
    initialize_worker('cpu')
    assert (OUT/'decision_seal.json').exists() and (OUT/'summary.json').exists()
    result = dict(families={}, costs={}, comparisons_secondary=True)
    costs = {}
    qualified=0
    all_hashes=set()
    for family in ('SET','GRID'):
        rows=[load_json(ART/'contexts'/f"{q['id']}.json") for q in design() if q['layout']==family]
        external=[load_json(OUT/'contexts'/f"{r['query']['id']}.json") for r in rows]
        chosen=[]; recovery=[]; parent_counts=[]; steps={}; labels=[]; maxparams=[]
        for r, er in zip(rows,external):
            q=r['query']; qualified+=int(r['parent']['qualified'])
            bank=load_json(ART/'pools'/f"{q['id']}.json")
            all_hashes.update(a['id'] for a in bank['bank'])
            a=next(a for a in bank['menu'] if a['id']==r['selected']['LONG'])
            gen=[] if a['program'] is None else a['program']['builder']['base']['genes']
            best=max(c['intact']['final_correct'] for c in er['candidates'].values() if 'intact' in c)
            selected=er['candidates'][r['selected']['LONG']]['intact']['final_correct']
            chosen.append(dict(context=q['id'], id=a['id'], genes=gen,
                               cost=None if a['program'] is None else a['program']['cost'],
                               total_parameters=r['candidates'][a['id']]['parameters'],
                               outer_correct=selected, finite_menu_best_correct=best,
                               finite_menu_regret_correct=best-selected,
                               live_candidates=bank['live_count'],
                               same_as_short=r['selected']['SHORT']==a['id'],
                               same_as_size=r['selected']['SIZE']==a['id']))
            for cr in r['candidates'].values():
                if cr['status']=='COMPLETE':maxparams.append(cr['parameters'])
            m,_=restore(r['parent']['fit']['checkpoint'])
            parent_counts.append(measure(m,'A',outer(q,'A'))['intact']['correct'])
            rr=r['recovery']
            if rr['eligible']:
                recovery.append(dict(context=q['id'],target=rr['target'],damage_drop=rr['damage_drop'],
                                     repair_hit=hit(rr['fits']['REPAIR'],rr['target']),
                                     fresh_hit=hit(rr['fits']['FRESH_FROM_A'],rr['target']),
                                     exact_reactivation=rr['reactivation_exact']))
            segments=[('parent',r['parent']['fit'])]
            segments += [('candidates',c['fit']) for c in r['candidates'].values() if c['status']=='COMPLETE']
            segments += [('C_trajectories',t['C_fit']) for t in r['trajectories'].values()]
            segments += [('variants',v['fit']) for v in r['variants'].values()]
            segments += [('recovery',f) for f in rr.get('fits',{}).values()]
            segments += [('positive_control',er['positive']['fit'])]
            for category, f in segments:
                v=costs.setdefault(category,dict(fits=0,updates=0,presentations=0,summed_cpu_seconds=0.))
                v['fits']+=1;v['updates']+=f['updates'];v['presentations']+=f['presentations'];v['summed_cpu_seconds']+=f['seconds']
        n=len(rows)
        recsummary={}
        for key in ('repair_hit','fresh_hit'):
            v=[r[key] for r in recovery if r[key] is not None]
            recsummary[key]=dict(eligible=len(recovery),reached=len(v),censored=len(recovery)-len(v),
                                 median_reached=statistics.median(v) if v else None,
                                 mean_capped_512=sum(r[key] if r[key] is not None else 512 for r in recovery)/len(recovery) if recovery else None)
        originals={name:interval([r['variants'][name]['intact']['final_correct']-r['variants'][name]['reset']['final_correct']
                                  for r in external],512,tag=(family,name,'resetdrop_descriptive'))
                   for name in ('ORIGINAL','ORIGINAL_NOOP')}
        result['families'][family]=dict(chosen=chosen,selected_opcode_counts=dict(Counter(g['kind'] for a in chosen for g in a['genes'])),
            same_as_short=sum(a['same_as_short'] for a in chosen),same_as_size=sum(a['same_as_size'] for a in chosen),
            selected_parameter_mean=statistics.mean(a['total_parameters'] for a in chosen),maximum_parameters=max(maxparams),
            finite_menu_regret=interval([a['finite_menu_regret_correct'] for a in chosen],1024,tag=(family,'menu_regret')),
            recovery_records=recovery,recovery=recsummary,original_reset_drops=originals,
            A_before=interval(parent_counts,1024,tag=(family,'A_before')),
            A_after=interval([r['trajectories']['LONG']['A']['intact']['correct'] for r in external],1024,tag=(family,'A_after')),
            A_retention=interval([r['trajectories']['LONG']['A']['intact']['correct']-before for r,before in zip(external,parent_counts)],1024,tag=(family,'A_retention')),
            C_after=interval([r['trajectories']['LONG']['C']['intact']['correct'] for r in external],1024,tag=(family,'C_after')))
    result.update(costs=costs,qualified_anchors=qualified,unique_programs= len(all_hashes),bank_entries=32*128)
    result['totals']={k:sum(v[k] for v in costs.values()) for k in ('fits','updates','presentations','summed_cpu_seconds')}
    put(OUT/'diagnostics.json',result)
    print(dict(costs=result['totals'],qualified=qualified,unique_programs=len(all_hashes)))

if __name__=='__main__':main()
