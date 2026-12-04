"""Post-bank descriptive context. Never used for the preregistered C/D decisions.

Adds the random-promotion reference and lets static controls also select their
best inner-validation member. No training, parameter changes or new sampling.
"""
from collections import defaultdict
import math

import numpy as np
from galaxy4r1.common import ART,ROOT,put
from neurodev_galaxy2.durability import load_json


def main():
    from audit_only.analysis import evaluated_path,paired_summary
    analysis=load_json(ROOT/'auditor_artifacts/analysis_B.json')
    refs=load_json(ART/'references_B.json')['references'];groups=defaultdict(list)
    for r in refs:
        if r['program'] is not None and evaluated_path(r['path']).exists():groups[(r['block'],r['grammar'],r['query']['init'])].append(r)
    records=[]
    for (block,grammar,init),items in sorted(groups.items()):
        for h in (64,256,512,1024):
            metric=lambda p:load_json(evaluated_path(p))['horizons'][str(h)]
            q=min(items,key=lambda r:(-metric(r['path'])['inner']['accuracy'],r['index']))
            for label in ('PARAM','MAC'):
                eligible=[r for r in items if r['controls'].get(label) and evaluated_path(r['controls'][label]).exists()]
                if not eligible:continue
                c=min(eligible,key=lambda r:(-metric(r['controls'][label])['inner']['accuracy'],r['index']))
                qm,cm=metric(q['path']),metric(c['controls'][label])
                records.append({'block':block,'layout':q['query']['layout'],'grammar':grammar,'init':init,'horizon':h,'control':label,
                                'Q_index':q['index'],'static_index':c['index'],
                                'Q_parameters':q['program']['cost']['resident_parameters'],
                                'static_parameters':load_json(__import__('pathlib').Path(c['controls'][label])/f'result_1024.json')['identity']['static_count'],
                                'delta_pp':100*(qm['B']['accuracy']-cm['B']['accuracy']),
                                'Q_outer_accuracy':qm['B']['accuracy'],'static_outer_accuracy':cm['B']['accuracy']})
    summaries={}
    for grammar in ('G0','G1'):
        summaries[grammar]={}
        for label in ('PARAM','MAC'):
            summaries[grammar][label]={}
            for h in (64,256,512,1024):
                by=defaultdict(list)
                for r in records:
                    if r['grammar']==grammar and r['control']==label and r['horizon']==h:by[(r['block'],r['layout'])].append(r['delta_pp'])
                aggregated=[{'block':b,'layout':l,'delta_pp':float(np.mean(values))} for (b,l),values in by.items()]
                summaries[grammar][label][str(h)]=paired_summary(aggregated)
    context=[]
    for r in analysis['rankings']:
        expected=1-min(4,r['valid'])/r['valid']
        context.append({'block':r['block'],'grammar':r['grammar'],'init':r['init'],
                        'observed_miss':r['top_quartile_missed_fraction'],'random_four_expected_miss':expected,
                        'excess_miss_over_random':r['top_quartile_missed_fraction']-expected})
    random_context={k:float(np.mean([r[k] for r in context])) for k in ('observed_miss','random_four_expected_miss','excess_miss_over_random')}
    correlations={}
    for h in ('64','256','512'):
        vals=[r['spearman_to_1024'][h] for r in analysis['rankings'] if r['spearman_to_1024'][h] is not None]
        correlations[h]={'mean_across_block_grammar_init':float(np.mean(vals)),'available_groups':len(vals),
                         'not_an_independence_based_interval':True}
    result={'status':'POST_HOC_DESCRIPTIVE_ONLY','gate_influence':False,'new_training':False,
            'stronger_static_rule':'best inner among all available matched controls, independently of Q choice',
            'caveat':'Within mixed-capacity blocks these best choices can have different sizes; not per-piece size matching.',
            'random_promotion_reference':random_context,'rank_correlations':correlations,
            'best_Q_vs_best_static':summaries,'records':records}
    put(ROOT/'auditor_artifacts/supplemental_bank_context.json',result)
    print({k:v for k,v in result.items() if k not in ('records','best_Q_vs_best_static')})
    print({g:{label:v['1024'] for label,v in d.items()} for g,d in summaries.items()})


if __name__=='__main__':main()
