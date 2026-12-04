"""Post-hoc descriptive audit. No additional adaptation or policy fitting."""
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import torch
from galaxy35.common import initialize
from galaxy35.training import measure
from galaxy4r1.runtime import restore
from neurodev_galaxy2.durability import load_json, load_checkpoint
from galaxy4dna.common import ART, OUT, PROFILES, POLICY_SEEDS, put
from galaxy4dna.experiment import panels, path_for
from galaxy4dna.learning import load_policy, model_path
from galaxy4dna.audit import bootstrap


def main():
    initialize()
    result=load_json(OUT/'analysis_evaluation.json')
    decisions=load_json(ART/'decisions_evaluation.json')['rows']
    ids=load_json(ART/'parents_evaluation.json')['qualified_ids']
    parents={i:load_json(ART/'parents'/i/'result.json') for i in ids}
    parent_scores=[]
    for i,p in parents.items():
        m,_=restore(ART/'parents'/i/'checkpoint.json'); d=panels(p['query'],outer=True)
        parent_scores.append({'id':i,'A':measure(m,d['a_eval'],torch.device('cpu'))['accuracy'],
                             'B':measure(m,d['b_eval'],torch.device('cpu'))['accuracy']})
    families=defaultdict(list)
    for r in result['per_block']:
        families[r['profile'],r['method'],r['task']].append(r)
    family_rows=[{'profile':p,'method':m,'task':t,'blocks':len(rows),
        **{k:100*float(np.mean([r[k] for r in rows])) for k in ('A','B')}} for (p,m,t),rows in families.items()]
    policy_rows=[]
    for profile in PROFILES:
        for s in POLICY_SEEDS:
            sup=load_policy(profile,s,'SUP').state_dict(); rl=load_policy(profile,s,'RL').state_dict()
            saved=load_checkpoint(model_path(profile,s,'RL'),device=torch.device('cpu'))
            equal=load_checkpoint(model_path(profile,s,'SUP_EQUAL'),device=torch.device('cpu'))
            policy_rows.append({'profile':profile,'seed':s,
                'prior_unchanged':all(torch.equal(v,rl[k]) for k,v in sup.items() if k.startswith('prior.')),
                'parameter_delta_l2':float(sum((v-rl[k]).square().sum() for k,v in sup.items()).sqrt()),
                'episodes':len(saved['history']),
                'unique_context_actions':len({(r['context_id'],r['action_id']) for r in saved['history']}),
                'minimum_behavior_probability':min(r['probability'] for r in saved['history']),
                'SUP_EQUAL_fit_steps':equal['step']})
    actions=defaultdict(Counter); sizes=defaultdict(list); gates=defaultdict(list)
    for r in decisions:
        if r['method']!='RL':continue
        p=parents[r['context']]; a=p['menu']['actions'][r['index']]
        family='NOOP' if a['action']=='NOOP' else ('KEEP' if a['edit'] is None else a['edit']['family'])
        actions[r['profile']][family]+=1
        if a['program']:
            sizes[r['profile']].append(a['program']['cost']['resident_parameters'])
            path,_=path_for(p['query'],a)
            model,_=restore(path/'checkpoint.json')
            gates[r['profile']].append(abs(float(model.gates['Q'].detach().tanh())))
    summary={p:{'edits':dict(actions[p]),'Q_parameters_min':min(sizes[p]),
        'Q_parameters_max':max(sizes[p]),'Q_parameters_mean':float(np.mean(sizes[p])),
        'mean_abs_Q_tanh_gate':float(np.mean(gates[p]))} for p in PROFILES}
    data={ (r['profile'],r['method'],r['context']):r for r in result['per_block']}
    comparisons={}
    for method in ('RL','SUP','SUP_EQUAL','GLOBAL'):
        keys=[i for i in ids if ('B',method,i) in data and ('BALANCED',method,i) in data]
        comparisons[method]={}
        for metric in ('A','B'):
            comparisons[method][metric]=bootstrap([data['BALANCED',method,i][metric]-data['B',method,i][metric] for i in keys],
                [parents[i]['query']['mechanism'] for i in keys])
    timings=load_json(ART/'inference_timing_evaluation.json')['rows']
    out={'post_hoc_descriptive':True,'additional_training':0,
         'parent_without_B_adaptation':{k:100*float(np.mean([r[k] for r in parent_scores])) for k in ('A','B')},
         'parent_per_block':parent_scores,'family_results':family_rows,
         'RL_updates':policy_rows,'RL_selected_structure':summary,
         'BALANCED_minus_B_profile':comparisons,
         'controller_inference_mean_ms':1000*float(np.mean([r['seconds'] for r in timings])),
         'evaluation_actions_per_context':{i:len(p['menu']['actions']) for i,p in parents.items()},
         'mean_enumeration_seconds':float(np.mean([p['enumeration_seconds'] for p in parents.values()])),
         'mean_context_probe_seconds':float(np.mean([p['context_probe_seconds'] for p in parents.values()]))}
    put(OUT/'supplemental_context.json',out)
    print({k:v for k,v in out.items() if k not in ('family_results','parent_per_block','evaluation_actions_per_context')})


if __name__=='__main__':main()
