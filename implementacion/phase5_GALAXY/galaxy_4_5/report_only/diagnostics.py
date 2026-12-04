"""Descriptive diagnostics only; never feed these held-out results back to a selector."""
from collections import defaultdict,Counter
import numpy as np
from neurodev_galaxy2.durability import load_json
from galaxy45.common import ART,OUT,put
from galaxy45.experiment import path_for
from galaxy45.learning import ranks


def main():
    a=load_json(OUT/'analysis.json');raw=a['per_block'];byfamily={}
    for family in sorted({r['mechanism'] for r in raw}):
        byfamily[family]={}
        for m in ('PARENT','NOOP','SINGLE','INDEPENDENT','FULL','BLIND','COMPACT','SIZE_LOCAL','FULL_PARAM','FULL_CONSERVE','CAUTIOUS'):
            rs=[r for r in raw if r['mechanism']==family and r['method']==m]
            if rs:byfamily[family][m]={v:100*float(np.mean([r[v] for r in rs])) for v in ('A','B')}
    props=load_json(ART/'proposals_evaluation.json')['rows'];decisions=load_json(ART/'decisions_evaluation.json')['rows']
    selected={(r['context'],r['seed'],r['method']):r for r in decisions}
    choices=Counter();headroom=[];delta=[];params=[];mechanisms=Counter()
    for r in props:
        if r['method']!='FULL':continue
        i=r['context'];q=load_json(ART/'parents'/i/'result.json')['query'];picked=selected[i,r['seed'],'FULL']['action']
        if picked['action']=='NOOP':choices['NOOP']+=1
        elif picked['id']==r['first']['id']:choices['first']+=1
        elif picked['id']==r['second']['id']:choices['second']+=1
        else:raise AssertionError('selection outside declared proposals')
        def measured(action):return load_json(OUT/'measurements'/i/(path_for(q,action,'final',256)[0].name+'.json'))['B']
        first=measured(r['first']);second=measured(r['second']);final=measured(picked)
        nooprow=next(d for d in decisions if d['context']==i and d['method']=='NOOP')
        noop=measured(nooprow['action'])
        headroom.append({'context':i,'seed':r['seed'],'oracle_over_selected_pp':100*(max(first,second,noop)-final),
            'selected_over_first_pp':100*(final-first),'second_over_first_pp':100*(second-first)})
        if picked['program']:
            params.append(picked['program']['cost']['resident_parameters'])
            mechanisms.update(g['kind'] for g in picked['program']['genome']['genes'])
    errs=a['prediction_errors'];x=ranks([r['prediction'] for r in errs]);y=ranks([r['observed_delta'] for r in errs])
    correlation=None if min(x.std(),y.std())==0 else float(np.corrcoef(x,y)[0,1])
    radius=load_json(ART/'calibration.json')['absolute_error_radius'];accepted=[r for r in errs if r['prediction']>radius]
    result={'scope':'descriptive after frozen evaluation; no new training, selection or rescue hypothesis',
        'per_family_percent':byfamily,'FULL_selected_origin':dict(choices),'FULL_gene_counts':dict(mechanisms),
        'FULL_Q_parameters':{'max':max(params) if params else 0,'mean':float(np.mean(params)) if params else 0},
        'FULL_hindsight_local_headroom':{'rows':headroom,'mean_oracle_over_selected_pp':float(np.mean([r['oracle_over_selected_pp'] for r in headroom])),
            'mean_selected_over_first_pp':float(np.mean([r['selected_over_first_pp'] for r in headroom])),
            'mean_second_over_first_pp':float(np.mean([r['second_over_first_pp'] for r in headroom])),
            'note':'oracle sees exterior labels, is not deployable, and covers only the two already proposed candidates'},
        'FULL_delta_prediction':{'descriptive_spearman_pooled_seeds':correlation,
            'MAE_pp':100*float(np.mean([r['error'] for r in errs])),
            'RMSE_pp':100*float(np.sqrt(np.mean([r['error']**2 for r in errs]))),
            'accepted_revisions':len(accepted),'accepted_nonpositive_actual_delta_fraction':float(np.mean([r['observed_delta']<=0 for r in accepted])) if accepted else None}}
    put(OUT/'descriptive_diagnostics.json',result)
    print({k:v for k,v in result.items() if k not in ('per_family_percent','FULL_hindsight_local_headroom')})


if __name__=='__main__':main()
