"""Descriptive auditor only; never imported by the scientific worker.

Written after protocol freeze, before evaluation results. No model fitting or
policy changes: report whether predicted orders match realized outer orders.
"""
from collections import defaultdict
import numpy as np
from neurodev_galaxy2.durability import load_json
from galaxy46r3.common import ART, OUT, put
from galaxy46r3.factory import actions
from galaxy46r3.audit_results import key

def ranks(x):
    x=np.asarray(x)
    return np.asarray([sum(x < z)+.5*(sum(x == z)-1) for z in x])

def correlation(x,y):
    a,b=ranks(x),ranks(y)
    if a.std()==0 or b.std()==0:return None
    return float(np.corrcoef(a,b)[0,1])

def main():
    load_json(ART/'complete.json');analysis=load_json(OUT/'analysis.json')
    dd=load_json(ART/'decisions_evaluation.json')['rows']
    groups=defaultdict(list)
    for r in dd:
        if r['method'].startswith('SAFE_') or r['method']=='ADAPTIVE':continue
        i=r['context'];p=load_json(ART/'parents'/i/'result.json')
        aa=actions(load_json(ART/'pools'/(i+'.json')));q=p['query']
        yy=[]
        for a in aa:
            folder=__import__('pathlib').Path(key(q,a))
            yy.append(load_json(OUT/'measurements'/i/(folder.name+'.json'))['B'])
        corr=correlation(r['scores'],yy)
        pair=[(j,k) for j in range(9) for k in range(j+1,9) if abs(yy[j]-yy[k])>.005]
        acc=float(np.mean([float((r['scores'][j]-r['scores'][k])*(yy[j]-yy[k])>0)+
                           .5*float(r['scores'][j]==r['scores'][k]) for j,k in pair])) if pair else None
        groups[r['method'],q['layout']].append({'spearman':corr,'pair_accuracy':acc})
    summary={m:{f:{metric:float(np.mean([r[metric] for r in rr if r[metric] is not None]))
                   if any(r[metric] is not None for r in rr) else None for metric in ('spearman','pair_accuracy')}
                for (mm,f),rr in groups.items() if mm==m} for m in sorted({m for m,f in groups})}
    print(put(OUT/'score_diagnostics.json',{'descriptive_only':True,'policy_changed':False,'scores':summary}))

if __name__=='__main__':main()
