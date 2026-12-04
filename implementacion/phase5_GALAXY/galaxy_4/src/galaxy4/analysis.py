from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import numpy as np

from neurodev_galaxy2.durability import load_json
from .catalog import queries, query_key
from .common import ART, LAYOUTS, METHODS, put
from .experiment import control_specs


def horizon(path, step=256):
    path=Path(path)/'result.json'
    if not path.exists(): return None
    r=load_json(path)
    return None if r['failure'] else r['horizons'].get(str(step))


def collect(blocks):
    pools, missing=[],[]
    for b in blocks:
        selections=[]
        for method in METHODS:
            selections += load_json(ART/'factory'/b['id']/method/'selection.json')['selected']
        for q in queries(b):
            base=ART/'contexts'/query_key(q)
            p=horizon(base/'NOOP')
            if p is None:
                missing.append(q);continue
            candidates=[]
            for i,s in enumerate(selections):
                v=horizon(base/f'Q{i}') if s['program'] is not None else None
                c={'index':i,'program':s['program'],'selection':s,'valid':v is not None,
                   'inner':None if v is None else v['inner']['accuracy'],
                   'outer_B':None if v is None else v['outer']['B']['accuracy'],
                   'outer_A':None if v is None else v['outer']['A']['accuracy'], 'static':{}}
                for label,count in (control_specs(s['program']).items() if s['program'] else []):
                    c['static'][label]=None if count is None else horizon(base/f'Q{i}_STATIC_{count}')
                candidates.append(c)
            pools.append({'query':q,'P':p,'candidates':candidates})
    return pools,missing


def choice(pool, index, label=None):
    p=pool['P']; c=pool['candidates'][index]
    v=c['static'].get(label) if label else None
    if label:
        if v is None: return None
        inner,B,A=v['inner']['accuracy'],v['outer']['B']['accuracy'],v['outer']['A']['accuracy']
    elif c['valid']:
        inner,B,A=c['inner'],c['outer_B'],c['outer_A']
    else:
        inner=-1;B=A=None
    if inner > p['inner']['accuracy']:
        return {'B':B,'A':A,'choice':index}
    return {'B':p['outer']['B']['accuracy'],'A':p['outer']['A']['accuracy'],'choice':'NOOP'}


def size_index(pool):
    return max(range(len(pool['candidates'])), key=lambda i:(
        pool['candidates'][i]['program']['cost']['resident_parameters']
        if pool['candidates'][i]['program'] else -1,-i))


def teacher_index(pool):
    return max(range(len(pool['candidates'])),key=lambda i:(
        pool['candidates'][i]['selection'].get('long_inner',-1),-i))


def mean(values,pools):
    cells=defaultdict(list)
    for v,p in zip(values,pools,strict=True): cells[(p['query']['layout'],p['query']['block'])].append(v)
    layouts=defaultdict(list)
    for (l,_),vs in cells.items(): layouts[l].append(float(np.mean(vs)))
    return None if not layouts else float(np.mean([np.mean(x) for x in layouts.values()]))


def interval(values,pools):
    if not pools: return {'mean_pp':None,'ci95_pp':None,'blocks':0}
    cells=defaultdict(list)
    for v,p in zip(values,pools,strict=True): cells[(p['query']['layout'],p['query']['block'])].append(v*100)
    strata={l:np.array([np.mean(v) for (k,_),v in cells.items() if k==l]) for l in LAYOUTS}
    rng=np.random.default_rng(440034)
    boot=np.mean([rng.choice(v,(4000,len(v))).mean(1) for v in strata.values() if len(v)],axis=0)
    return {'mean_pp':100*mean(values,pools),'ci95_pp':np.quantile(boot,[.025,.975]).tolist(),
            'blocks':len(cells),'descriptive_not_confirmatory':True}


def analyze(blocks, stage):
    if not (ART/f'{stage}_completed.json').exists():
        raise RuntimeError('stage incomplete')
    pools,missing=collect(blocks)
    lookup={(p['query']['block'],p['query']['mechanism'],p['query']['q_site'],p['query']['init']):p for p in pools}
    paired=[]; outcomes=defaultdict(list); decisions=[]
    for p in pools:
        q=p['query']; other=lookup.get((q['block'],q['mechanism'],q['q_site'],1-q['init']))
        if other is None: continue
        i=max(range(6),key=lambda j:(other['candidates'][j]['inner'] if other['candidates'][j]['valid'] else -1,-j))
        cross=choice(p,i)
        size=choice(p,size_index(p)); teacher=choice(p,teacher_index(p))
        uni={metric:float(np.mean([choice(p,j)[metric] for j in range(6)])) for metric in ('A','B')}
        for name,value in [('cross',cross),('size',size),('uniform',uni),('teacher',teacher)]:
            outcomes[name].append(value['B'])
            outcomes[name+'_A'].append(value['A'])
        outcomes['NOOP'].append(p['P']['outer']['B']['accuracy'])
        paired.append(p)
        decisions.append({'query':q,'cross_source_init':1-q['init'],'cross_index':i,'cross_choice':cross['choice'],
                          'size_index':size_index(p),'teacher_index':teacher_index(p)})
    simple_means={n:mean(outcomes[n],paired) for n in ('size','uniform','teacher')}
    best=max(simple_means,key=lambda n:simple_means[n] if simple_means[n] is not None else -1)
    diff=[a-b for a,b in zip(outcomes['cross'],outcomes[best])]
    by_layout={l:mean([v for v,p in zip(diff,paired) if p['query']['layout']==l],
                     [p for p in paired if p['query']['layout']==l]) for l in LAYOUTS}
    coverage=len(paired)/(len(blocks)*8)
    parent_records=[]
    for b in blocks:
        keys={query_key(q,parent=True) for q in queries(b)}
        parent_records += [load_json(ART/'parents'/k/'result.json') for k in sorted(keys)]
    qualified=sum(p['qualified'] for p in parent_records)/max(1,len(parent_records))
    score=mean(diff,paired)
    gate={'passed':bool(score is not None and score>=.005 and coverage>=.8 and qualified>=.8
                       and sum(v is not None and v>0 for v in by_layout.values())>=2),
          'opportunity_pp':None if score is None else score*100,'threshold_pp':.5,
          'pair_coverage':coverage,'qualified_fraction':qualified,
          'best_simple':best,'simple_means':simple_means,'by_layout_pp':{k:None if v is None else v*100 for k,v in by_layout.items()},
          'auditor_not_deployable':True}
    report={'stage':stage,'gate':gate,'pools':len(pools),'planned_pools':len(blocks)*8,
            'opportunity':interval(diff,paired),'decisions':decisions,'missing':missing,
            'reserve_open':False,'galaxy45_open':False,'galaxy5_authorized':False,
            'summary':{},'method_candidates':{}}
    for name in ('cross','size','uniform','teacher'):
        report['summary'][name+'_vs_NOOP']=interval([a-b for a,b in zip(outcomes[name],outcomes['NOOP'])],paired)
        report['summary'][name+'_A_vs_NOOP']=interval([a-p['P']['outer']['A']['accuracy'] for a,p in zip(outcomes[name+'_A'],paired)],paired)
    for method_i,method in enumerate(METHODS):
        for role in range(2):
            index=method_i*2+role
            vals=[];ps=[];staticvals={'PARAM':[],'MAC':[]};staticps={'PARAM':[],'MAC':[]}
            for p in pools:
                c=p['candidates'][index]
                if not c['valid']:continue
                vals.append(c['outer_B']-p['P']['outer']['B']['accuracy']);ps.append(p)
                for label,v in c['static'].items():
                    if v is not None:
                        staticvals[label].append(c['outer_B']-v['outer']['B']['accuracy']);staticps[label].append(p)
            report['method_candidates'][method+('_champion' if role==0 else '_nonchampion')]={
                'vs_NOOP':interval(vals,ps),'coverage':len(ps),
                **{f'vs_{l}':interval(staticvals[l],staticps[l]) for l in staticvals}}
    return put(ART/f'{stage}_analysis.json',report)
