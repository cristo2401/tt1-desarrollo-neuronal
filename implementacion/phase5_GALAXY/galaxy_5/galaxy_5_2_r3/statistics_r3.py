from collections import Counter
import numpy as np
from design import ART, FAMILIES, contexts, path_for, put, load_json, seed
from selector import LONG, POLICIES

def ci(values,rows,tag):
    """Paired differences are precomputed. Resample recipients within fixed library and family."""
    rand=np.random.default_rng(seed('bootstrap',tag)); samples=[]
    values=np.asarray(values,dtype=float)
    for rep in range(3):
        for family in FAMILIES:
            ix=[i for i,q in enumerate(rows) if q['rep']==rep and q['layout']==family]
            if ix:samples.append(values[rand.choice(ix,(20000,len(ix)),replace=True)].mean(1))
    return dict(mean=float(values.mean()),ci=np.quantile(np.mean(samples,0),[.025,.975]).tolist())

def summarize():
    rows=contexts('EVAL');metrics={p:[] for p in LONG};cheap={p:[] for p in POLICIES}
    effects=[];costpairs=Counter();failures=Counter();gru=[];replicates={};libraries={}
    for rep in range(3):
        lib=load_json(ART/'libraries'/f'{rep}.json')
        libraries[rep]={f:len(lib['families'][f]['macros']) for f in FAMILIES}
    for q in rows:
        audit=load_json(path_for('audit',q));decisions=load_json(path_for('decisions',q))
        screen=load_json(path_for('external_screen',q))
        accuracy=np.asarray(screen['correct'])/np.array(screen['n'])
        primary=accuracy[:,:2].mean(1)
        triples=primary.reshape(-1,3);bank=load_json(path_for('banks',q))
        effects.append(dict(order_minus_shuffle=float((triples[:,1]-triples[:,2]).mean()),
                            order_minus_parent=float((triples[:,1]-triples[:,0]).mean()),
                            shuffle_minus_parent=float((triples[:,2]-triples[:,0]).mean())))
        failures.update(bank['rejects'])
        for t in bank['triples']:
            a,b,c=[arm['row'] for arm in t['arms']]
            costpairs['triples']+=1
            costpairs['equal_parameters']+=len({r['cost']['resident_parameters'] for r in (a,b,c)})==1
            costpairs['equal_macs']+=len({r['cost']['forward_macs_per_example'] for r in (a,b,c)})==1
            costpairs['order_shuffle_same_hash']+=b['program_sha256']==c['program_sha256']
        for p in POLICIES:
            policy=decisions['policies'][p];idx=policy['winner']
            cheap[p].append(dict(accuracy=float(primary[idx]) if idx>=0 else .5,
                menu_ceiling=max(.5,float(primary[policy['menu']].max())),useful_in_menu=int(primary[policy['menu']].max()>=.8),
                fallback=policy['fallback']))
        for p in LONG:
            arm=audit['results'][str(audit['long'][p])];test=arm['B']
            def metric(mode):return sum(test[str(d)][mode]['final_correct'] for d in (1,2))/2048
            primary_score=metric('intact')
            metrics[p].append(dict(primary=primary_score,reset_drop=primary_score-metric('reset'),
                permute_drop=primary_score-metric('permute'),delay4=test['4']['intact']['final_accuracy'],
                A_change=(arm['A_after']-audit['initial_A'])/1024,
                B_change=sum(arm['B_after'][str(d)] for d in (1,2))/2048-primary_score,
                C=arm['C']/1024,original=arm['original']['intact']['final_accuracy'],
                original_noop=audit['results']['-1']['original']['intact']['final_accuracy'],
                params=arm['params'],A_before=audit['initial_A']/1024))
        g=load_json(path_for('gru',q))['metrics']
        gru.append(dict(primary=np.mean([g[str(d)]['intact']['final_accuracy'] for d in (1,2)]),
                        delay4=g['4']['intact']['final_accuracy']))
    def contrast(key,against=True):
        return [a[key]-(b[key] if against else 0) for a,b in zip(metrics['CONTEXT'],metrics['BASE'])]
    main=contrast('primary');primary=ci(main,rows,'primary')
    for rep in range(3):
        replicates[rep]=float(np.mean([v for v,q in zip(main,rows) if q['rep']==rep]))
    retention=ci(contrast('A_change',False),rows,'A')
    transfer=ci(contrast('original'),rows,'transfer')
    def byfamily(measurements):
        return {f:{k:float(np.mean([r[k] for q,r in zip(rows,measurements) if q['layout']==f]))
                   for k in measurements[0]} for f in FAMILIES}
    gate=(primary['mean']>=.02 and primary['ci'][0]>0 and sum(v>0 for v in replicates.values())>=2
          and retention['ci'][0]>=-.02 and transfer['ci'][0]>=-.02)
    fits=list((ART/'fits').rglob('done.json'))+list((ART/'gru_fits').rglob('done.json'))
    summary=dict(primary=primary,replicates={str(k):v for k,v in replicates.items()},
        retention=retention,transfer=transfer,adopt=bool(gate),
        families={p:byfamily(v) for p,v in metrics.items()},cheap={p:byfamily(v) for p,v in cheap.items()},
        causal={k:ci([r[k] for r in effects],rows,k) for k in effects[0]},causal_by_family=byfamily(effects),
        cost_matching=dict(costpairs),rejected_eval=dict(failures),gru=byfamily(gru),
        libraries={str(k):v for k,v in libraries.items()},external_contexts=len(rows),
        trained_fits=len(fits),optimizer_steps=sum(load_json(p)['updates'] for p in fits),
        screen_device=load_json(ART/'benchmark.json')['selected'])
    put(ART/'summary.json',summary)
    print('R3 primary',primary,'replicates',replicates,'adopt',gate,flush=True)
    return summary
