"""Paired estimands by independent league, including dependence between payoff twins."""
from collections import Counter
from functools import lru_cache
import numpy as np
from scipy.stats import spearmanr
from design_r2 import (ARMS,ACTIONS,SETUPS,KNOWN,WORLDS,CUTS,SIZES,GROUP,PAIRS,OUT,boot,interval,
                       group_file,read_group,save_json)
from selector_r2 import read_policies

PANELS=("principal","replica")
GROUPINGS={"todas":[0,1,2],"preservable":[0,1],"libre":[0],"inactiva":[1],"unica":[2]}

@lru_cache(maxsize=8)
def bootstrap_weights(n,panel):
    draws=boot(n,panel)
    counts=np.zeros((len(draws),n),dtype=np.int16)
    np.add.at(counts,(np.arange(len(draws))[:,None],draws),1)
    return counts.astype(float)/n

def intervals(values,panel):
    x=np.asarray(values,dtype=float)
    n=len(x)
    reps=bootstrap_weights(n,panel)@x.reshape(n,-1)
    lo,hi=np.quantile(reps,[.025,.975],axis=0)
    return np.stack((x.mean(0),lo.reshape(x.shape[1:]),hi.reshape(x.shape[1:])),axis=-1).tolist()

def scores4(values):
    x=np.asarray(values)
    return np.concatenate((x,x[...,:2].mean(-1,keepdims=True)),axis=-1)

def load_rows(kind,world,panel):
    rows=[]
    for first in range(0,SIZES[panel],GROUP):
        rows.extend(read_group(group_file(kind,world,panel,first))["rows"])
    expected=[(i,s,j) for i in range(SIZES[panel]) for s in SETUPS for j in (0,1)]
    assert [(r["league"],r["setup"],r["member"]) for r in rows]==expected
    return rows

def league(world,panel):
    rows=load_rows("liga",world,panel)
    n=SIZES[panel]
    def shape(arr):
        x=np.asarray(arr)
        return x.reshape(n,len(SETUPS),2,*x.shape[1:])
    anchor=shape([r["anchor"][0] for r in rows])
    scores={a:shape(scores4([r["arms"][a]["scores"] for r in rows])) for a in ARMS}
    first=shape([r["arms"]["aprendido"]["events"][0]["choice"]=="explorar" for r in rows])
    # The returned per-league arrays are used for paired comparisons between payoff rules.
    per=dict(explore_initial=first[:,:2].mean((1,2))*100,
             advantage_rule=(scores["aprendido"]-scores["regla"])[:,:2,:,-1,3].mean((1,2)))
    result={}
    for group,indices in GROUPINGS.items():
        def avg(x):
            return x[:,indices].mean((1,2))
        subsets=[r for r in rows if SETUPS.index(r["setup"]) in indices]
        item=dict(arms={},contrasts={},anchor=interval(avg(anchor),panel),members=len(subsets))
        for a in ARMS:
            s=avg(scores[a])
            cases=[r["arms"][a] for r in subsets]
            events=[e for c in cases for e in c["events"]]
            initial=[c["events"][0] for c in cases]
            diff=s-avg(scores["reusar"])
            crossing=[np.trapezoid(diff[:,:i+1,3],x=CUTS[:i+1],axis=1)/CUTS[i] for i in range(1,len(CUTS))]
            accum=intervals(np.stack(crossing,axis=1),panel)
            def sustained(j):
                return next((CUTS[t+1] for t in range(4) if all(v[j]>0 for v in accum[t:])),None)
            item["arms"][a]=dict(curve=intervals(s,panel),delta=intervals(diff,panel),
                change_A=interval(s[:,-1,0]-avg(anchor),panel),
                changes_B_from_0=interval(s[:,-1,1]-s[:,0,1],panel),
                choices=dict(Counter(e["choice"] for e in events)),
                first=dict(Counter(e["choice"] for e in initial)),n_events=len(events),
                actual_growth=sum(e["op"]=="grow" for e in events),displaced=sum(e["victim"]>=0 for e in events),
                broken_routes=sum(len(e["lost_routes"]) for e in events),
                body_mean=float(np.mean([c["body_sum"]/64 for c in cases])),
                body_max=max(e["body"] for e in events),
                different_opponents=float(np.mean([len(set(c["peer"])) for c in cases])),
                official_vs={r:interval(avg(shape([v["arms"][a]["crossplay"][r] for v in rows])),panel)
                              for r in ("reusar","regla")},
                cum_balance=accum,break_even=sustained(0),break_even_lower=sustained(1))
        for a in ARMS:
            if a!="aprendido":
                item["contrasts"][a]=intervals(avg(scores["aprendido"]-scores[a]),panel)
        ev_full=[e for r in subsets for e in r["arms"]["aprendido"]["events"]]
        ev_copy=[e for r in subsets for e in r["arms"]["copia_acoplada"]["events"]]
        active=[(a,b) for a,b in zip(ev_full,ev_copy,strict=True) if a["op"]=="grow"]
        item["yoked"]=dict(constructions=len(active),same_victim=sum(a["victim"]==b["victim"] for a,b in active),
                           same_target=sum(a["target"]==b["target"] for a,b in active))
        item["initial_explore"]=interval(100*avg(first),panel)
        result[group]=item
    cond=result["todas"]["contrasts"]["reusar"][-1]
    vs_yoked=result["preservable"]["contrasts"]["copia_acoplada"][-1]
    return result,per,dict(retains_A=cond[0][1]>-3,balanced_floor=cond[3][1]>-3,
                           target_improvement=cond[3][0]>=3 and cond[3][1]>0,
                           init_B=vs_yoked[1][1]>0,init_balance=vs_yoked[3][1]>0)

def single(world,panel):
    rows=load_rows("gemelos",world,panel)
    scores=np.asarray([[np.asarray(r["arms"][a]["scores"])[2:,:2].mean(0) for a in ACTIONS] for r in rows])
    gains=scores-scores[:,:1]
    x=np.asarray([r["arms"]["reusar"]["events"][0]["features"] for r in rows])
    policy=read_policies("congelado")["aprendido"]
    ids=policy.indices(x)
    v=gains[np.arange(len(ids)),ids]
    best=gains.mean(2).max(1)
    def paired(arr):
        return intervals(arr.reshape(SIZES[panel],-1).mean(1),panel)
    groups={}
    for k,action in enumerate(ACTIONS):
        idx=ids==k
        groups[action]=dict(count=int(idx.sum()),positive=int(np.count_nonzero(v[idx].mean(1)>0)),
                            realized_balance=float(v[idx].mean()) if idx.any() else None)
    return dict(choices=groups,isolated_A=paired(v[:,0]),isolated_B=paired(v[:,1]),balance=paired(v.mean(1)),
                empirical_oracle=paired(best),regret=paired(best-v.mean(1)),
                gain_vs_always_copy=paired(v.mean(1)-gains[:,1].mean(1)))

def volume():
    output=Counter()
    def add(kind,world,panel):
        n=SIZES[panel]
        actors=2*n
        variants=actors*len(SETUPS)
        narms=len(ACTIONS) if kind=="gemelos" else (5 if panel=="ensayo" else len(ARMS))
        per_exam=2*PAIRS*(2 if world=="morpho" else 1)
        prior=sum((0,16,0,32,0,48,0,32)[g%8]*2*GROUP*len(SETUPS) for g in range(n//GROUP)) if kind=="gemelos" else 0
        return dict(educacion=actors*48,exposicion=variants*4+prior,sparring=variants*56 if kind=="gemelos" else 0,
                    practica=variants*narms*64,examenes=actors*per_exam+variants*narms*per_exam*len(CUTS),
                    cruces=variants*narms*2*PAIRS*2 if kind=="liga" and panel!="ensayo" else 0)
    for p in SIZES:
        worlds=KNOWN if p not in PANELS else WORLDS
        kinds=("gemelos","liga") if p in PANELS else (("liga",) if p=="ensayo" else ("gemelos",))
        for k in kinds:
            for w in worlds:
                output.update(add(k,w,p))
    return dict(output)

def analyze():
    results={}
    decisions=[]
    for panel in PANELS:
        results[panel]={}
        paired={};test={}
        for world in WORLDS:
            living,pairs,conditions=league(world,panel)
            results[panel][world]=dict(liga=living,gemelos=single(world,panel))
            paired[world]=pairs
            test[world]=conditions
        frequency=interval(paired["opuesta"]["explore_initial"]-paired["continua"]["explore_initial"],panel)
        rule=interval((paired["opuesta"]["advantage_rule"]+paired["continua"]["advantage_rule"])/2,panel)
        gates=dict(improves_opposite=test["opuesta"]["target_improvement"],
                   A_by_world={w:test[w]["retains_A"] for w in KNOWN},
                   balance_by_control={w:test[w]["balanced_floor"] for w in ("continua","morpho")},
                   init_B=test["opuesta"]["init_B"],init_balance=test["opuesta"]["init_balance"],
                   responds_to_payoff=frequency[1]>0,beats_rule=rule[1]>0)
        gates["replaces_reuse"]=gates["improves_opposite"] and all(gates["A_by_world"].values()) and all(gates["balance_by_control"].values())
        results[panel]["decision"]=dict(gates=gates,first_explore_opposite_minus_compatible=frequency,
                                        average_vs_rule_protectable=rule)
        decisions.append(gates)
    counts=volume()
    out=dict(panels=results,columns=["A","B","puntos_oficiales","balance_AB"],counts=counts,total_games=sum(counts.values()),
             registered=dict(replacement=all(e["replaces_reuse"] for e in decisions),
                             initialization=all(e["init_B"] and e["init_balance"] for e in decisions),
                             recognition=all(e["responds_to_payoff"] for e in decisions),
                             beats_rule=all(e["beats_rule"] for e in decisions)))
    save_json(OUT/"resultados.json",out)
    return out
