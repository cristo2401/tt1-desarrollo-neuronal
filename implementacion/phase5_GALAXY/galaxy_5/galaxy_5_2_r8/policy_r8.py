"""Contextual action values learned from within-checkpoint two-encounter twins."""
import numpy as np

from organism import Organism, accuracy, fit_visit, grade


def quality(z,y):
    # A smooth public score separates decisions that already tie in accuracy.
    return 1-float(np.minimum((z-y)**2,4).mean())/4


def charge(m,a):
    return .008*len(m.live)/m.capacity + .002*len(m.cold) + .001*(a.op not in ("reuse","shared"))


def limited_menu(actions,t,task,quota):
    # Deterministic, label-free stratification. Pad small menus to exactly the same cost.
    from collections import defaultdict
    from hashlib import blake2b
    def key(item):
        return blake2b(repr((t,task,item)).encode(),digest_size=8).digest()
    groups=defaultdict(list)
    for a in actions:
        category="reuse" if a.op=="reuse" else "new" if a.op in ("reset","grow") else "cold"
        groups[category].append(a)
    ordered=[sorted(group,key=key) for _,group in sorted(groups.items())]
    chosen=[g[i] for i in range(max(map(len,ordered))) for g in ordered if i<len(g)]
    return [chosen[i%len(chosen)] for i in range(quota)]


def public_features(m,e,t,quota=None):
    support_x,support_y=e.support
    mx,my,mt=e.memory
    actions=m.actions()
    if quota is not None:
        actions=limited_menu(actions,t,e.task,quota)
    rows,heuristic=[],[]
    for a in actions:
        v=m.clone()
        v.apply(a,e.task,t)
        native=v.predict(e.task,support_x)
        mem=v.predict_tags(mt,mx)
        immediate=quality(native,support_y)
        protect=quality(mem,my) if len(my) else immediate
        initial_acc=accuracy(native,support_y)
        # Same eight-example public preview and eight withheld support examples per option.
        v.update(e.task,support_x[:8],support_y[:8],mx,my,mt)
        after=v.predict(e.task,support_x[8:])
        fitted=quality(after,support_y[8:])
        learned=accuracy(after,support_y[8:])
        retained=quality(v.predict_tags(mt,mx),my) if len(my) else fitted
        old_routes=[s for old,s in m.routes.items() if old!=e.task]
        src_count=sum(s==a.source for s in old_routes)
        victim_count=sum(s==a.victim for s in old_routes)
        # Count displaced older routes, including loss of a previously occupied archive.
        lost=sum(s is not None and v.routes.get(old) is None for old,s in m.routes.items() if old!=e.task)
        idle=sum(s not in v.routes.values() for s in v.live)
        cost=charge(v,a)
        score=.16*immediate+.34*fitted+.50*retained-cost
        heuristic.append(score)
        rows.append([
            immediate,initial_acc,fitted,learned,protect,retained,retained-protect,fitted-immediate,
            cost,score,t/12,len(old_routes)/5,src_count/5,victim_count/5,lost/5,idle/4,
            len(v.live)/v.capacity,len(v.cold),v.capacity/4,
            float(e.task in m.routes),float(a.source==m.routes.get(e.task)),
            min(13,t-m.touched.get(a.source,-1))/12,min(13,t-m.touched.get(a.victim,-1))/12,
            float(a.op=="grow"),float(a.op in ("wake","wake_reset")),float(a.op in ("reset","wake_reset")),
            float(a.op=="reuse"),float(a.remove=="park"),float(a.remove=="prune"),
            float(m.kind=="fixed"),float(m.kind=="noarchive"),
        ])
    x=np.asarray(rows)
    return actions,np.column_stack((x,x-x.mean(0))),np.array(heuristic)


def choose(m,e,t,policy,models,quota=None):
    if m.kind=="shared":
        return m.actions()[0],1
    actions,x,h=public_features(m,e,t,quota)
    scores=h if policy=="rule" else models[policy].predict(x)
    if not np.isfinite(scores).all():
        raise FloatingPointError("nonfinite action value")
    return actions[int(np.argmax(scores))],len(actions)


def continuation(m,e,t):
    # Fixed one-step teacher continuation. Uses only the next public support and reservoir.
    sx,sy=e.support
    mx,my,mt=e.memory
    actions=m.actions()
    scores=[]
    for a in actions:
        v=m.clone()
        v.apply(a,e.task,t)
        present=quality(v.predict(e.task,sx),sy)
        old=quality(v.predict_tags(mt,mx),my) if len(my) else present
        scores.append(.56*present+.44*old-charge(v,a))
    return actions[int(np.argmax(scores))]


def utility(m,e,panels,a):
    current=grade(m,panels,[e.task])[e.task]
    others=set(m.routes)-{e.task}
    old=np.mean(list(grade(m,panels,sorted(others)).values())) if others else current
    return .45*current+.55*old-charge(m,a)


def collect_twins(stream, witness, cap, kind, gen):
    m=Organism(cap,kind)
    xs,ys,counts,notes=[],[],[],[]
    for t,e in enumerate(stream):
        actions,x,rule=public_features(m,e,t)
        values=[]
        for a in actions:
            v=m.clone()
            v.apply(a,e.task,t)
            fit_visit(v,e)
            q=utility(v,e,witness,a)
            if t+1<len(stream):
                next_e=stream[t+1]
                nxt=continuation(v,next_e,t+1)
                v.apply(nxt,next_e.task,t+1)
                fit_visit(v,next_e)
                q=.65*q+.35*utility(v,next_e,witness,nxt)
            values.append(q)
        values=np.array(values)
        greedy=int(np.argmax(rule))
        idx=int(gen.integers(len(actions))) if gen.random()<.40 else greedy
        xs.append(x)
        ys.append(values-values.mean())
        counts.append(len(actions))
        notes.append(dict(step=t,op=actions[idx].op,draw=idx,probability=.40/len(actions)+.60*(idx==greedy),
            best=actions[int(np.argmax(values))].op,spread=float(values.max()-values.min()),
            rule_regret=float(values.max()-values[greedy]),utility=values.tolist(),
            actions=[[a.op,a.source,a.victim,a.remove] for a in actions]))
        m.apply(actions[idx],e.task,t)
        fit_visit(m,e)
        m.check()
    return np.concatenate(xs),np.concatenate(ys),np.array(counts),notes


def fit_controllers(x,y,counts):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    # Give each decision one vote irrespective of how many legal actions it had.
    weights=np.repeat(1/counts,counts)
    weights/=weights.mean()
    ridge=make_pipeline(StandardScaler(),Ridge(alpha=30))
    ridge.fit(x,y,ridge__sample_weight=weights)
    trees=HistGradientBoostingRegressor(max_iter=90,max_leaf_nodes=15,min_samples_leaf=28,
            learning_rate=.075,l2_regularization=.5,early_stopping=False,random_state=5218)
    trees.fit(x,y,sample_weight=weights)
    return {"ridge":ridge,"trees":trees}
