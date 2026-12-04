"""A bounded structural menu with optional in-place protection of old replay responses."""
from dataclasses import asdict, dataclass

import numpy as np

from active_r10 import LabelOracle, Support, coefficient_bank, observed_cells
from adn_r9 import Observations
from controller import representatives
from decision_r11 import QuerySession, preview_rows, validate_memory
from organism import Action, Organism, accuracy, fit_visit
from policy_r8 import quality

STRENGTH = 12.
GROW_COST = .015
EMPTY_SUPPORT = (np.empty((0,8)), np.empty(0))


@dataclass(frozen=True)
class Plan:
    action: Action
    protect: bool = False

    @property
    def kind(self):
        return "grow" if self.action.op=="grow" else ("adapt" if self.protect else "reuse")

    def pack(self):
        return dict(action=asdict(self.action), protect=self.protect)

    @classmethod
    def unpack(cls, value):
        return cls(Action(**value["action"]),value["protect"])


def guard_matrix(model, task, memory):
    x,_,tags = memory
    other = tags!=task
    if not other.any():
        return None
    features = x[other]
    source = model.routes[task]
    tied = np.array([model.routes.get(int(tag))==source for tag in tags[other]])
    jac = np.column_stack((features,features*tied[:,None]))
    return np.linalg.solve(np.eye(16) + (STRENGTH/len(features))*(jac.T@jac),np.eye(16))


def update(model, task, arrays, guard=None):
    if guard is None:
        model.update(task,*arrays)
        return
    source = model.routes[task]
    common,local = model.common,model.live[source]
    model.update(task,*arrays)
    delta = guard @ np.concatenate((model.common-common,model.live[source]-local))
    model.common = common + delta[:8]
    model.live[source] = local + delta[8:]


def commit(model, plan, task, visit, memory):
    if plan.protect and plan.action.op not in ("wake","reuse"):
        raise ValueError("protection requires an existing source")
    model.apply(plan.action,task,visit)
    return guard_matrix(model,task,memory) if plan.protect else None


def advance(model, event, guard=None, first=0, end=12):
    if guard is None:
        fit_visit(model,event,steps=end-first,first=first)
        return
    for j in range(first,end):
        update(model,event.task,(event.current_x[j],event.current_y[j],event.replay_x[j],event.replay_y[j],event.replay_tags[j]),guard)


def acquire(acquisition,model,t,tag,memory,pool,request):
    session = QuerySession(acquisition,model,t,tag,memory,pool,request)
    session.advance(8)
    return session.support


def native_frame(acquisition, model, t, tag, memory, sx, sy):
    options = representatives(model,Observations(tag,EMPTY_SUPPORT,memory),t)[0]
    padded = [options[i%len(options)] for i in range(4)]
    rows = preview_rows(model,padded,t,tag,memory,sx,sy)[:len(options)]
    prior = acquisition.final.prior.predict(rows)
    eligible = [i for i,act in enumerate(options) if act.op in ("wake","reuse") and rows[i,1]==1.]
    legacy = max(eligible,key=lambda i:(rows[i,0],prior[i])) if eligible else int(prior.argmax())
    return options,rows,prior,legacy,bool(eligible)


def native_choice(acquisition,model,t,tag,memory,public):
    sx,sy = public
    opts,_,_,index,_ = native_frame(acquisition,model,t,tag,memory,sx,sy)
    return Plan(opts[index])


def common_support(acquisition, events, cap, initial=None, start=0):
    reference = Organism(cap,"dynamic") if initial is None else initial.clone()
    receipts = []
    for t,v in enumerate(events,start):
        e = v.stream
        oracle = LabelOracle(v.pool_y)
        paid = acquire(acquisition,reference,t,e.task,e.memory,v.pool_x,oracle.request)
        assert len(paid.indices)==8 and paid.indices==oracle.ordered
        plan = native_choice(acquisition,reference,t,e.task,e.memory,paid.presented(v.pool_x))
        reference.apply(plan.action,e.task,t)
        fit_visit(reference,e)
        receipts.append(paid)
    return receipts


@dataclass
class Frame:
    plans: list
    features: np.ndarray
    legacy: int
    strict: int
    guarded: int
    greedy: int
    novel: bool


EXTRA = ("protected","prior","legacy","support_cells","support_error","uncovered","mean_support_margin",
         "worst_support_margin","old_replay_quality","old_replay_accuracy","damaged_replay_quality",
         "post_support_quality","post_support_accuracy","post_old_quality","post_old_accuracy",
         "post_old_change","worst_tag_change","gradient_preserved","shared_old_tags","source_shared",
         "perfect_any","confidence","absolute_error","margin_to_nearest","grow_cost")


def menu(acquisition, model, t, tag, memory, public):
    sx,sy = public
    memory = validate_memory(memory)
    if sx.shape!=(8,8) or sy.shape!=(8,) or not np.isin(sy,(-1,1)).all() or not np.isfinite(sx).all():
        raise ValueError("eight finite, paid observations are required")
    actions,rows,prior,legacy,perfect = native_frame(acquisition,model,t,tag,memory,sx,sy)
    mx,my,mt = memory
    keep = mt!=tag
    ox,oy,ot = mx[keep],my[keep],mt[keep]
    old = model.predict_tags(ot,ox)
    tags = np.unique(ot)
    old_q = quality(old,oy) if len(oy) else 1.
    old_acc = accuracy(old,oy) if len(oy) else 1.
    base_errors = sorted(1-rows[i,1] for i,a in enumerate(actions) if a.op!="grow")
    gap = (base_errors[1]-base_errors[0]) if len(base_errors)>1 else 1.
    cells = len(np.unique(observed_cells(sx)))/8
    confidence = np.min(np.abs(sx[:,1:4]),axis=1).mean()
    options = [Plan(a) for a in actions]
    options += [Plan(a,True) for a in actions if a.op!="grow" and len(oy)]
    values,heuristics = [],[]
    for plan in options:
        i = actions.index(plan.action)
        v = model.clone()
        guard = commit(v,plan,tag,t,memory)
        logits = v.predict(tag,sx)
        old_with_route = v.predict_tags(ot,ox)
        pre_old_q = quality(old_with_route,oy) if len(oy) else 1.
        before = np.r_[v.common,v.live[v.routes[tag]]]
        data = (sx[:4],sy[:4],mx,my,mt)
        if guard is None:
            ratio = 1.
        else:
            normal = v.clone()
            normal.update(tag,*data)
            ordinary = np.r_[normal.common,normal.live[normal.routes[tag]]]-before
            ratio = np.linalg.norm(guard@ordinary)/max(np.linalg.norm(ordinary),1e-10)
        update(v,tag,data,guard)
        post = v.predict(tag,sx[4:])
        later = v.predict_tags(ot,ox)
        post_q,post_acc = quality(post,sy[4:]),accuracy(post,sy[4:])
        retained = quality(later,oy) if len(oy) else post_q
        retained_acc = accuracy(later,oy) if len(oy) else post_acc
        worst = min((quality(later[ot==k],oy[ot==k])-quality(old[ot==k],oy[ot==k]) for k in tags),default=0.)
        shared = sum(v.routes.get(int(k))==v.routes[tag] for k in tags)
        fee = GROW_COST*int(plan.kind=="grow")
        extra = [float(plan.protect),prior[i],float(i==legacy and not plan.protect),cells,1-accuracy(logits,sy),
                 1-cells,np.mean(sy*logits),np.min(sy*logits),old_q,old_acc,pre_old_q,
                 post_q,post_acc,retained,retained_acc,retained-old_q,worst,ratio,len(tags)/5,shared/5,
                 float(perfect),confidence,np.abs(logits-sy).mean(),gap,fee]
        if len(extra)!=len(EXTRA):
            raise AssertionError("feature schema")
        values.append(np.r_[rows[i,:31],extra])
        heuristics.append(.30*quality(logits,sy)+.25*post_q+.45*retained-fee)
    x = np.asarray(values)
    x = np.column_stack((x,x-x[legacy]))
    if not np.isfinite(x).all():
        raise ValueError("nonfinite development features")
    growth = next(i for i,p in enumerate(options) if p.kind=="grow")
    protect = Plan(actions[legacy],True)
    return Frame(options,x,legacy,legacy if perfect else growth,options.index(protect) if protect in options else legacy,
                 int(np.argmax(heuristics)),not perfect)


def receipt(record):
    return Support(record["indices"],record["labels"])
