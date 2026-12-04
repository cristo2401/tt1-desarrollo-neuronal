"""On-policy episodic gradients on the two physical TT1 heads and the deployed R13 menu."""
import numpy as np
from anatomy53 import Body, CODES, padded_memory, select
from life53 import Router
from organism import Action
from risk53 import policy
from world71 import HORIZON, seed

BITS = CODES[4]
COMPASS = BITS[[0, 1, 3, 2]]
CANDIDATES = {"historico": (BITS, .90), "brujula": (COMPASS, .90),
              "brujula_lento": (COMPASS, .40), "brujula_rapido": (COMPASS, 1.80)}
RATE, DISCOUNT = .90, .82
EDUCATION, PRACTICE_A = 4, 8
SUPPORT = np.array([2, 7, 12, 17, 22, 27, 32, 37])
RESERVOIR = 48


def distribution(z, code):
    score = z @ code.T
    exp = np.exp(score - score.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def discounted(rewards):
    out = np.empty(len(rewards))
    running = 0.
    for i in reversed(range(len(rewards))):
        running = rewards[i] + DISCOUNT * running
        out[i] = running
    return out


def signal(trajectory, baseline, code):
    p, a = trajectory["p"], trajectory["action"]
    returns = discounted(trajectory["reward"])
    advantage = returns - baseline
    slope = (code[a] - p @ code) * advantage[:, None]
    return returns, slope


class FourScores:
    """Trainable diagnostic with unrestricted logits, or a fixed two-bit body without development."""
    def __init__(self, bits, option="historico"):
        code, self.rate = CANDIDATES[option]
        self.code = code if bits else np.eye(4)
        self.w = np.zeros((8, self.code.shape[1]))
        self.base = np.zeros(HORIZON)

    def views(self):
        return self.w[None], np.zeros((1, 4)), 0, [0]

    def update(self, trace):
        target, slope = signal(trace, self.base, self.code)
        self.w += self.rate * trace["x"].T @ slope / len(slope)
        self.base = .90 * self.base + .10 * target


class Life:
    def __init__(self, kind, cap, identity, option="historico"):
        self.option = option
        self.code, self.rate = CANDIDATES[option]
        self.kind = kind
        self.body = Body(cap, "fixed" if kind == "banco" else "dynamic")
        for head in self.body.heads:
            action = Action("reuse", 0) if kind == "banco" else Action("grow", 0)
            head.apply(action, 0, 0)
            head.check()
        self.router = Router()
        self.tag = 0
        self.guard = np.eye(16)
        self.guard_source = 0
        self.age = 0
        self.identity = identity
        self.base = np.zeros(HORIZON)
        self.memory = []
        self.seen = 0

    def snapshot(self):
        return dict(kind=self.kind, option=self.option, body=self.body.snapshot(), router=self.router.snapshot(), tag=self.tag,
                    guard=self.guard.tolist(), guard_source=self.guard_source, age=self.age, identity=self.identity,
                    base=self.base.tolist(), memory=self.memory, seen=self.seen)

    @classmethod
    def restore(cls, snap):
        import copy
        v = cls.__new__(cls)
        v.kind, v.body = snap["kind"], Body.restore(snap["body"])
        v.option = snap["option"]
        v.code, v.rate = CANDIDATES[v.option]
        v.router = Router.restore(snap["router"])
        v.tag, v.guard_source = snap["tag"], snap["guard_source"]
        v.guard = np.array(snap["guard"])
        v.age, v.seen, v.identity = snap["age"], snap["seen"], snap["identity"]
        v.base, v.memory = np.array(snap["base"]), copy.deepcopy(snap["memory"])
        return v

    def views(self):
        """Only resident branches can answer. The archive becomes readable after a physical wake."""
        h = self.body.heads[0]
        tags = [k for k in sorted(self.router.prototypes) if h.routes.get(k) in h.live]
        tags = tags or [self.tag]
        weights = []
        for k in tags:
            weights.append(np.column_stack([m.common + m.live[m.routes[k]] for m in self.body.heads]))
        proto = np.array([self.router.prototypes.get(k, np.zeros(4)) for k in tags])
        return np.array(weights), proto, tags.index(self.tag) if self.tag in tags else 0, tags

    def remember(self, trace, targets, returns):
        random = np.random.default_rng(seed(self.identity, "reservoir", self.age))
        for i, (x, y, tag, a) in enumerate(zip(trace["x"], targets, trace["tag"], trace["action"], strict=True)):
            self.seen += 1
            j = self.seen - 1 if self.seen <= RESERVOIR else int(random.integers(self.seen))
            if j < RESERVOIR:
                item = [x.tolist(), y.tolist(), int(tag), int(a), float(trace["p"][i, a]),
                        int(trace["reward"][i]), float(returns[i])]
                if j == len(self.memory):
                    self.memory.append(item)
                else:
                    self.memory[j] = item

    def update(self, trace, structure=True):
        x, tags = trace["x"], trace["tag"]
        returns, slope = signal(trace, self.base, self.code)
        targets = np.clip(trace["z"] + np.clip(.6 * slope, -1., 1.), -2., 2.)
        heads = self.body.heads
        branches = np.array([heads[0].routes[int(t)] for t in tags])
        for source in np.unique(branches):
            mask = branches == source
            grad = self.rate * x[mask].T @ slope[mask] / len(x)
            delta = np.vstack((.20 * grad, .80 * grad))
            if source == self.guard_source:
                delta = self.guard @ delta
            for bit, m in enumerate(heads):
                m.common = m.common + delta[:8, bit]
                m.live[source] = m.live[source] + delta[8:, bit]
        self.base = .90 * self.base + .10 * returns
        self.age += 1
        action = None
        if self.age % 4 == 0 and structure:
            # Episode has ended. The preview sees only the older reservoir and this episode's eight samples.
            visit = self.age // 4
            bit = (visit - 1) % 2
            tag = self.router.resolve(0, trace["signature"], True)
            mem = padded_memory([row[:3] for row in self.memory], bit)
            plan = select(heads[bit], visit, tag, mem, x[SUPPORT], targets[SUPPORT, bit], "paired", policy())
            self.guard = self.body.commit(plan, tag, visit, mem)
            self.tag, self.guard_source = tag, plan.action.source
            action = dict(op=plan.action.op, source=int(plan.action.source), victim=int(plan.action.victim),
                          removal=plan.action.remove, protect=bool(plan.protect), route=int(tag), bit=bit,
                          support=[dict(step=int(i), x=x[i].tolist(), y=targets[i].tolist(),
                                        a=int(trace["action"][i]), p=float(trace["p"][i, trace["action"][i]]),
                                        ret=float(returns[i])) for i in SUPPORT])
        self.remember(trace, targets, returns)
        m = heads[0]
        for head in heads:
            head.check()
        assert heads[1].routes == m.routes and heads[1].touched == m.touched
        return dict(age=self.age, decision=action, resident=len(m.live), archived=len(m.cold),
                    active_parameters=32, total_parameters=16*(1+len(m.live)+len(m.cold)),
                    reservoir=len(self.memory), public_return=int(trace["reward"].sum()),
                    mean_action_probability=float(trace["p"][np.arange(len(x)), trace["action"]].mean()))
