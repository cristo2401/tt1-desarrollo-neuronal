"""Physical interventions and read-only inference on a detached GALAXY.5.3 learner."""
from dataclasses import dataclass

import numpy as np

from anatomy53 import CODES, body_parameters
from life53 import Learner


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_learner(learner):
    require(learner.method == "paired" and len(learner.body.heads) == 2, "Unexpected learner or number of heads")
    left, right = learner.body.heads
    for head in (left, right):
        head.check()
        require(head.kind == "dynamic", "Expected a physically dynamic phenotype")
    require((left.capacity, left.serial, left.routes, left.touched, left.live.keys(), left.cold.keys())
            == (right.capacity, right.serial, right.routes, right.touched, right.live.keys(), right.cold.keys()),
            "Heads disagree about anatomy")


def read_student(payload):
    require(set(payload) == {"method", "body", "router", "total", "replay"}, "Unexpected learner data")
    for head in payload["body"]:
        require(set(head) == {"capacity", "kind", "serial", "common", "live", "cold", "routes", "touched"},
                "Unexpected information in a student head")
    result = Learner.restore(payload)
    check_learner(result)
    require(result.snapshot() == payload, "Student serialization is not an exact round trip")
    return result


def storage(head, branch):
    if branch in head.live:
        return "live"
    if branch in head.cold:
        return "cold"
    raise ValueError(f"Unknown branch {branch}")


@dataclass(frozen=True)
class Excision:
    """Evaluator-only capsule. Each head can have different learned coefficients."""
    branch: int
    location: str
    vectors: tuple[bytes, bytes]
    last_use: int
    route_tags: tuple[int, ...]


def capsule(learner, branch):
    check_learner(learner)
    left, right = learner.body.heads
    return Excision(branch, storage(left, branch), (left.weights(branch).tobytes(), right.weights(branch).tobytes()),
                    left.touched[branch], tuple(tag for tag, key in left.routes.items() if key == branch))


def excise(learner, branch):
    before = body_parameters(learner.body)
    for head in learner.body.heads:
        if branch in head.live:
            del head.live[branch]
        else:
            del head.cold[branch]
        del head.touched[branch]
        for tag, source in head.routes.items():
            if source == branch:
                head.routes[tag] = None
    check_learner(learner)
    require(body_parameters(learner.body) == before - 16, "Lesion did not remove exactly 16 coefficients")


def validate_excision(parent, student, branch):
    """Derive the permitted serialized diff independently of the in-memory deletion."""
    for name in ("method", "router", "total", "replay"):
        require(parent[name] == student[name], f"Lesion changed {name}")
    key = str(branch)
    for original, damaged in zip(parent["body"], student["body"], strict=True):
        expected = dict(original)
        for field in ("live", "cold", "touched"):
            expected[field] = {k: v for k, v in original[field].items() if k != key}
        expected["routes"] = {t: (None if k == branch else k) for t, k in original["routes"].items()}
        require(expected == damaged, "Student retains deleted information or lost unrelated state")


def repair_from_capsule(learner, saved):
    for head, vector in zip(learner.body.heads, saved.vectors, strict=True):
        require(saved.branch not in head.touched, "Restoration requires an excised student")
        if saved.location == "live":
            head.live[saved.branch] = np.frombuffer(vector, dtype=np.float64).copy()
        else:
            head.cold[saved.branch] = vector
        head.touched[saved.branch] = saved.last_use
        for tag in saved.route_tags:
            require(head.routes[tag] is None, "Restoration would overwrite an unrelated route")
            head.routes[tag] = saved.branch
    check_learner(learner)


def park(learner, branch):
    for head in learner.body.heads:
        if branch not in head.cold:
            vector = head.live.pop(branch).tobytes()
            if head.cold:
                previous, raw = head.cold.popitem()
                head.live[previous] = np.frombuffer(raw, dtype=np.float64).copy()
            head.cold[branch] = vector
    check_learner(learner)


def wake(learner, branch):
    for head in learner.body.heads:
        vector = np.frombuffer(head.cold.pop(branch), dtype=np.float64).copy()
        if len(head.live) == head.capacity:
            previous = min(head.live, key=lambda key: (head.touched[key], key))
            head.cold[previous] = head.live.pop(previous).tobytes()
        head.live[branch] = vector
    check_learner(learner)


def branch_margins(learner, branch, x):
    values = []
    for head in learner.body.heads:
        local = head.weights(branch)
        weights = head.common if local is None else head.common + local
        values.append(x[:, 1] + x @ weights)
    return np.column_stack(values)


def usable_route(learner, tag, blocked):
    key = learner.body.heads[0].routes.get(tag)
    return None if key == blocked else key


def replay_route(learner, tag, blocked=None):
    key = usable_route(learner, tag, blocked)
    if key is not None:
        return key
    rows = [(x, y) for x, y, t in learner.rows if t == tag]
    if not rows:
        return None
    x, y = map(np.asarray, zip(*rows, strict=True))
    candidates = [None, *sorted(learner.body.heads[0].touched.keys() - {blocked})]
    return min(candidates, key=lambda branch: np.square(branch_margins(learner, branch, x) - y).mean())


def random_alternative(head, target, rng):
    others = sorted(head.touched.keys() - {target})
    matched = [k for k in others if storage(head, k) == storage(head, target)]
    return int(rng.choice(matched or others)) if others else None


def predictions(margins, arity):
    return (margins @ CODES[arity].T).argmax(axis=1)
