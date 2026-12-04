"""Commit all public decisions, evaluator-only snapshots and detached, excised students."""
import numpy as np

from analysis53 import name
from anatomy53 import body_parameters
from common53 import ART
from life53 import CAPS, balanced
from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_galaxy2.durability import load_json, save_json
from risk53 import policy
from sensors53 import ARITY

from lesions import (branch_margins, excise, predictions, random_alternative, read_student, require,
                     storage, validate_excision)
from streams60 import MOMENTS, THRESHOLD, build_public, case_id, eligible, four_visits, random_stream, unit_path


def public_case(parent, data, panel, life, moment, capacity, task):
    m = read_student(parent)
    head = m.body.heads[0]
    tags = [m.router.resolve(t // 2, data.signatures[t], False) for t in range(8)]
    tag = tags[task]
    branch = head.routes.get(tag)
    arity = ARITY[task // 2]
    acquisition, diagnostic = data.probes[task]
    def accuracy(probe, key):
        return balanced(predictions(branch_margins(m, key, probe.x), arity), probe.y, arity)

    before = accuracy(acquisition, branch)
    support_damage = accuracy(diagnostic, branch) - accuracy(diagnostic, None)
    anchored = eligible(before, 1 / arity + THRESHOLD)
    counts = sum(t == tag for _, _, t in m.rows)
    row = dict(moment=moment, capacity=capacity, task=task, tags=tags, tag=tag, branch=branch,
               present=branch is not None, sample_counts=[len(acquisition.y), len(diagnostic.y)],
               chance=1 / arity, anchor_score=before, anchor=anchored, support_drop=support_damage,
               selected=branch is not None and anchored and eligible(support_damage, THRESHOLD),
               tag_replay=counts, parameters=body_parameters(m.body), replay=len(m.rows),
               parent_sha=canonical_sha256(parent))
    if branch is None:
        return row, None
    local = np.stack([h.weights(branch) for h in m.body.heads])
    alt = random_alternative(head, branch, random_stream("control", panel, life, moment, capacity, task))
    row.update(location=storage(head, branch), norm=float(np.linalg.norm(local)),
               branch_replay=sum(head.routes.get(t) == branch for _, _, t in m.rows),
               sharing=sum(head.routes.get(t) == branch for t in tags), other=alt,
               other_location=None if alt is None else storage(head, alt))
    excise(m, branch)
    student = m.snapshot()
    validate_excision(parent, student, branch)
    row["student_sha"] = canonical_sha256(student)
    return row, student


def prepare_life(job):
    panel, life = job
    paths = [unit_path(group, panel, life) for group in ("selection", "vault", "students")]
    if all(path.exists() for path in paths):
        for path in paths:
            load_json(path)
        return
    data = build_public(panel, life)
    streams = [four_visits(data, panel, life, t) for t in range(8)]
    samples = [[canonical_sha256(sorted(probe.ids.tolist())) for probe in pair] for pair in data.probes]
    selection = dict(panel=panel, life=life, splits=data.split_audit, probe_ids_sha=samples, cases={},
                     curricula=[[v.task for v in visits] for visits in streams], baseline={})
    vault, students = {}, {}
    for cap in CAPS:
        historical = load_json(ART / "decisions" / name(panel, life, cap, "inferred"))["arms"]["paired"]
        parent = historical["checkpoint"]
        m = read_student(parent)
        require(m.body.heads[0].capacity == cap and len(m.rows) == 48 and m.total == 24 * 12 * 16,
                "Wrong initial budget or checkpoint")
        for row in historical["inference"]:
            t = row["task"]
            tag = m.router.resolve(t // 2, data.signatures[t], False)
            require(tag == row["tag"] == row["inferred"] and m.readout(tag) == row["weights"],
                    "Historical readout or frozen route mismatch")
        require(m.snapshot() == parent, "Frozen historical inference changed state")
        selection["baseline"][str(cap)] = dict(parameters=body_parameters(m.body), replay=len(m.rows),
                                               frozen_readouts=len(historical["inference"]))
        key0 = f"retained_{cap}"
        vault[key0] = parent
        for task, visits in enumerate(streams):
            prefix = read_student(parent)
            events = [prefix.encounter(v, 24 + step, "inferred", policy(), False) for step, v in enumerate(visits)]
            for moment in MOMENTS:
                key = case_id(moment, cap, task)
                source = key0 if moment == "retained" else key
                if moment == "return":
                    vault[source] = prefix.snapshot()
                pub, pupil = public_case(vault[source], data, panel, life, moment, cap, task)
                pub["source"] = source
                if moment == "return":
                    pub["prefix_actions"] = [r["plan"] for r in events]
                selection["cases"][key] = pub
                if pupil is not None:
                    students[key] = pupil
    save_json(paths[1], {"snapshots": vault})
    save_json(paths[2], {"students": students})
    save_json(paths[0], selection)
