"""Score only committed interventions. Judge examples and the evaluator vault stay outside the student."""
from collections import Counter

import numpy as np

from analysis53 import name
from anatomy53 import CODES
from common53 import ART
from life53 import CAPS, balanced
from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_galaxy2.durability import load_json, save_json
from sensors53 import ARITY, banks

from lesions import (branch_margins, capsule, excise, park, predictions, read_student, repair_from_capsule,
                     replay_route, require, usable_route, validate_excision, wake)
from streams60 import MODES, build_public, unit_path


def evaluate(learner, data, judges, tags, blocked=None):
    before = learner.snapshot()
    results = {mode: {"accuracy": [], "branches": []} for mode in MODES}
    margins = {mode: [] for mode in MODES}
    for t, (x, y, k) in enumerate(judges):
        resolved = learner.router.resolve(t // 2, data.signatures[t], learn=False)
        require(resolved == tags[t], "A frozen prototype changed its inferred tag")
        choices = (usable_route(learner, tags[t], blocked), replay_route(learner, resolved, blocked))
        for mode, branch in zip(MODES, choices, strict=True):
            z = branch_margins(learner, branch, x)
            margins[mode].append(z)
            results[mode]["accuracy"].append(balanced(predictions(z, k), y, k))
            results[mode]["branches"].append(branch)
    require(learner.snapshot() == before, "A time-zero evaluation changed the learner")
    return results, margins


def verify_equal(actual, reference, judges):
    for mode in MODES:
        for a, b, (_, _, k) in zip(actual[mode], reference[mode], judges, strict=True):
            require(a.tobytes() == b.tobytes(), "Margins failed bitwise equivalence")
            require(np.array_equal(predictions(a, k), predictions(b, k)), "Class predictions changed")


def audit_fixed(parent, row, judges, actual):
    # Reconstruct head values from the serialized *original*, suppressing the chosen source.
    # This path uses neither the surgery functions nor the lesion effect estimated on public data.
    for t, ((x, _, _), tested) in enumerate(zip(judges, actual["fixed"], strict=True)):
        for bit, head in enumerate(parent["body"]):
            source = head["routes"].get(str(row["tags"][t]))
            w = np.asarray(head["common"])
            if source is not None and source != row["branch"]:
                key = str(source)
                local = (np.array(head["live"][key]) if key in head["live"]
                         else np.frombuffer(bytes.fromhex(head["cold"][key]), dtype=np.float64))
                w = w + local
            expected = x[:, 1] + x @ w
            require(np.array_equal(expected, tested[:, bit]), "Deletion differs from the independent reconstruction")


def score_case(parent, student, row, data, judges):
    master = read_student(parent)
    require(canonical_sha256(parent) == row["parent_sha"], "Evaluator opened the wrong checkpoint")
    tags, branch = row["tags"], row["branch"]
    sham = read_student(master.snapshot())
    base, baseline_margins = evaluate(sham, data, judges, tags)
    for t, (x, _, k) in enumerate(judges):
        native = np.column_stack([head.predict(tags[t], x) for head in master.body.heads])
        require(native.tobytes() == baseline_margins["fixed"][t].tobytes(), "Sham changed native margins")
        require(np.array_equal(sham.body.prediction(tags[t], x, k), predictions(native, k)), "Sham changed class")
    out = {"sham": base}
    if branch is None:
        require(student is None, "A student was excised without a routed target")
        return out
    require(canonical_sha256(student) == row["student_sha"], "Wrong student")
    validate_excision(parent, student, branch)
    patient = read_student(student)
    out["delete"], deleted_margins = evaluate(patient, data, judges, tags)
    audit_fixed(parent, row, judges, deleted_margins)
    saved = capsule(master, branch)
    require(sum(map(len, saved.vectors)) == 128, "Unexpected physical byte count")
    for head in patient.body.heads:
        require(branch not in head.live and branch not in head.cold and branch not in head.touched
                and branch not in head.routes.values(), "Residual route or hidden branch")

    dormant = read_student(parent)
    park(dormant, branch)
    require(all(h.cold[branch] == raw for h, raw in zip(dormant.body.heads, saved.vectors, strict=True)),
            "Cold store lost original bytes")
    out["sleep"], sleeping_margins = evaluate(dormant, data, judges, tags, blocked=branch)
    verify_equal(sleeping_margins, deleted_margins, judges)
    wake(dormant, branch)
    require(all(branch in h.live for h in dormant.body.heads), "Wake did not reinstall the branch")
    out["wake"], waking_margins = evaluate(dormant, data, judges, tags)
    verify_equal(waking_margins, baseline_margins, judges)

    disconnected = read_student(parent)
    for head in disconnected.body.heads:
        head.routes[row["tag"]] = None
        head.check()
    out["cut"], _ = evaluate(disconnected, data, judges, tags)
    require(out["cut"]["fixed"]["accuracy"][row["task"]] == out["delete"]["fixed"]["accuracy"][row["task"]],
            "Cut and deletion disagree on the target's fixed route")
    if row["other"] is not None:
        require(row["other"] != branch, "Random control hit the target")
        control = read_student(parent)
        excise(control, row["other"])
        out["random"], _ = evaluate(control, data, judges, tags)
    repair_from_capsule(patient, saved)
    require(patient.snapshot() == parent, "Capsule failed to restore the full original checkpoint")
    out["restore"], restored_margins = evaluate(patient, data, judges, tags)
    verify_equal(restored_margins, baseline_margins, judges)
    return out


def historical_audit(panel, life, vault, data, judges):
    counts = Counter()
    for cap in CAPS:
        key = name(panel, life, cap, "inferred")
        history = load_json(ART / "decisions" / key)["arms"]["paired"]
        scores = load_json(ART / "scores" / key)["arms"]["paired"]["tasks"]
        parent = vault[f"retained_{cap}"]
        require(parent == history["checkpoint"], "Retained moments do not fork the historical parent")
        m = read_student(parent)
        for row in history["inference"]:
            t = row["task"]
            tag = m.router.resolve(t // 2, data.signatures[t], False)
            require(tag == row["tag"] and m.readout(tag) == row["weights"], "Historical routing/weights mismatch")
            x, y, k = judges[t]
            z = x[:, 1, None] + x @ np.asarray(row["weights"]).T
            reference = (z @ CODES[k].T).argmax(axis=1)
            observed = m.body.prediction(tag, x, k)
            require(np.array_equal(observed, reference) and balanced(observed, y, k) == scores[t]["retention"],
                    "Historical frozen prediction or balanced score mismatch")
            counts["historical_readouts"] += 1
            counts["historical_predictions"] += len(y)
    return dict(counts)


def score_life(job):
    panel, life = job
    dest = unit_path("scores", panel, life)
    if dest.exists():
        load_json(dest)
        return
    selection = load_json(unit_path("selection", panel, life))
    vault = load_json(unit_path("vault", panel, life))["snapshots"]
    students = load_json(unit_path("students", panel, life))["students"]
    data = build_public(panel, life)
    require(selection["splits"] == data.split_audit, "Public example IDs changed")
    private = banks(panel, life, "judges")
    for k, (_, _, _, ids) in enumerate(private):
        require(len(set(ids)) == len(ids) and not set(ids).intersection(data.bank[k][3]), "Overlapping judge IDs")
    judges = [(private[t // 2][0], data.mapping[t][private[t // 2][2]], ARITY[t // 2]) for t in range(8)]
    audit = historical_audit(panel, life, vault, data, judges)
    audit["judge_class_counts"] = [np.bincount(y, minlength=k).tolist() for _, y, k in judges]
    require(all(min(counts) > 0 for counts in audit["judge_class_counts"]), "Missing judge class")
    scores = {}
    for key, row in selection["cases"].items():
        scores[key] = score_case(vault[row["source"]], students.get(key), row, data, judges)
    save_json(dest, {"panel": panel, "life": life, "audit": audit, "cases": scores})
