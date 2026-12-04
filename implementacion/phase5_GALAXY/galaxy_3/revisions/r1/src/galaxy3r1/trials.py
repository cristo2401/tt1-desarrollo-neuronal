"""R1 experiment adapter: same frozen physics and budgets, separate namespace and artifacts."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import torch
from galaxy2_r14.core import (
    ActiveStatic,
    CarrierModel,
    accuracy,
    control_profiles,
    damage_host,
    fit,
    load_head,
    panels,
    state_diagnostic,
    verified_from,
    verify_neutral,
)
from neurodev_galaxy2.arena import _dataset_sha256
from neurodev_galaxy2.durability import derived_seed, load_json, worker_lock
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter
from neurodev_galaxy2.twins import TwinBranch

from .common import ART, initialize, parent_key, put, query_key, seeds, settings


class ConflictPanel:
    def __init__(self, seed, role, n, task, level, cue):
        self.mechanism = SimpleNamespace(episodic=False)
        rng = torch.Generator().manual_seed(derived_seed(seed, "teacher"))
        a, b = torch.randn(2, 47, generator=rng)
        a /= a.norm()
        b -= (a @ b) * a
        b /= b.norm()
        teacher = (
            a if task == "A" or level == "SAME" else ((a + b) / 2**0.5 if level == "PARTIAL" else b)
        )
        rng.manual_seed(derived_seed(seed, role, "panel"))
        groups = [[], []]
        count = [0, 0]
        while min(count) < n // 2:
            x = torch.randn(n, 8, 48, generator=rng)
            x[..., -1] = (1 if task == "B" else -1) if cue else 0
            y = (x[..., :47].mean(1) @ teacher > 0).long()
            for label in (0, 1):
                chosen = x[y == label][: n // 2 - count[label]]
                groups[label].append(chosen)
                count[label] += len(chosen)
        order = torch.randperm(n, generator=rng)
        self.tokens = torch.cat([torch.cat(g) for g in groups])[order]
        self.targets = torch.cat([torch.full((n // 2,), k) for k in (0, 1)])[order]
        self.resets = torch.ones(n, dtype=torch.bool)
        self.sha256 = _dataset_sha256(self.tokens, self.targets, self.resets)
        self.identity = {
            "task": task,
            "level": level,
            "cue": cue,
            "role": role,
            "seed": seed,
            "dataset_sha256": self.sha256,
            "examples": n,
        }

    def __len__(self):
        return len(self.targets)

    def manifest(self):
        return self.identity.copy()

    def device_tensors(self, device):
        return tuple(t.to(device) for t in (self.tokens, self.targets, self.resets))


def trial_seeds(q):
    if q["cohort"] == "noise":
        s = seeds({**q, "cohort": "development"})
        s["piece"] = derived_seed(s["piece"], "piece_initialization_repeat", q["repeat"])
        return s
    if q["cohort"] == "ambiguity":
        # CUE and NO_CUE receive the same latent data/teacher/initialization/mask.
        q = {**q, "mechanism": q["mechanism"].split("_")[1]}
    return seeds(q)


def data_for(q):
    cfg, seed = settings(), trial_seeds(q)["data"]
    if q["cohort"] != "ambiguity":
        return panels(seed, q["mechanism"], cfg)
    level = q["mechanism"].split("_")[1]
    cue = not q["mechanism"].endswith("NO_CUE")
    sizes = {
        "a_train": 2048,
        "a_qual": 1024,
        "a_eval": 1024,
        "a_return": 512,
        "b_train": 512,
        "b_qual": 1024,
        "b_eval": 1024,
    }
    return {
        role: ConflictPanel(seed, role, n, role[0].upper(), level, cue) for role, n in sizes.items()
    }


def model_for(q, label="NOOP", static_count=None, device="cpu"):
    s = trial_seeds(q)
    model = CarrierModel(s["host"], q["width"], q["insertion"], static_parameters=static_count)
    if label == "CANDIDATE":
        model.block = BatchedCheckInterpreter(verified_from(q), initialization_seed=s["piece"])
        model.is_program = True
    if label != "NOOP":
        model.branch = TwinBranch.CANDIDATE
    return model.to(device)


def folder(q):
    return ART / q["cohort"]


def load_parent(q, device="cpu"):
    return load_head(
        model_for(q, device=device),
        folder(q) / "parents" / parent_key(q),
        "pretrain_A",
        torch.device(device),
    )


def parent_job(job):
    q, device_name = job
    initialize()
    directory = folder(q) / "parents" / parent_key(q)
    identity = {k: q[k] for k in ("cohort", "mechanism", "replica", "width", "insertion")}
    identity.update(seeds=trial_seeds(q), device=device_name)
    with worker_lock(directory / ".lock"):
        if (directory / "result.json").exists():
            old = load_json(directory / "result.json")
            assert old["identity"] == identity
            return old
        cfg, s, device = settings(), trial_seeds(q), torch.device(device_name)
        data, model = data_for(q), model_for(q, device=device)
        training = fit(
            model,
            data["a_train"],
            data["a_qual"],
            cfg["pretrain_updates"],
            s["schedule"],
            "pretrain_A",
            cfg,
            directory,
            device,
        )
        before = accuracy(model, data["a_qual"], device)
        damaged, mask = damage_host(model, cfg["lesion_fraction"], s["host"])
        after = accuracy(damaged, data["a_qual"], device)
        return put(
            directory / "result.json",
            {
                "identity": identity,
                "training": training,
                "mastery_accuracy": before,
                "damage_qualification_accuracy": after,
                "damage_qualification_drop": before - after,
                "mastered": before >= 0.85,
                "damage_informative": before >= 0.85 and before - after >= 0.10 and after >= 0.52,
                "anchor_eval_before": accuracy(model, data["a_eval"], device),
                "damage_eval_before": accuracy(damaged, data["a_eval"], device),
                "lesion": mask,
                "panels": {k: v.manifest() for k, v in data.items()},
            },
        )


def evaluate(q, label, directory, device, static_count=None):
    cfg, s, data = settings(), trial_seeds(q), data_for(q)
    parent = load_parent(q, device)
    model = model_for(q, label, static_count, device)
    model.head.load_state_dict(parent.head.state_dict())
    pristine = copy.deepcopy(model)
    verify_neutral(model, parent, data["b_qual"], device)
    acquisition = fit(
        model,
        data["b_train"],
        data["b_qual"],
        cfg["adaptation_updates"],
        s["schedule"],
        "acquire_B",
        cfg,
        directory,
        device,
    )
    # Inner panel is distinct from the final outcome panel and is exported separately.
    inner = {"B": acquisition["endpoint"], "A": accuracy(model, data["a_qual"], device)}
    outer = {
        "B": accuracy(model, data["b_eval"], device),
        "A": accuracy(model, data["a_eval"], device),
    }
    failures = {}

    def auxiliary(name, function):
        try:
            return function()
        except FloatingPointError as error:
            if label != "CANDIDATE":
                raise
            failures[name] = str(error)
            return None

    state = auxiliary(
        "state", lambda: state_diagnostic(model, data["b_eval"], s["schedule"], 8, device)
    )
    if label != "CANDIDATE" and state is not None:
        assert state["natural_minus_reset"] == state["natural_minus_permuted"] == 0
    returned = auxiliary(
        "return_A",
        lambda: fit(
            copy.deepcopy(model),
            data["a_return"],
            data["a_eval"],
            cfg["return_updates"],
            s["schedule"],
            "return_A",
            cfg,
            directory,
            device,
        ),
    )
    repair, mask = damage_host(pristine, cfg["lesion_fraction"], s["host"])
    damaged_parent, _ = damage_host(parent, cfg["lesion_fraction"], s["host"])
    verify_neutral(repair, damaged_parent, data["a_qual"], device)
    repaired = auxiliary(
        "repair_A",
        lambda: fit(
            repair,
            data["a_return"],
            data["a_eval"],
            cfg["lesion_repair_updates"],
            s["schedule"],
            "repair_A",
            cfg,
            directory,
            device,
        ),
    )
    return {
        "inner": inner,
        "outer": outer,
        "acquisition": acquisition,
        "return_A": returned,
        "repair_A": repaired,
        "repair_mask": mask,
        "state": state,
        "static_profile": None if static_count is None else ActiveStatic(static_count, 0).profile(),
        "auxiliary_failures": failures,
    }


def reference_job(job):
    q, device_name = job
    initialize()
    directory = folder(q) / "references" / parent_key(q)
    with worker_lock(directory / ".lock"):
        if (directory / "result.json").exists():
            return load_json(directory / "result.json")
        result = evaluate(q, "NOOP", directory, torch.device(device_name))
        put(directory / "selection_inner.json", result["inner"])
        return put(directory / "result.json", result)


def context_job(job):
    q, device_name = job
    initialize()
    directory = folder(q) / "contexts" / query_key(q)
    with worker_lock(directory / ".lock"):
        if (directory / "result.json").exists():
            old = load_json(directory / "result.json")
            assert old["query"] == q
            return old
        reference = load_json(folder(q) / "references" / parent_key(q) / "result.json")
        parent = load_json(folder(q) / "parents" / parent_key(q) / "result.json")
        profiles = control_profiles(verified_from(q))
        arms, failures, cached = {"NOOP": reference}, {}, {}
        for label, count in [("CANDIDATE", None), *profiles.items()]:
            if label != "CANDIDATE" and count in cached:
                arms[label] = {**cached[count], "same_control_as": "PARAMETER_STATIC"}
                continue
            path = directory / label / "result.json"
            if path.exists():
                saved = load_json(path)
            else:
                try:
                    saved = {
                        "status": "COMPLETE",
                        "metrics": evaluate(
                            q, label, path.parent, torch.device(device_name), count
                        ),
                    }
                except FloatingPointError as error:
                    if label != "CANDIDATE":
                        raise
                    saved = {
                        "status": "NUMERICAL_REJECTION",
                        "reason": str(error),
                        "replaced": False,
                    }
                put(path, saved)
            if saved["status"] == "COMPLETE":
                arms[label] = saved["metrics"]
                if label != "CANDIDATE":
                    cached[count] = arms[label]
            else:
                failures[label] = saved
        result = {
            "query": q,
            "arms": arms,
            "failures": failures,
            "mastered_anchor": parent["mastered"],
            "informative_lesion": parent["damage_informative"],
        }
        put(
            directory / "selection_inner.json",
            {"arms": {k: v["inner"] for k, v in arms.items()}, "failures": failures},
        )
        return put(directory / "result.json", result)


def labels(record):
    if "CANDIDATE" not in record["arms"]:
        return [None] * 6
    c, n = record["arms"]["CANDIDATE"], record["arms"]["NOOP"]
    state = c["state"]
    return [
        c["outer"]["B"] - n["outer"]["B"],
        c["outer"]["A"] - n["outer"]["A"],
        None if c["return_A"] is None else c["return_A"]["auc"] - n["return_A"]["auc"],
        None if c["repair_A"] is None else c["repair_A"]["auc"] - n["repair_A"]["auc"],
        None if state is None else state["natural_minus_permuted"],
        None if state is None else state["natural_minus_reset"],
    ]
