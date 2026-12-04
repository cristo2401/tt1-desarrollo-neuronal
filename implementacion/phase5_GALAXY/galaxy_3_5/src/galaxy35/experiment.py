from __future__ import annotations

import copy
from pathlib import Path

import torch
from galaxy2_r14.core import control_profiles, panels, verified_from
from neurodev_galaxy2.durability import (
    load_checkpoint,
    load_json,
    worker_lock,
)
from neurodev_galaxy2.twins import module_sha256

from .catalog import context_key, parent_key, piece_seed, seeds
from .common import initialize, put, settings
from .features import compute
from .runtime import PairCarrier, assert_neutral
from .training import fit, measure, restore_model


def data_for(q):
    return panels(seeds(q)["data"], q["mechanism"], settings())


def load_catalog(output):
    return {b["id"]: b for b in load_json(output / "catalog.json")["blocks"]}


def parent_job(job):
    q, output, device = job
    output = Path(output)
    initialize()
    directory = output / "parents" / parent_key(q)
    with worker_lock(directory / ".lock"):
        if (directory / "result.json").exists():
            return load_json(directory / "result.json")
        data, s = data_for(q), seeds(q)
        model = PairCarrier(s["host"], q["insertion"], layout=q["layout"]).to(device)
        training = fit(
            model,
            data["a_train"],
            data["a_qual"],
            updates=settings()["pretrain_updates"],
            seed=s["schedule"],
            directory=directory,
            device=device,
        )
        return put(
            directory / "result.json",
            {
                "identity": parent_key(q),
                "training": training,
                "qualification": measure(model, data["a_qual"], torch.device(device)),
                "panels": {k: p.manifest() for k, p in data.items()},
            },
        )


def load_parent(q, output, device):
    directory = output / "parents" / parent_key(q)
    model, _ = restore_model(directory / "checkpoint.json", device)
    if load_json(directory / "result.json")["qualification"]["accuracy"] < 0.85:
        raise ValueError("unqualified parent, cannot inspect candidates")
    return model


def arm_specs(block):
    p, *qs = block["members"]
    arms = {
        "NOOP": {},
        "P": {"P": {"row": p}},
        **{f"Q{i}": {"Q": {"row": q}} for i, q in enumerate(qs)},
        **{f"PQ{i}": {"P": {"row": p}, "Q": {"row": q}} for i, q in enumerate(qs)},
    }
    references = {}
    for name, slot, row in [
        ("P", "P", p),
        *[(f"Q{i}", "Q", q) for i, q in enumerate(qs)],
        *[(f"PQ{i}", "Q", q) for i, q in enumerate(qs)],
    ]:
        references[name] = {}
        for label, count in control_profiles(verified_from(row)).items():
            key = name + f"_STATIC_{count}"
            arms[key] = {"P": {"row": p}} if name.startswith("PQ") else {}
            arms[key][slot] = {"static_count": count, "source_row": row}
            references[name][label] = key
    return arms, references


def make_arm(parent, q, spec):
    model = copy.deepcopy(parent)
    for slot, value in spec.items():
        if "row" in value:
            row = value["row"]
            model.install(slot, row, seed=piece_seed(q, row))
        else:
            model.install(
                slot,
                seed=piece_seed(q, value["source_row"]),
                static_count=value["static_count"],
            )
    return model


def feature_job(job):
    q, output, device = job
    initialize()
    output = Path(output)
    directory = output / "features"
    path = directory / (context_key(q) + ".json")
    if path.exists():
        return load_json(path)
    block = load_catalog(output)[q["block"]]
    data, parent = data_for(q), load_parent(q, output, device)
    features = compute(
        q,
        block["members"][0],
        block["members"][1:],
        parent,
        {k: data[k] for k in ("a_qual", "b_train")},
    )
    return put(path, {"query": q, "features": features})


def arm_job(job):
    q, output, device, name, spec = job
    initialize()
    output = Path(output)
    directory = output / "contexts" / context_key(q) / name
    with worker_lock(directory / ".lock"):
        if (directory / "result.json").exists():
            old = load_json(directory / "result.json")
            if old["query"] != q or old["spec"] != spec:
                raise ValueError("arm result identity mismatch")
            return old
        data, parent = data_for(q), load_parent(q, output, device)
        model = make_arm(parent, q, spec)
        tokens = data["b_train"].device_tensors(torch.device(device))[0][:32]
        result = {
            "query": q,
            "spec": spec,
            "arm": name,
            "failure": None,
            "parent_hash": module_sha256(parent),
        }
        try:
            assert_neutral(parent, model, tokens)
            updates = (
                settings()["pilot_updates"]
                if q["cohort"] == "pilot"
                else settings()["adaptation_updates"]
            )
            horizons = [h for h in settings()["horizons"] if h <= updates]
            result["training"] = fit(
                model,
                data["b_train"],
                data["b_qual"],
                updates=updates,
                seed=seeds(q)["schedule"],
                directory=directory,
                device=device,
                horizons=horizons,
                outer_panels={"A": data["a_eval"], "B": data["b_eval"]},
            )
            result["neutral_verified"] = True
        except FloatingPointError as error:
            result["failure"] = str(error)
            result["training"] = None
            # A late failure does not erase valid earlier horizons; it consumes the arm budget.
            checkpoint = directory / "checkpoint.json"
            if checkpoint.exists():
                saved = load_checkpoint(checkpoint, device=torch.device("cpu"))
                result["partial_horizons"] = saved["horizons"]
                result["completed_updates"] = saved["update"]
        return put(directory / "result.json", result)


def arm_jobs(catalog, rows, output, device):
    blocks = {b["id"]: b for b in catalog["blocks"]}
    jobs = []
    for q in rows:
        specs, _ = arm_specs(blocks[q["block"]])
        jobs += [(q, str(output), device, name, spec) for name, spec in specs.items()]
    return jobs
