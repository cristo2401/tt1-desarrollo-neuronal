from __future__ import annotations

import torch
from galaxy35.catalog import parent_key, seeds
from galaxy35.experiment import arm_specs, data_for, make_arm
from galaxy35.training import fit, measure
from neurodev_galaxy2.durability import load_checkpoint, load_json, worker_lock
from neurodev_galaxy2.twins import module_sha256

from .catalog import key
from .common import ART, put, settings
from .features import compute
from .runtime import BootstrapCarrier, assert_neutral_episode, restore_model


def parent_job(q):
    from galaxy35.common import initialize

    initialize()
    directory = ART / "parents" / parent_key(q)
    with worker_lock(directory / ".lock"):
        if (directory / "result.json").exists():
            return load_json(directory / "result.json")
        data, s = data_for(q), seeds(q)
        model = BootstrapCarrier(
            s["host"], q["insertion"], layout=q["layout"], policy="strict"
        )
        training = fit(
            model,
            data["a_train"],
            data["a_qual"],
            updates=256,
            seed=s["schedule"],
            directory=directory,
            cfg=settings(),
        )
        return put(
            directory / "result.json",
            {
                "training": training,
                "qualification": measure(model, data["a_qual"], torch.device("cpu")),
                "panels": {k: p.manifest() for k, p in data.items()},
            },
        )


def parent_for(q):
    directory = ART / "parents" / parent_key(q)
    if load_json(directory / "result.json")["qualification"]["accuracy"] < 0.85:
        raise ValueError("unqualified parent")
    parent, _ = restore_model(directory / "checkpoint.json")
    parent.policy = q["policy"]
    return parent


def feature_job(payload):
    from galaxy35.common import initialize

    initialize()
    q, block = payload
    path = ART / "features" / (key(q) + ".json")
    if path.exists():
        return load_json(path)
    parent, data = parent_for(q), data_for(q)
    features = compute(
        q,
        block["members"][0],
        block["members"][1:],
        parent,
        {k: data[k] for k in ("a_qual", "b_train")},
    )
    return put(path, {"query": q, "features": features})


def arm_job(payload):
    from galaxy35.common import initialize

    initialize()
    q, name, spec = payload
    directory = ART / "contexts" / key(q) / name
    with worker_lock(directory / ".lock"):
        if (directory / "result.json").exists():
            old = load_json(directory / "result.json")
            if old["query"] != q or old["spec"] != spec:
                raise ValueError("arm identity changed")
            return old
        parent, data = parent_for(q), data_for(q)
        model = make_arm(parent, q, spec)
        x = data["b_train"].device_tensors(torch.device("cpu"))[0][:32]
        calls = (
            (x.reshape(-1, 2, 8, 48)[:, 0], x.reshape(-1, 2, 8, 48)[:, 1])
            if data["b_train"].mechanism.episodic
            else (x[:16], x[16:])
        )
        result = {
            "query": q,
            "arm": name,
            "spec": spec,
            "parent_hash": module_sha256(parent),
            "failure": None,
        }
        try:
            result["neutrality"] = assert_neutral_episode(parent, model, calls)
            result["training"] = fit(
                model,
                data["b_train"],
                data["b_qual"],
                updates=256,
                seed=seeds(q)["schedule"],
                directory=directory,
                cfg=settings(),
                horizons=[64, 256],
                outer_panels={"A": data["a_eval"], "B": data["b_eval"]},
            )
        except FloatingPointError as error:
            result["failure"], result["training"] = str(error), None
            if (directory / "checkpoint.json").exists():
                saved = load_checkpoint(
                    directory / "checkpoint.json", device=torch.device("cpu")
                )
                result["partial_horizons"] = saved["horizons"]
        return put(directory / "result.json", result)


def arm_jobs(rows, catalog):
    blocks = {b["id"]: b for b in catalog["blocks"]}
    return [
        (q, name, spec)
        for q in rows
        for name, spec in arm_specs(blocks[q["block"]])[0].items()
    ]
