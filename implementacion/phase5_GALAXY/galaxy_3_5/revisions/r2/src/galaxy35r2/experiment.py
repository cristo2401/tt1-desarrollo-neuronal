from __future__ import annotations

import copy

import torch
from galaxy2_r14.core import panels, verified_from
from galaxy35.training import fit, measure
from neurodev_galaxy2.durability import load_checkpoint, load_json, worker_lock
from neurodev_galaxy2.twins import module_sha256

from .catalog import key, piece_seed, seeds
from .common import ART, initialize_worker, put, settings
from .runtime import (
    EstablishedCarrier,
    assert_neutral_episode,
    restore_model,
    use_probe,
)


def data_for(q):
    return panels(seeds(q)["data"], q["mechanism"], settings())


def parent_job(payload):
    q, block, device = payload
    initialize_worker(device)
    directory = ART / "parents" / key(q, parent=True)
    with worker_lock(directory / ".lock"):
        if (directory / "result.json").exists():
            return load_json(directory / "result.json")
        s, data = seeds(q), data_for(q)
        row = block["members"][0]
        model = EstablishedCarrier(s["host"], q["insertion"], layout=q["layout"])
        model.install("P", row, seed=piece_seed(q, row)).to(device)
        record = {
            "query": q,
            "qualified": False,
            "failure": None,
            "use": {"used": False},
            "P_hash": row["program_sha256"],
        }
        try:
            record["training"] = fit(
                model,
                data["a_train"],
                data["a_qual"],
                updates=256,
                seed=s["schedule_A"],
                directory=directory,
                device=device,
                cfg=settings(),
            )
            record["qualification"] = measure(
                model, data["a_qual"], torch.device(device)
            )
            record["use"] = use_probe(model, data["a_qual"])
            record["qualified"] = record["qualification"]["accuracy"] >= 0.85
            record["panels"] = {k: p.manifest() for k, p in data.items()}
        except FloatingPointError as error:
            record["failure"] = str(error)
        return put(directory / "result.json", record)


def parent_for(q, device="cpu"):
    directory = ART / "parents" / key(q, parent=True)
    record = load_json(directory / "result.json")
    if not record["qualified"]:
        raise ValueError("unqualified parent; excluded before B")
    model, saved = restore_model(directory / "checkpoint.json", device)
    if set(model.slots) != {"P"} or saved["update"] != 256:
        raise ValueError("P is not established")
    if q["regime"] == "E_FROZEN":
        model.freeze_slot("P")
    elif q["regime"] != "E_PLASTIC":
        raise ValueError("unknown E regime")
    return model


def controls(cost):
    return {
        "PARAMETER_STATIC": cost.resident_parameters,
        "MAC_STATIC": cost.forward_macs_per_example // 8
        if cost.forward_macs_per_example % 8 == 0
        else None,
    }


def arm_specs(block):
    specs, references = {"P": {}}, {}
    for i, row in enumerate(block["members"][1:]):
        name = f"PQ{i}"
        specs[name] = {"row": row}
        references[name] = {}
        for label, count in controls(verified_from(row).cost).items():
            control = None if count is None else name + f"_STATIC_{count}"
            references[name][label] = control
            if control is not None:
                specs[control] = {"static_count": count, "source_row": row}
    return specs, references


def make_arm(parent, q, spec):
    model = copy.deepcopy(parent)
    if spec:
        row = spec.get("row", spec.get("source_row"))
        model.install(
            "Q",
            spec.get("row"),
            seed=piece_seed(q, row),
            static_count=spec.get("static_count"),
        )
    return model


def arm_job(payload):
    q, name, spec, device = payload
    initialize_worker(device)
    directory = ART / "contexts" / key(q) / name
    with worker_lock(directory / ".lock"):
        if (directory / "result.json").exists():
            record = load_json(directory / "result.json")
            if record["query"] != q or record["spec"] != spec:
                raise ValueError("arm identity changed")
            return record
        parent, data = parent_for(q, device), data_for(q)
        model = make_arm(parent, q, spec)
        before_p = module_sha256(parent.slots["P"])
        record = {
            "query": q,
            "arm": name,
            "spec": spec,
            "parent_hash": module_sha256(parent),
            "P_before": before_p,
            "failure": None,
        }
        x = data["b_train"].device_tensors(torch.device(device))[0][:32]
        calls = (
            (x.reshape(-1, 2, 8, 48)[:, 0], x.reshape(-1, 2, 8, 48)[:, 1])
            if data["b_train"].mechanism.episodic
            else (x[:16], x[16:])
        )
        try:
            record["neutrality"] = assert_neutral_episode(parent, model, calls)
            record["training"] = fit(
                model,
                data["b_train"],
                data["b_qual"],
                updates=256,
                seed=seeds(q)["schedule_B"],
                directory=directory,
                device=device,
                cfg=settings(),
                horizons=[64, 256],
                outer_panels={"A": data["a_eval"], "B": data["b_eval"]},
            )
            record["P_after"] = module_sha256(model.slots["P"])
            if q["regime"] == "E_FROZEN" and (
                before_p != record["P_after"]
                or not torch.equal(parent.gates["P"], model.gates["P"])
            ):
                raise AssertionError("frozen P changed")
        except FloatingPointError as error:
            record["failure"], record["training"] = str(error), None
            if (directory / "checkpoint.json").exists():
                record["partial_horizons"] = load_checkpoint(
                    directory / "checkpoint.json", device=torch.device("cpu")
                )["horizons"]
        return put(directory / "result.json", record)
