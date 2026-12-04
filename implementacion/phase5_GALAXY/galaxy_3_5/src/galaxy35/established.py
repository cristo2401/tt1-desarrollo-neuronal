"""Cohort E contract: P learns A before Q exists. Not interchangeable with F."""

from __future__ import annotations

import copy

import torch
from galaxy2_r14.core import control_profiles, verified_from
from neurodev_galaxy2.twins import module_sha256

from .catalog import piece_seed, seeds
from .common import put, settings
from .runtime import PairCarrier, assert_neutral
from .training import fit, measure


def prepare_parent(q, p, data, directory, *, device="cpu", cfg=None):
    cfg = settings() if cfg is None else cfg
    if q["regime"] not in ("E_FROZEN", "E_PLASTIC"):
        raise ValueError("P must be established under E")
    s = seeds(q)
    model = PairCarrier(s["host"], q["insertion"], layout=q["layout"]).to(device)
    model.install("P", p, seed=piece_seed(q, p))
    # Both E plasticities share this pretraining; freezing is only applied at B.
    training = fit(
        model,
        data["a_train"],
        data["a_qual"],
        updates=cfg["pretrain_updates"],
        seed=s["schedule"],
        directory=directory,
        device=device,
        cfg=cfg,
    )
    quality = measure(model, data["a_qual"], torch.device(device))
    disabled = copy.deepcopy(model)
    with torch.no_grad():
        disabled.gates["P"].zero_()
    ablated = measure(disabled, data["a_qual"], torch.device(device))
    result = {
        "cohort": "E",
        "training": training,
        "qualification": quality,
        "P_gate": float(model.gates["P"].detach().tanh()),
        "P_ablation_A_delta": ablated["accuracy"] - quality["accuracy"],
        "P_inactive_kept": abs(float(model.gates["P"].detach())) <= 1e-8,
        "qualified": quality["accuracy"] >= 0.85,
        "parent_hash": module_sha256(model),
    }
    put(directory / "established.json", result)
    return model, result


def arms(parent, q, candidates):
    if q["regime"] not in ("E_FROZEN", "E_PLASTIC") or set(parent.slots) != {"P"}:
        raise ValueError("established P required")
    if len(candidates) != 4:
        raise ValueError("four candidates required")
    base = copy.deepcopy(parent)
    if q["regime"] == "E_FROZEN":
        base.freeze_slot("P")
    result, references = {"P": base}, {}
    for i, row in enumerate(candidates):
        result[f"PQ{i}"] = copy.deepcopy(base).install(
            "Q", row, seed=piece_seed(q, row)
        )
        references[f"PQ{i}"] = {}
        for label, count in control_profiles(verified_from(row)).items():
            key = f"PQ{i}_STATIC_{count}"
            result[key] = copy.deepcopy(base).install(
                "Q", seed=piece_seed(q, row), static_count=count
            )
            references[f"PQ{i}"][label] = key
    return result, references


def adapt(parent, model, q, data, directory, *, device="cpu", cfg=None):
    cfg = settings() if cfg is None else cfg
    if measure(parent, data["a_qual"], torch.device(device))["accuracy"] < 0.85:
        raise ValueError("unqualified established parent")
    assert_neutral(
        parent, model, data["b_train"].device_tensors(torch.device(device))[0][:32]
    )
    # A new AdamW is instantiated by fit: no A moments leak into any B arm.
    return fit(
        model,
        data["b_train"],
        data["b_qual"],
        updates=cfg["adaptation_updates"],
        seed=seeds(q)["schedule"],
        directory=directory,
        device=device,
        cfg=cfg,
        horizons=[cfg["adaptation_updates"]],
        outer_panels={"A": data["a_eval"], "B": data["b_eval"]},
    )
