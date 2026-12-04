"""Predecision-only shadow probes. Outcomes and final panels are never read here."""

from __future__ import annotations

import math
import time

import torch
from galaxy2_r14.cli import settings as historical_settings
from galaxy2_r14.core import CarrierModel, damage_host, load_head, panels, verified_from
from galaxy2_r14.study import anchor_key as historical_key
from galaxy2_r14.study import job_seed as historical_seed
from neurodev_galaxy2.durability import derived_seed, load_json
from neurodev_galaxy2.generation import GeneKind
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter
from neurodev_galaxy2.twins import module_sha256

from .common import ART, OLD, initialize, parent_key, put, query_key
from .trials import data_for, load_parent, trial_seeds


def summary(x):
    x = x.double()
    if not torch.isfinite(x).all():
        raise FloatingPointError("nonfinite shadow descriptor")
    return [
        float(x.mean()),
        float(x.std(unbiased=False)),
        float(x.abs().mean()),
        float(x.abs().max()),
        float((x == 0).float().mean()),
    ]


def add_stats(features, prefix, x):
    for key, value in zip(("mean", "std", "l1", "max", "zero"), summary(x)):
        features[prefix + key] = math.copysign(math.log1p(abs(value)), value)


@torch.inference_mode()
def compute(q, parent, data, piece_seed, lesion_seed):
    """Whitelist extraction: accepts only the pristine model and support panels."""
    before, rng = module_sha256(parent), torch.get_rng_state().clone()
    verified = verified_from(q)
    f = {
        "p_" + k: math.log1p(v)
        for k, v in verified.cost.to_dict().items()
        if isinstance(v, (int, float))
    }
    for layout in ("SET", "SEQUENCE", "GRID"):
        f["p_layout_" + layout] = float(q["genome"]["layout"] == layout)
    genes = q["genome"]["genes"]
    for kind in GeneKind:
        f["p_gene_" + kind.value] = sum(g["kind"] == kind.value for g in genes) / len(genes)
    f.update(
        p_gene_length=float(len(genes)),
        r_width=float(q["width"]),
        r_post=float(q["insertion"] == "POST_BODY"),
    )
    for name, panel in (("A", data["a_qual"]), ("B", data["b_train"])):
        tokens, targets, resets = (t[:64] for t in panel.device_tensors(torch.device("cpu")))
        logits, _, _ = parent(tokens, {})
        add_stats(f, "c_" + name + "_tokens_", tokens)
        add_stats(f, "c_" + name + "_logits_", logits)
        f["c_" + name + "_accuracy"] = float((logits.argmax(-1) == targets).float().mean())
        f["c_" + name + "_balance"] = float(targets.float().mean())
        f["c_" + name + "_resets"] = float(resets.float().mean())
        # Observable correlations, not the teacher or its mechanism ID.
        correlations = ((tokens.mean(1) - tokens.mean((0, 1))) * (2 * targets - 1)[:, None]).mean(0)
        for i, value in enumerate(correlations):
            f[f"c_{name}_correlation_{i:02}"] = float(value)
        if name == "B":
            support = tokens
    damaged, _ = damage_host(parent, 0.5, lesion_seed)
    tokens, targets, _ = (t[:64] for t in data["a_qual"].device_tensors(torch.device("cpu")))
    logits, _, _ = damaged(tokens, {})
    f["d_accuracy"] = float((logits.argmax(-1) == targets).float().mean())
    add_stats(f, "d_logits_", logits)
    failure = None
    for prefix in ("s_output_", "s_sensitivity_", "s_state_", "f_output_", "f_state_"):
        for key in ("mean", "std", "l1", "max", "zero"):
            f[prefix + key] = 0.0
    try:
        with torch.random.fork_rng(devices=[]):
            block = BatchedCheckInterpreter(verified, initialization_seed=piece_seed)
            generator = torch.Generator().manual_seed(
                derived_seed("G3_UNIVERSAL_PROBE", q["genome"]["layout"])
            )
            x = torch.randn(16, 8, 48, generator=generator)
            a = block(x, {})
            b = block(x.roll(1, 1), {})
            c = block(x, a.next_state)
            add_stats(f, "s_output_", a.output)
            add_stats(f, "s_sensitivity_", b.output - a.output.roll(1, 1))
            add_stats(f, "s_state_", c.output - a.output)
            if q["insertion"] == "POST_BODY":
                support = support + parent.head["body"](support)
            a = block(support, {})
            b = block(support, a.next_state)
            add_stats(f, "f_output_", a.output - support)
            add_stats(f, "f_state_", b.output - a.output)
    except FloatingPointError as error:
        failure = str(error)
    f["f_probe_nonfinite"] = float(failure is not None)
    assert module_sha256(parent) == before and torch.equal(rng, torch.get_rng_state())
    if not all(math.isfinite(v) for v in f.values()):
        raise ValueError("nonfinite features")
    return f, failure


def feature_job(job):
    q, historical = job
    initialize()
    key = q["job"] if historical else query_key(q)
    directory = ART / ("historical" if historical else q["cohort"]) / "features"
    path = directory / (key + ".json")
    if path.exists():
        old = load_json(path)
        assert old["query"] == q
        return old
    started = time.perf_counter()
    if historical:
        cfg = historical_settings()
        seed = historical_seed(cfg, q["source_seed"])
        parent_dir = OLD / "parents" / historical_key(q, q["width"], q["insertion"])
        parent = load_head(
            CarrierModel(seed, q["width"], q["insertion"]),
            parent_dir,
            "pretrain_A",
            torch.device("cpu"),
        )
        data = panels(seed, q["mechanism"], cfg)
        piece_seed = lesion_seed = seed
        parent_id = str(parent_dir)
    else:
        parent, data = load_parent(q), data_for(q)
        piece_seed, lesion_seed = trial_seeds(q)["piece"], trial_seeds(q)["host"]
        parent_id = parent_key(q)
    f, failure = compute(q, parent, data, piece_seed, lesion_seed)
    return put(
        path,
        {
            "query": q,
            "features": f,
            "shadow_failure": failure,
            "support_panels": {"A": data["a_qual"].sha256, "B": data["b_train"].sha256},
            "parent_id": parent_id,
            "parent_hash": module_sha256(parent),
            "seconds": time.perf_counter() - started,
            "availability": "PREINSERTION_EXCEPT_d_PREFIX_FOR_DAMAGED_REPAIR_QUERY_ONLY",
            "no_final_panel_used": True,
            "receiver_unchanged": True,
        },
    )


def historical_queries(catalog):
    rows = []
    for p in load_json(OLD / "catalog.json")["programs"]:
        origin = catalog["historical_programs"][p["program_sha256"]]
        for width, insertion in ((16, "PRE_BODY"), (16, "POST_BODY"), (32, "POST_BODY")):
            rows.append(
                {
                    **p,
                    "width": width,
                    "insertion": insertion,
                    "cohort": "historical",
                    "family": origin["family"],
                    "source_lineage": p["lineage"],
                    "job": f"{p['lineage']}__{p['selection']}__{width}_{insertion}",
                }
            )
    return rows
