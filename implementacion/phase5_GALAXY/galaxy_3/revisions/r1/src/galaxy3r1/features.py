import copy
import math
import time

import torch
from galaxy2_r14.core import verified_from
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.generation import GeneKind
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter
from neurodev_galaxy2.twins import TwinBranch, module_sha256

from galaxy3 import trials as old_trials
from galaxy3.catalog import queries as old_queries
from galaxy3.features import compute as base_compute

from .common import ART, V1, initialize, put, query_key
from .trials import data_for, load_parent, trial_seeds


def signed_log(value):
    value = float(value)
    if not math.isfinite(value):
        raise FloatingPointError("nonfinite structural probe")
    return math.copysign(math.log1p(abs(value)), value)


def compute(q, parent, data, piece_seed, lesion_seed):
    before, rng = module_sha256(parent), torch.get_rng_state().clone()
    gradients = [None if p.grad is None else p.grad.clone() for p in parent.parameters()]
    features, failure = base_compute(q, parent, data, piece_seed, lesion_seed)
    features["r_is_noop"] = 0.0
    for position in range(16):
        genes = q["genome"]["genes"]
        gene = genes[position] if position < len(genes) else None
        for kind in GeneKind:
            features[f"e_gene_{position:02}_{kind.value}"] = float(
                gene is not None and gene["kind"] == kind.value
            )
        features[f"e_attribute_{position:02}"] = 0.0 if gene is None else signed_log(gene["value"])
    panels = {}
    for task, role in (("A", "a_qual"), ("B", "b_train")):
        tokens, targets, _ = data[role].device_tensors(torch.device("cpu"))
        x, y = tokens[:64], targets[:64]
        panels[task] = x, y
        centered = x - x.mean(0)
        correlations = (centered * (2 * y - 1)[:, None, None]).mean(0)
        for p in range(8):
            for c in range(48):
                features[f"e_{task}_position_{p}_{c:02}"] = signed_log(correlations[p, c])
        for lag in (1, 2, 4):
            agreement = (x[:, lag:] * x[:, :-lag]).mean((1, 2))
            features[f"e_{task}_lag_{lag}"] = signed_log((agreement * (2 * y - 1)).mean())
    keys = [
        f"g_{task}_{kind}"
        for task in ("A", "B")
        for kind in ("gate", "head_norm", "block_norm", "pulse_plus", "pulse_minus")
    ]
    keys += ["g_head_cosine", "g_block_cosine", "g_gate_product", "g_probe_nonfinite"]
    features.update({k: 0.0 for k in keys})
    try:
        if failure:
            raise FloatingPointError(failure)
        with torch.random.fork_rng(devices=[]):
            model = copy.deepcopy(parent)
            model.block = BatchedCheckInterpreter(verified_from(q), initialization_seed=piece_seed)
            model.is_program = True
            model.branch = TwinBranch.CANDIDATE
            by_task = {}
            for task, (x, y) in panels.items():
                with torch.no_grad():
                    model.active_gain.zero_()
                loss = torch.nn.functional.cross_entropy(model(x, {})[0], y)
                gate = torch.autograd.grad(loss, model.active_gain)[0]
                features[f"g_{task}_gate"] = signed_log(gate)
                original = float(loss.detach())
                for name, value in (("plus", 0.01), ("minus", -0.01)):
                    with torch.no_grad():
                        model.active_gain.fill_(value)
                        current = torch.nn.functional.cross_entropy(model(x, {})[0], y)
                    features[f"g_{task}_pulse_{name}"] = signed_log(
                        (float(current) - original) / 0.01
                    )
                with torch.no_grad():
                    model.active_gain.fill_(0.01)
                head = list(model.head.parameters())
                block = list(model.block.parameters())
                loss = torch.nn.functional.cross_entropy(model(x, {})[0], y)
                values = torch.autograd.grad(loss, head + block, allow_unused=True)
                vectors = []
                for group, offset, params in (("head", 0, head), ("block", len(head), block)):
                    vector = (
                        torch.cat(
                            [
                                (torch.zeros_like(p) if v is None else v).detach().flatten()
                                for p, v in zip(params, values[offset : offset + len(params)])
                            ]
                        )
                        if params
                        else torch.zeros(1)
                    )
                    features[f"g_{task}_{group}_norm"] = signed_log(vector.norm())
                    vectors.append(vector)
                by_task[task] = vectors
            for i, name in enumerate(("head", "block")):
                a, b = by_task["A"][i], by_task["B"][i]
                features[f"g_{name}_cosine"] = float(
                    torch.nn.functional.cosine_similarity(a, b, dim=0, eps=1e-12)
                )
            features["g_gate_product"] = features["g_A_gate"] * features["g_B_gate"]
    except FloatingPointError as error:
        failure = str(error)
        features.update({k: 0.0 for k in keys})
        features["g_probe_nonfinite"] = 1.0
    assert module_sha256(parent) == before and torch.equal(torch.get_rng_state(), rng)
    assert all(
        (old is None and p.grad is None)
        or (old is not None and p.grad is not None and torch.equal(old, p.grad))
        for old, p in zip(gradients, parent.parameters())
    )
    assert all(math.isfinite(v) for v in features.values())
    return features, failure


def reused_queries():
    catalog = load_json(V1 / "catalog.json")
    return [q for c in ("development", "reserved") for q in old_queries(catalog, c)]


def key(q, reused=False):
    return (q["cohort"] + "__" if reused else "") + query_key(q)


def feature_job(job):
    q, reused = job
    initialize()
    path = ART / ("reused" if reused else q["cohort"]) / "features" / (key(q, reused) + ".json")
    if path.exists():
        return load_json(path)
    module = old_trials if reused else None
    parent = module.load_parent(q) if reused else load_parent(q)
    data = module.data_for(q) if reused else data_for(q)
    seeds = module.trial_seeds(q) if reused else trial_seeds(q)
    started = time.perf_counter()
    features, failure = compute(q, parent, data, seeds["piece"], seeds["host"])
    return put(
        path,
        {
            "query": q,
            "features": features,
            "shadow_failure": failure,
            "seconds": time.perf_counter() - started,
            "parent_hash": module_sha256(parent),
            "support_hashes": {k: data[k].sha256 for k in ("a_qual", "b_train")},
            "used_final_panels": False,
            "updated_receptor": False,
            "optimizer_steps": 0,
        },
    )
