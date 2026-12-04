import copy
import time

import torch
from galaxy2_r14.core import (
    CarrierModel,
    accuracy,
    control_profiles,
    fit,
    panels,
    state_diagnostic,
    verified_from,
    verify_neutral,
)
from galaxy3r1.features import compute as old_features
from galaxy3r1.features import signed_log
from neurodev_galaxy2.arena import _dataset_sha256
from neurodev_galaxy2.durability import (
    derived_seed,
    load_checkpoint,
    load_json,
    save_checkpoint,
    worker_lock,
)
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter
from neurodev_galaxy2.twins import TwinBranch, module_sha256

from .common import ART, initialize, parent_key, put, query_key, seeds, settings


def data_for(q):
    return panels(seeds(q)["data"], q["mechanism"], settings())


def load_parent(q):
    model = CarrierModel(seeds(q)["host"], q["width"], q["insertion"])
    state = load_checkpoint(
        ART / "parents" / parent_key(q) / "initial.json", device=torch.device("cpu")
    )
    model.head.load_state_dict(state["head"])
    return model


def parent_job(q):
    initialize()
    directory = ART / "parents" / parent_key(q)
    identity = {k: q[k] for k in ("mechanism", "replica", "init", "width", "insertion", "regime")}
    with worker_lock(directory / ".lock"):
        if (directory / "result.json").exists():
            old = load_json(directory / "result.json")
            assert old["identity"] == identity
            return old
        data, s, cfg = data_for(q), seeds(q), settings()
        model = CarrierModel(s["host"], q["width"], q["insertion"])
        training = None
        if q["regime"] == "transfer":
            training = fit(
                model,
                data["a_train"],
                data["a_qual"],
                cfg["pretrain_updates"],
                s["schedule"],
                "pretrain_A",
                cfg,
                directory,
                torch.device("cpu"),
            )
        save_checkpoint(directory / "initial.json", {"head": model.head.state_dict()})
        qualification = accuracy(model, data["a_qual"], torch.device("cpu"))
        return put(
            directory / "result.json",
            {
                "identity": identity,
                "training": training,
                "A_qualification": qualification,
                "mastered": q["regime"] == "transfer" and qualification >= 0.85,
                "A_before": accuracy(model, data["a_eval"], torch.device("cpu")),
                "B_before": accuracy(model, data["b_eval"], torch.device("cpu")),
                "parent_hash": module_sha256(model),
                "panels": {k: p.manifest() for k, p in data.items()},
            },
        )


def features(q, parent, data):
    before, rng = module_sha256(parent), torch.get_rng_state().clone()
    f, failure = old_features(q, parent, data, seeds(q)["piece"], seeds(q)["host"])
    f = {k: v for k, v in f.items() if not k.startswith("d_")}
    f["r_scratch"] = float(q["regime"] == "scratch")
    keys = [
        f"u_{task}_{key}"
        for task in ("A", "B")
        for key in (
            "displacement",
            "input_sensitivity",
            "state_response",
            "parameter_live_fraction",
            "parameter_gradient",
        )
    ]
    f.update({k: 0.0 for k in keys})
    try:
        if failure:
            raise FloatingPointError(failure)
        with torch.random.fork_rng(devices=[]):
            block = BatchedCheckInterpreter(verified_from(q), initialization_seed=seeds(q)["piece"])
            for task, role in (("A", "a_qual"), ("B", "b_train")):
                x = data[role].device_tensors(torch.device("cpu"))[0][:64]
                with torch.no_grad():
                    if q["insertion"] == "POST_BODY":
                        x = x + parent.head["body"](x)
                y = block(x, {})
                with torch.no_grad():
                    changed = block(x + 0.01 * x.roll(1, -1), {})
                    repeated = block(x, y.next_state)
                    f[f"u_{task}_displacement"] = signed_log((y.output - x).square().mean().sqrt())
                    f[f"u_{task}_input_sensitivity"] = signed_log(
                        (changed.output - y.output).square().mean().sqrt() / 0.01
                    )
                    f[f"u_{task}_state_response"] = signed_log(
                        (repeated.output - y.output).square().mean().sqrt()
                    )
                params = list(block.parameters())
                if params and y.output.requires_grad:
                    grads = torch.autograd.grad(y.output.square().mean(), params, allow_unused=True)
                    vec = torch.cat(
                        [
                            (torch.zeros_like(p) if g is None else g).detach().flatten()
                            for p, g in zip(params, grads)
                        ]
                    )
                    f[f"u_{task}_parameter_gradient"] = signed_log(vec.norm())
                    f[f"u_{task}_parameter_live_fraction"] = float(
                        (vec.abs() > 1e-12).float().mean()
                    )
    except FloatingPointError as error:
        failure = str(error)
        f.update({k: 0.0 for k in keys})
    assert before == module_sha256(parent) and torch.equal(rng, torch.get_rng_state())
    return f, failure


def feature_job(q):
    initialize()
    path = ART / "features" / (query_key(q) + ".json")
    if path.exists():
        old = load_json(path)
        assert old["query"] == q
        return old
    started = time.perf_counter()
    parent, data = load_parent(q), data_for(q)
    f, failure = features(q, parent, data)
    return put(
        path,
        {
            "query": q,
            "features": f,
            "failure": failure,
            "seconds": time.perf_counter() - started,
            "optimizer_steps": 0,
            "parent_hash": module_sha256(parent),
            "outer_panels_used": False,
        },
    )


class PerturbedPanel:
    def __init__(self, original, seed):
        self.mechanism = original.mechanism
        x, y, resets = original.device_tensors(torch.device("cpu"))
        rng = torch.Generator().manual_seed(derived_seed(seed, "declared_noise_sigma_0.1"))
        self.tensors = (
            x + settings()["perturbation_std"] * torch.randn(x.shape, generator=rng),
            y,
            resets,
        )
        self.sha256 = _dataset_sha256(*self.tensors)

    def __len__(self):
        return len(self.tensors[1])

    def device_tensors(self, device):
        return tuple(x.to(device) for x in self.tensors)


def evaluate(q, directory, static_count=None, candidate=False):
    data, parent, cfg, s = data_for(q), load_parent(q), settings(), seeds(q)
    model = copy.deepcopy(parent)
    if candidate:
        model.block = BatchedCheckInterpreter(verified_from(q), initialization_seed=s["piece"])
        model.branch, model.is_program = TwinBranch.CANDIDATE, True
    elif static_count is not None:
        model = CarrierModel(s["host"], q["width"], q["insertion"], static_parameters=static_count)
        model.head.load_state_dict(parent.head.state_dict())
        model.branch = TwinBranch.CANDIDATE
    verify_neutral(model, parent, data["b_qual"], torch.device("cpu"))
    training = fit(
        model,
        data["b_train"],
        data["b_qual"],
        cfg["adaptation_updates"],
        s["schedule"],
        "acquire_B",
        cfg,
        directory,
        torch.device("cpu"),
    )
    inner = {
        k: accuracy(model, data[role], torch.device("cpu"))
        for k, role in (("B", "b_qual"), ("A", "a_qual"))
    }
    outer = {
        k: accuracy(model, data[role], torch.device("cpu"))
        for k, role in (("B", "b_eval"), ("A", "a_eval"))
    }
    secondary_failures, noisy, state = {}, None, None
    try:
        noisy = accuracy(model, PerturbedPanel(data["b_eval"], s["data"]), torch.device("cpu"))
    except FloatingPointError as error:
        secondary_failures["noise"] = str(error)
    try:
        state = state_diagnostic(model, data["b_eval"], s["schedule"], 8, torch.device("cpu"))
    except FloatingPointError as error:
        secondary_failures["state"] = str(error)
    return {
        "training": training,
        "inner": inner,
        "outer": outer,
        "noise_B": noisy,
        "state": state,
        "secondary_failures": secondary_failures,
        "gate_after": float(model.active_gain.detach().tanh()),
        "neutral_verified": True,
    }


def control_key(q, count):
    return parent_key(q) + ("__NOOP" if count is None else f"__STATIC_{count}")


def control_jobs(rows):
    jobs = {}
    for q in rows:
        for count in (None, *control_profiles(verified_from(q)).values()):
            jobs[control_key(q, count)] = (q, count)
    return list(jobs.values())


def control_job(job):
    q, count = job
    initialize()
    directory = ART / "controls" / control_key(q, count)
    with worker_lock(directory / ".lock"):
        if (directory / "result.json").exists():
            return load_json(directory / "result.json")
        result = evaluate(q, directory, static_count=count)
        return put(directory / "result.json", result)


def context_job(q):
    initialize()
    directory = ART / "contexts" / query_key(q)
    with worker_lock(directory / ".lock"):
        if (directory / "result.json").exists():
            old = load_json(directory / "result.json")
            assert old["query"] == q
            return old
        failure, candidate = None, None
        try:
            candidate = evaluate(q, directory / "CANDIDATE", candidate=True)
        except FloatingPointError as error:
            failure = str(error)
        refs = {
            "NOOP": control_key(q, None),
            **{
                name: control_key(q, count)
                for name, count in control_profiles(verified_from(q)).items()
            },
        }
        return put(
            directory / "result.json",
            {"query": q, "candidate": candidate, "failure": failure, "controls": refs},
        )


def controls(record):
    return {
        k: load_json(ART / "controls" / v / "result.json") for k, v in record["controls"].items()
    }
