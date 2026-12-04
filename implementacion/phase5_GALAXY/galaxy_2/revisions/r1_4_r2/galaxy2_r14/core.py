"""Measured anchors, active static controls, and deterministic diagnostic training."""

from __future__ import annotations

import copy
import time
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from neurodev_galaxy2.arena import ArenaSplit, Mechanism, MechanisticDataset, _dataset_sha256
from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_galaxy2.durability import derived_seed, load_checkpoint
from neurodev_galaxy2.generation import ProgramGenome
from neurodev_galaxy2.r2_api import verify_program
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter
from neurodev_galaxy2.twins import (
    TwinBranch,
    TwinConfig,
    _accuracy,
    _train_curve,
    batch_schedule,
    episodic_batch_schedule,
    module_sha256,
    normalized_auc,
)


class LinearAnchor:
    """An explicitly easy, balanced A with a hidden dense linear teacher.

    The teacher is part of the task, not a program seed or a search primitive.
    Train/qualification/evaluation/return panels are independent. Conditional
    rejection balances classes without exposing a label or task ID in inputs.
    """

    def __init__(self, seed, role, examples, layout):
        self.mechanism = SimpleNamespace(episodic=False)
        teacher_rng = torch.Generator().manual_seed(derived_seed(seed, "teacher"))
        teacher = torch.randn(48, generator=teacher_rng)
        teacher /= teacher.norm()
        rng = torch.Generator().manual_seed(derived_seed(seed, role, "panel"))
        groups = [[], []]
        counts = [0, 0]
        while min(counts) < examples // 2:
            tokens = torch.randn(examples, 8, 48, generator=rng)
            labels = (tokens.mean(1) @ teacher > 0).long()
            for label in (0, 1):
                selected = tokens[labels == label][: examples // 2 - counts[label]]
                groups[label].append(selected)
                counts[label] += len(selected)
        order = torch.randperm(examples, generator=rng)
        self.tokens = torch.cat([torch.cat(g) for g in groups])[order]
        self.targets = torch.cat([torch.full((examples // 2,), c) for c in (0, 1)])[order]
        self.resets = torch.ones(examples, dtype=torch.bool)
        self.sha256 = _dataset_sha256(self.tokens, self.targets, self.resets)
        self.identity = {
            "task": "DENSE_LINEAR_ANCHOR",
            "layout": layout,
            "seed": seed,
            "role": role,
            "examples": examples,
            "teacher_sha256": canonical_sha256(teacher.tolist()),
            "dataset_sha256": self.sha256,
        }
        self.resident = {}

    def __len__(self):
        return len(self.targets)

    def manifest(self):
        return dict(self.identity)

    def device_tensors(self, device):
        key = str(device)
        if key not in self.resident:
            self.resident[key] = tuple(
                t.to(device) for t in (self.tokens, self.targets, self.resets)
            )
        return self.resident[key]


class ActiveStatic(nn.Module):
    """Fixed topology with exactly P active parameters, and 8*P logical MACs.

    Bias-free 48->rank->48 with tanh, plus at most 95 genuine weighted edges.
    There is no unused padding. P=0 is fixed elementwise tanh, NOT free runtime.
    Logical MACs are a resource axis, not a promise about kernel time or all FLOPs.
    """

    def __init__(self, parameters, seed):
        super().__init__()
        if parameters < 0:
            raise ValueError("negative control size")
        self.count = parameters
        rank, remainder = divmod(parameters, 96)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            if rank:
                self.down = nn.Linear(48, rank, bias=False)
                self.up = nn.Linear(rank, 48, bias=False)
            else:
                self.down = self.up = None
            self.edges = nn.Parameter(torch.randn(remainder) / 48**0.5) if remainder else None
        assert sum(p.numel() for p in self.parameters()) == parameters

    def forward(self, x):
        y = self.up(self.down(x).tanh()) if self.down is not None else x.tanh()
        if self.edges is not None:
            first = min(48, self.edges.numel())
            y = y + F.pad(x[..., :first] * self.edges[:first], (0, 48 - first))
            if self.edges.numel() > 48:
                second = self.edges.numel() - 48
                y = y + F.pad(x.roll(1, -1)[..., :second] * self.edges[48:], (0, 48 - second))
        return y

    def profile(self):
        rank, remainder = divmod(self.count, 96)
        return {
            "active_parameters": self.count,
            "logical_forward_macs": 8 * self.count,
            "logical_training_macs_proxy": 24 * self.count,
            "nonlinear_scalar_evaluations": 8 * (rank if rank else 48),
            "weighted_extra_edges": remainder,
            "macs_are_not_latency_or_total_flops": True,
            "unused_parameters": 0,
        }


def control_profiles(verified):
    parameters = verified.cost.resident_parameters
    macs = verified.cost.forward_macs_per_example
    if macs % 8:
        raise ValueError("exact MAC control unavailable: do not silently round the target")
    return {"PARAMETER_STATIC": parameters, "MAC_STATIC": macs // 8}


class CarrierModel(nn.Module):
    def __init__(self, seed, width, insertion, *, verified=None, static_parameters=None):
        super().__init__()
        if insertion not in {"PRE_BODY", "POST_BODY"}:
            raise ValueError("unknown insertion point")
        self.insertion = insertion
        self.branch = TwinBranch.NOOP_RESOURCE_SHAM
        self.active_gain = nn.Parameter(torch.zeros(()))
        self.block = None
        self.is_program = verified is not None
        if verified is not None:
            self.block = BatchedCheckInterpreter(verified, initialization_seed=seed)
        elif static_parameters is not None:
            self.block = ActiveStatic(
                static_parameters, derived_seed(seed, "static", static_parameters)
            )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 1)
            self.head = nn.ModuleDict(
                {
                    "body": nn.Sequential(nn.Linear(48, width), nn.GELU(), nn.Linear(width, 48)),
                    "readout": nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 2)),
                }
            )

    def forward(self, tokens, state=None):
        x, next_state, writes = tokens, {}, 0
        if self.insertion == "POST_BODY":
            x = x + self.head["body"](x)
        if self.branch is TwinBranch.CANDIDATE:
            if self.is_program:
                result = self.block(x, state)
                output, next_state, writes = result.output, result.next_state, result.state_writes
            else:
                output = self.block(x)
            x = x + self.active_gain.tanh() * (output - x)
        if self.insertion == "PRE_BODY":
            x = x + self.head["body"](x)
        return self.head["readout"](x.mean(1)), next_state, writes


def panels(seed, mechanism, settings):
    layout = mechanism.split("_")[0]
    anchor_seed = derived_seed(seed, "anchor")
    result = {
        role: LinearAnchor(anchor_seed, role, examples, layout)
        for role, examples in (
            ("a_train", settings["pretrain_train_examples"]),
            ("a_qual", settings["qualification_examples"]),
            ("a_eval", settings["evaluation_examples"]),
            ("a_return", settings["adaptation_train_examples"]),
        )
    }
    for role, split in (
        ("b_train", ArenaSplit.SEARCH_TRAIN),
        ("b_qual", ArenaSplit.SEARCH_INNER),
        ("b_eval", ArenaSplit.POSTFREEZE_ECOLOGY),
    ):
        result[role] = MechanisticDataset(
            Mechanism(mechanism),
            split,
            seed=derived_seed(seed, "B"),
            examples=settings["adaptation_train_examples"]
            if role == "b_train"
            else settings["evaluation_examples"],
        )
    assert len({p.sha256 for p in result.values()}) == len(result)
    return result


def fit(model, train, report, updates, seed, role, settings, directory, device):
    config = TwinConfig(
        updates=updates,
        batch_size=settings["batch_size"],
        evaluation_interval=max(1, updates // settings["curve_intervals"]),
        checkpoint_interval=settings["checkpoint_interval_updates"],
    )
    factory = episodic_batch_schedule if train.mechanism.episodic else batch_schedule
    schedule = factory(len(train), updates, config.batch_size, derived_seed(seed, role, "batches"))
    started = time.perf_counter()
    try:
        curve, writes, examples, _ = _train_curve(
            model,
            train,
            report,
            schedule,
            device=device,
            config=config,
            checkpoint=directory / f"{role}.json",
        )
    except FloatingPointError as error:
        raise FloatingPointError(f"{role}: {error}") from error
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError(f"{role}: nonfinite trained weights")
    return {
        "curve": list(curve),
        "auc": normalized_auc(curve),
        "endpoint": curve[-1],
        "state_writes": writes,
        "training_examples": examples,
        "updates": updates,
        "seconds_this_invocation": time.perf_counter() - started,
        "model_sha256": module_sha256(
            model.head if model.branch is TwinBranch.NOOP_RESOURCE_SHAM else model
        ),
    }


def load_head(model, directory, role, device):
    checkpoint = load_checkpoint(directory / f"{role}.json", device=device)
    model.head.load_state_dict(checkpoint["model"], strict=True)
    return model


def damage_host(model, fraction, seed):
    damaged = copy.deepcopy(model)
    generator = torch.Generator().manual_seed(derived_seed(seed, "whole_host_lesion"))
    masks = {}
    masked_entries = total_entries = 0
    with torch.no_grad():
        for name, parameter in damaged.head.named_parameters():
            mask = torch.rand(parameter.shape, generator=generator) < fraction
            parameter.masked_fill_(mask.to(parameter.device), 0.0)
            masks[name] = mask.tolist()
            masked_entries += int(mask.sum())
            total_entries += mask.numel()
    return damaged, {
        "scope": "ALL_HOST_PARAMETERS_BEFORE_B",
        "fraction_probability": fraction,
        "masked_entries": masked_entries,
        "host_entries": total_entries,
        "mask_sha256": canonical_sha256(masks),
    }


@torch.inference_mode()
def verify_neutral(model, parent, panel, device):
    tokens = panel.device_tensors(device)[0]
    if not torch.equal(model(tokens, {})[0], parent(tokens, {})[0]):
        raise AssertionError("implantation is not exactly functionally neutral")


@torch.inference_mode()
def state_diagnostic(model, panel, seed, permutations, device):
    if not panel.mechanism.episodic:
        return None
    before = module_sha256(model)
    tokens, targets, _ = panel.device_tensors(device)
    tokens, targets = tokens.reshape(-1, 2, 8, 48), targets.reshape(-1, 2)
    first, state, _ = model(tokens[:, 0], {})
    natural, _, _ = model(tokens[:, 1], state)
    reset, _, _ = model(tokens[:, 1], {})
    accuracy = lambda y, t: float((y.argmax(-1) == t).float().mean())
    rng = torch.Generator().manual_seed(derived_seed(seed, "state_permutation"))
    swapped = []
    for _ in range(permutations):
        shift = int(torch.randint(1, len(tokens), (), generator=rng))
        logits, _, _ = model(tokens[:, 1], {k: v.roll(shift, 0) for k, v in state.items()})
        swapped.append(accuracy(logits, targets[:, 1]))
    natural_acc = accuracy(natural, targets[:, 1])
    reset_acc = accuracy(reset, targets[:, 1])
    shuffled_acc = sum(swapped) / len(swapped)
    assert module_sha256(model) == before
    return {
        "first_accuracy": accuracy(first, targets[:, 0]),
        "second_accuracy": natural_acc,
        "reset_accuracy": reset_acc,
        "permuted_accuracy": shuffled_acc,
        "natural_minus_reset": natural_acc - reset_acc,
        "natural_minus_permuted": natural_acc - shuffled_acc,
        "state_slots": len(state),
        "no_weight_update": True,
    }


def verified_from(row):
    verified = verify_program(ProgramGenome.from_dict(row["genome"]).to_program())
    if verified.program_sha256 != row["program_sha256"]:
        raise ValueError("genome does not match frozen program identity")
    return verified


def accuracy(model, panel, device):
    return _accuracy(model, panel, device)
