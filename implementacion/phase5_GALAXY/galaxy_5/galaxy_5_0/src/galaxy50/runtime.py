"""Task-aware parallel primitive branches, explicit episode state, neutral edits."""

import copy
from contextlib import contextmanager
import torch
from torch import nn
from galaxy4r1.runtime import Carrier
from galaxy4r1.programs import verified
from galaxy2_r14.core import ActiveStatic
from galaxy35.runtime import transaction
from galaxy35r1.runtime import BootstrapCarrier, assert_neutral_episode
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter
from neurodev_galaxy2.twins import module_sha256
from neurodev_galaxy2.durability import load_checkpoint, save_checkpoint
from .common import digest, settings


class Organism(nn.Module):
    def __init__(self, seed, layout):
        super().__init__()
        base = Carrier(seed, layout=layout)
        self.body = base.head["body"]
        self.heads = nn.ModuleDict({"A": base.head["readout"]})
        self.routes = nn.ModuleDict({"A": nn.ParameterDict()})
        self.slots = nn.ModuleDict()
        self.specs = {}
        self.seed, self.layout, self.active_task = seed, layout, "A"
        self.policy = "private"

    @property
    def gates(self):
        return self.routes[self.active_task]

    def add_task(self, task, source):
        if task in self.heads:
            raise ValueError("duplicate task")
        self.heads[task] = copy.deepcopy(self.heads[source])
        self.routes[task] = copy.deepcopy(self.routes[source])
        self.active_task = task

    def install(self, slot, row=None, *, seed, static_count=None):
        if slot in self.slots or (row is None) == (static_count is None):
            raise ValueError("invalid install")
        if row is not None:
            v = verified(row)
            if v.physical_program.layout.value != self.layout:
                raise ValueError("layout")
            block = BatchedCheckInterpreter(v, initialization_seed=seed)
            spec = dict(kind="program", program=copy.deepcopy(row), seed=seed)
        else:
            if not isinstance(static_count, int) or not 0 < static_count <= 3072:
                raise ValueError("static count")
            block = ActiveStatic(static_count, seed)
            spec = dict(kind="static", count=static_count, seed=seed)
        self.slots[slot] = block.to(next(self.parameters()).device)
        self.specs[slot] = spec
        for route in self.routes.values():
            route[slot] = nn.Parameter(
                torch.zeros((), device=next(self.parameters()).device)
            )
        if (
            self.parameters_count() > settings()["max_parameters"]
            or len(self.slots) > 3
        ):
            self.remove(slot)
            raise ValueError("resource budget")
        return self

    def remove(self, slot):
        if slot == "P":
            raise ValueError("P is protected")
        if slot not in self.slots:
            raise ValueError("unknown branch")
        archived = dict(
            spec=copy.deepcopy(self.specs[slot]),
            weights=copy.deepcopy(self.slots[slot].state_dict()),
            gates={t: p[slot].detach().clone() for t, p in self.routes.items()},
            order=list(self.slots),
            trainable={n: p.requires_grad for n, p in self.named_parameters()},
        )
        del self.slots[slot]
        del self.specs[slot]
        for route in self.routes.values():
            del route[slot]
        return archived

    def reactivate(self, slot, archive):
        s = archive["spec"]
        self.install(
            slot, s.get("program"), seed=s["seed"], static_count=s.get("count")
        )
        self.slots[slot].load_state_dict(archive["weights"])
        with torch.no_grad():
            for t, v in archive["gates"].items():
                self.routes[t][slot].copy_(v)
        order = [s for s in archive["order"] if s in self.slots] + [
            s for s in self.slots if s not in archive["order"]
        ]
        self.slots = nn.ModuleDict({s: self.slots[s] for s in order})
        self.specs = {s: self.specs[s] for s in order}
        for t in self.routes:
            self.routes[t] = nn.ParameterDict({s: self.routes[t][s] for s in order})
        for n, p in self.named_parameters():
            if n in archive["trainable"]:
                p.requires_grad_(archive["trainable"][n])

    def configure(self, mode, task, new_slot=None):
        self.active_task = task
        self.requires_grad_(True)
        # Old task-specific heads/routes are immutable without explicit replay.
        for t in self.heads:
            if t != task and mode != "replay":
                self.heads[t].requires_grad_(False)
                self.routes[t].requires_grad_(False)
        if mode == "isolate":
            self.body.requires_grad_(False)
            for s in self.slots:
                self.slots[s].requires_grad_(s == new_slot)

    def parameters_count(self):
        return sum(v.numel() for v in self.parameters())

    def description(self):
        return dict(
            schema="GALAXY50_ORGANISM_V1",
            seed=self.seed,
            layout=self.layout,
            tasks=list(self.heads),
            specs=copy.deepcopy(self.specs),
            active_task=self.active_task,
            trainable={n: p.requires_grad for n, p in self.named_parameters()},
            composition="PRE_BODY_parallel_task_aware_private_episode_state",
        )

    @classmethod
    def from_description(cls, d):
        if d["schema"] != "GALAXY50_ORGANISM_V1":
            raise ValueError("schema")
        m = cls(d["seed"], d["layout"])
        for t in d["tasks"][1:]:
            m.add_task(t, "A")
        for s, spec in d["specs"].items():
            m.install(
                s,
                spec.get("program"),
                seed=spec["seed"],
                static_count=spec.get("count"),
            )
        if set(d["trainable"]) != set(dict(m.named_parameters())):
            raise ValueError("trainability mismatch")
        for n, p in m.named_parameters():
            p.requires_grad_(d["trainable"][n])
        m.active_task = d["active_task"]
        return m

    validate_state = BootstrapCarrier.validate_state

    def forward(self, tokens, state=None):
        state = self.validate_state(state)
        public, private = dict(state["public"]), dict(state["private"])
        x = tokens
        out = x
        writes = 0
        for slot, block in self.slots.items():
            prefix = slot + "/"
            gate = self.gates[slot]
            opened = bool(gate.detach() != 0)
            if self.specs[slot]["kind"] == "program":
                pub = {
                    k[len(prefix) :]: v
                    for k, v in state["public"].items()
                    if k.startswith(prefix)
                }
                pri = {
                    k[len(prefix) :]: v
                    for k, v in state["private"].items()
                    if k.startswith(prefix)
                }
                result = block(x, (pub or pri) if opened else (pri or pub))
                value = result.output
                target = public if opened else private
                target.update({prefix + k: v for k, v in result.next_state.items()})
                if opened:
                    private = {
                        k: v for k, v in private.items() if not k.startswith(prefix)
                    }
                writes += result.state_writes
            else:
                value = block(x)
            out = out + gate.tanh() * (value - x)
        out = out + self.body(out)
        logits = self.heads[self.active_task](out.mean(1))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("nonfinite organism output")
        return logits, {"public": public, "private": private}, writes


def fingerprint(m):
    return digest(dict(description=m.description(), weights=module_sha256(m)))


@contextmanager
def task_context(m, task):
    old = m.active_task
    m.active_task = task
    try:
        yield m
    finally:
        m.active_task = old


def restore(path, device="cpu"):
    ck = load_checkpoint(path, device=torch.device(device))
    m = Organism.from_description(ck["description"]).to(device)
    m.load_state_dict(ck["model"])
    return m, ck


def snapshot(path, m, **extra):
    save_checkpoint(
        path,
        dict(
            description=m.description(),
            model=m.state_dict(),
            fingerprint=fingerprint(m),
            **extra,
        ),
    )


def apply_patch(m, slot, row, init_seed, expected):
    if fingerprint(m) != expected:
        raise ValueError("stale patch")
    m.install(slot, row, seed=init_seed)
