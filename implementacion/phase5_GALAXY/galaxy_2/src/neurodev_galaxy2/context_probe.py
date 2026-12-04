"""Post-search contextual atlas: genuine A -> B -> frozen A -> relearn A twins.

This diagnostic is separate from the stationary discovery score. It does not
pretend that within-family fine-tuning is memory recovery, or that one carrier
ABI is evidence of generalization to arbitrary real-world interfaces.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from .arena import ArenaSplit, Mechanism, MechanisticDataset
from .durability import derived_seed, load_json, save_json, worker_lock
from .provenance import package_source_sha256
from .runtime_fast import BatchedCheckInterpreter
from .twins import (
    TwinBranch,
    TwinConfig,
    _accuracy,
    _train_curve,
    batch_schedule,
    episodic_batch_schedule,
    module_sha256,
    normalized_auc,
)


@dataclass(frozen=True)
class ContextConfig:
    seed: int = 6310001
    width: int = 16
    insertion: str = "PRE_BODY"
    pretrain_updates: int = 64
    adaptation_updates: int = 64
    recovery_updates: int = 32
    examples: int = 256
    batch_size: int = 32
    lesion_fraction: float = 0.2

    def __post_init__(self):
        if self.insertion not in {"PRE_BODY", "POST_BODY"}:
            raise ValueError("unsupported insertion context")
        if (
            min(
                self.width,
                self.pretrain_updates,
                self.adaptation_updates,
                self.recovery_updates,
                self.examples,
                self.batch_size,
            )
            < 1
        ):
            raise ValueError("context budgets must be positive")
        if not 0 < self.lesion_fraction < 1:
            raise ValueError("lesion fraction must be in (0, 1)")


class ContextClassifier(nn.Module):
    def __init__(self, verified, config):
        super().__init__()
        self.program = BatchedCheckInterpreter(verified, initialization_seed=config.seed)
        self.branch = TwinBranch.NOOP_RESOURCE_SHAM
        self.insertion = config.insertion
        self.active_gain = nn.Parameter(torch.zeros(()))
        # All host randomness is independent of candidate structure.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed + 1)
            self.head = nn.ModuleDict(
                {
                    "body": nn.Sequential(
                        nn.Linear(48, config.width), nn.GELU(), nn.Linear(config.width, 48)
                    ),
                    "readout": nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 2)),
                }
            )

    def forward(self, tokens, state=None):
        x = tokens
        if self.insertion == "POST_BODY":
            x = x + self.head["body"](x)
        if self.branch is TwinBranch.CANDIDATE:
            result = self.program(x, state)
            x = x + self.active_gain.tanh() * (result.output - x)
            next_state, writes = result.next_state, result.state_writes
        else:
            next_state, writes = {}, 0
        if self.insertion == "PRE_BODY":
            x = x + self.head["body"](x)
        return self.head["readout"](x.mean(1)), next_state, writes


def _schedule(dataset, updates, config, role):
    seed = derived_seed("R13_CONTEXT", config.seed, role)
    factory = episodic_batch_schedule if dataset.mechanism.episodic else batch_schedule
    return factory(len(dataset), updates, config.batch_size, seed)


def _fit(model, train, report, updates, config, device, directory, role):
    twin = TwinConfig(updates=updates, evaluation_interval=1, batch_size=config.batch_size)
    curve, writes, examples, _ = _train_curve(
        model,
        train,
        report,
        _schedule(train, updates, config, role),
        device=device,
        config=twin,
        checkpoint=directory / f"{role}.json",
        evaluation_interval=max(1, updates // 8),
    )
    return {
        "curve": list(curve),
        "auc": normalized_auc(curve),
        "state_writes": writes,
        "training_examples": examples,
    }


def run_context_probe(
    verified, mechanism: Mechanism, config: ContextConfig, output: Path, *, device: torch.device
) -> dict:
    with worker_lock(output / ".worker.lock"):
        identity = {
            "revision": "R1.3",
            "source": package_source_sha256(),
            "program": verified.program_sha256,
            "mechanism": mechanism.value,
            "context": asdict(config),
            "device": str(device),
            "torch": str(torch.__version__),
        }
        manifest = output / "identity.json"
        if manifest.exists() and load_json(manifest) != identity:
            raise ValueError("context probe identity changed")
        if not manifest.exists():
            save_json(manifest, identity, exclusive=True)
        if (output / "result.json").exists():
            return load_json(output / "result.json")
        # A is a different target function, with the same typed interface.
        options = [
            m
            for m in Mechanism
            if m.layout is mechanism.layout and m is not mechanism and not m.episodic
        ]
        anchor = options[config.seed % len(options)]
        seed_a = derived_seed("R13_CONTEXT", config.seed, "A")
        seed_b = derived_seed("R13_CONTEXT", config.seed, "B")
        a_train = MechanisticDataset(
            anchor, ArenaSplit.ANCHOR_TRAIN, seed=seed_a, examples=config.examples
        )
        a_eval = MechanisticDataset(
            anchor, ArenaSplit.ANCHOR_EVAL, seed=seed_a, examples=config.examples
        )
        a_return = MechanisticDataset(
            anchor, ArenaSplit.ADAPT_TRAIN, seed=seed_a, examples=config.examples
        )
        b_train = MechanisticDataset(
            mechanism, ArenaSplit.SEARCH_TRAIN, seed=seed_b, examples=config.examples
        )
        b_eval = MechanisticDataset(
            mechanism, ArenaSplit.LOCKED_SELECT, seed=seed_b, examples=config.examples
        )
        base = ContextClassifier(verified, config).to(device)
        pretraining = _fit(
            base,
            a_train,
            a_eval,
            config.pretrain_updates,
            config,
            device,
            output / "shared",
            "pretrain_A",
        )
        parent = module_sha256(base)
        anchor_before = _accuracy(base, a_eval, device)
        results = {}
        for branch in (TwinBranch.CANDIDATE, TwinBranch.NOOP_RESOURCE_SHAM):
            model = copy.deepcopy(base)
            model.branch = branch
            if module_sha256(model) != parent:
                raise AssertionError("parent clone mismatch")
            # Functional neutrality is verified on held-out B before any adaptation.
            tokens = b_eval.device_tensors(device)[0]
            with torch.inference_mode():
                candidate_logits = model(tokens, {})[0]
                base_logits = base(tokens, {})[0]
            if not torch.equal(candidate_logits, base_logits):
                raise AssertionError("context insertion is not functionally neutral")
            directory = output / branch.value
            acquisition = _fit(
                model,
                b_train,
                b_eval,
                config.adaptation_updates,
                config,
                device,
                directory,
                "acquire_B",
            )
            anchor_after = _accuracy(model, a_eval, device)
            frozen_b = _accuracy(model, b_eval, device)
            return_model = copy.deepcopy(model)
            recovery = _fit(
                return_model,
                a_return,
                a_eval,
                config.recovery_updates,
                config,
                device,
                directory,
                "return_A",
            )
            # A separate controlled lesion arm; it never affects the A->B->A arm.
            damaged = copy.deepcopy(model)
            mask_rng = torch.Generator().manual_seed(
                derived_seed("R13_CONTEXT", config.seed, "lesion")
            )
            with torch.no_grad():
                for parameter in damaged.head.parameters():
                    mask = torch.rand(parameter.shape, generator=mask_rng) < config.lesion_fraction
                    parameter.masked_fill_(mask.to(device), 0.0)
            after_lesion = _accuracy(damaged, a_eval, device)
            lesion_repair = _fit(
                damaged,
                a_return,
                a_eval,
                config.recovery_updates,
                config,
                device,
                directory,
                "lesion_repair_A",
            )
            results[branch.value] = {
                "acquisition": acquisition,
                "anchor_before_B": anchor_before,
                "anchor_after_B": anchor_after,
                "forgetting_A": anchor_before - anchor_after,
                "frozen_B": frozen_b,
                "return_A": recovery,
                "lesion_before": anchor_after,
                "lesion_after": after_lesion,
                "measured_lesion_damage": anchor_after - after_lesion,
                "lesion_repair": lesion_repair,
            }
        # Independent fresh host: same architecture and return budget, no prior A or B.
        fresh = ContextClassifier(verified, config).to(device)
        fresh.branch = TwinBranch.CANDIDATE
        scratch = _fit(
            fresh,
            a_return,
            a_eval,
            config.recovery_updates,
            config,
            device,
            output / "scratch",
            "return_A",
        )
        c, n = results["CANDIDATE"], results["NOOP"]
        payload = {
            "schema": "phase5-galaxy2-context-probe-v1",
            "identity": identity,
            "status": "POST_SEARCH_DIAGNOSTIC_NOT_CONFIRMATORY",
            "anchor_mechanism": anchor.value,
            "parent_checkpoint_sha256": parent,
            "optimizer_reset_at_stage_boundaries": True,
            "pretraining": pretraining,
            "branches": results,
            "scratch_A": scratch,
            "effects": {
                "retention_delta": c["anchor_after_B"] - n["anchor_after_B"],
                "B_frozen_delta": c["frozen_B"] - n["frozen_B"],
                "return_A_auc_delta": c["return_A"]["auc"] - n["return_A"]["auc"],
                "return_A_vs_scratch": c["return_A"]["auc"] - scratch["auc"],
                "lesion_damage_delta": c["measured_lesion_damage"] - n["measured_lesion_damage"],
            },
            "panels": [d.manifest() for d in (a_train, a_eval, a_return, b_train, b_eval)],
            "carrier_abi": "B,8,48 -> binary; not arbitrary cross-modal I/O",
            "galaxy2_advance_allowed": False,
        }
        save_json(output / "result.json", payload, exclusive=True)
        return payload
