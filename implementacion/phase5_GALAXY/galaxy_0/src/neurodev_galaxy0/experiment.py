"""Paired factual trials for every legal known-skill implantation."""

from __future__ import annotations

import hashlib
import itertools
import math
from dataclasses import dataclass

import torch
from neurodev_phase5sol1.arena import CapabilityDataset
from neurodev_phase5sol1.contracts import SkillKind
from neurodev_phase5sol1.genome import LearnedGenome
from neurodev_phase5sol1.phenotype import (
    FreshPhenotype,
    GenomePhenotypeOrganism,
    ImplantationPlan,
)
from torch import nn
from torch.nn import functional

from .arena import primitive_from_visible, stack_samples
from .contracts import ActionKind, Galaxy0Config, action_cost, action_skill


@dataclass(frozen=True, slots=True)
class TrialResult:
    action: ActionKind
    curve: tuple[float, ...]
    acquisition_auc: float
    endpoint_accuracy: float
    endpoint_skill: float
    utility: float
    frozen_accuracy: float
    active_parameters: int
    resident_parameters: int
    training_examples: int
    model_sha256: str
    final_gain: float

    def to_dict(self) -> dict[str, object]:
        return {
            "action": self.action.value,
            "curve": list(self.curve),
            "acquisition_auc": self.acquisition_auc,
            "endpoint_accuracy": self.endpoint_accuracy,
            "endpoint_skill": self.endpoint_skill,
            "utility": self.utility,
            "frozen_accuracy": self.frozen_accuracy,
            "active_parameters": self.active_parameters,
            "resident_parameters": self.resident_parameters,
            "training_examples": self.training_examples,
            "model_sha256": self.model_sha256,
            "final_gain": self.final_gain,
        }


def paired_batch_schedule(
    dataset: CapabilityDataset,
    *,
    updates: int,
    batch_size: int,
    seed: int,
) -> tuple[tuple[int, ...], ...]:
    if updates < 1 or batch_size < 1:
        raise ValueError("updates and batch_size must be positive")
    generator = torch.Generator().manual_seed(seed)
    schedule: list[tuple[int, ...]] = []
    pool: list[int] = []
    while len(schedule) < updates:
        if len(pool) < batch_size:
            pool.extend(torch.randperm(len(dataset), generator=generator).tolist())
        selected = tuple(pool[:batch_size])
        del pool[:batch_size]
        schedule.append(selected)
    return tuple(schedule)


def run_trial(
    action: ActionKind,
    train_dataset: CapabilityDataset,
    report_dataset: CapabilityDataset,
    frozen_dataset: CapabilityDataset,
    schedule: tuple[tuple[int, ...], ...],
    *,
    model_seed: int,
    device: torch.device,
    config: Galaxy0Config,
) -> TrialResult:
    if len(schedule) != config.updates:
        raise ValueError("schedule length must equal configured updates")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(model_seed)
        organism = GenomePhenotypeOrganism(LearnedGenome(), FreshPhenotype(2)).to(device)
    skill = action_skill(action)
    plan = ImplantationPlan() if skill is None else ImplantationPlan((skill,))
    if skill is not None:
        raw_gain = math.atanh(config.activation_gain)
        index = tuple(SkillKind).index(skill)
        with torch.no_grad():
            organism.genome.regulation[index].fill_(raw_gain)
    groups = organism.parameter_groups()
    optimizer = torch.optim.AdamW(
        [
            {"params": groups["fresh"], "lr": config.phenotype_learning_rate},
            {"params": groups["heritable"], "lr": config.genome_learning_rate},
        ],
        weight_decay=config.weight_decay,
    )

    curve = [_evaluate(organism, report_dataset, plan, device)[0]]
    examples = 0
    for update, indices in enumerate(schedule, start=1):
        batch = stack_samples(train_dataset, indices)
        target = batch["target"].to(device)
        primitive = primitive_from_visible(batch, device)
        organism.train()
        optimizer.zero_grad(set_to_none=True)
        output = organism(primitive, plan)
        loss = functional.cross_entropy(output.logits, target)
        torch.autograd.backward(loss)
        nn.utils.clip_grad_norm_(organism.parameters(), config.gradient_clip)
        optimizer.step()
        examples += int(target.numel())
        if update % config.evaluation_interval == 0:
            curve.append(_evaluate(organism, report_dataset, plan, device)[0])

    endpoint_accuracy, endpoint_skill = _evaluate(organism, report_dataset, plan, device)
    frozen_accuracy, _ = _evaluate(organism, frozen_dataset, plan, device)
    auc = normalized_auc(curve)
    cost_fraction = action_cost(action) / max(action_cost(item) for item in ActionKind)
    utility = (
        (1.0 - config.utility_auc_weight) * endpoint_accuracy
        + config.utility_auc_weight * auc
        - config.utility_cost_weight * cost_fraction
    )
    gain = 0.0
    if skill is not None:
        index = tuple(SkillKind).index(skill)
        gain = float(torch.tanh(organism.genome.regulation[index]).detach().cpu().item())
    return TrialResult(
        action=action,
        curve=tuple(curve),
        acquisition_auc=auc,
        endpoint_accuracy=endpoint_accuracy,
        endpoint_skill=endpoint_skill,
        utility=utility,
        frozen_accuracy=frozen_accuracy,
        active_parameters=_active_parameters(organism, action),
        resident_parameters=sum(parameter.numel() for parameter in organism.parameters()),
        training_examples=examples,
        model_sha256=model_sha256(organism),
        final_gain=gain,
    )


@torch.inference_mode()
def _evaluate(
    organism: GenomePhenotypeOrganism,
    dataset: CapabilityDataset,
    plan: ImplantationPlan,
    device: torch.device,
) -> tuple[float, float]:
    organism.eval()
    batch = {name: value for name, value in stack_samples(dataset, range(len(dataset))).items()}
    target = batch["target"].to(device)
    logits = organism(primitive_from_visible(batch, device), plan).logits
    accuracy = float((logits.argmax(dim=1) == target).float().mean().item())
    nll = float(functional.cross_entropy(logits, target).item())
    skill = 1.0 - nll / math.log(2.0)
    return accuracy, skill


def normalized_auc(curve: list[float] | tuple[float, ...]) -> float:
    if len(curve) < 2:
        raise ValueError("AUC requires at least two evaluation points")
    return sum((left + right) * 0.5 for left, right in itertools.pairwise(curve)) / (
        len(curve) - 1
    )


def model_sha256(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        cpu = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(cpu.dtype).encode("utf-8"))
        digest.update(str(tuple(cpu.shape)).encode("utf-8"))
        digest.update(cpu.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _active_parameters(organism: GenomePhenotypeOrganism, action: ActionKind) -> int:
    fresh = sum(parameter.numel() for parameter in organism.phenotype.parameters())
    common = (
        organism.genome.genes.numel()
        + organism.genome.prototypes.numel()
        + organism.genome.regulation.numel()
        + sum(parameter.numel() for parameter in organism.genome.gene_affine.parameters())
    )
    skill = action_skill(action)
    selected = 0
    if skill is not None:
        selected = sum(
            parameter.numel()
            for parameter in organism.genome.library.modules_by_kind[skill.value].parameters()
        )
    return fresh + common + selected
