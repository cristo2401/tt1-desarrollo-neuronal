"""Tres corridas: adquisición, inferencia congelada y reaprendizaje causal."""

from __future__ import annotations

import copy
import json
import random
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import gymnasium as gym
import numpy as np
import torch
from neurodev_phase365.data import FamilyDataset, IndexBatchStream
from numpy.typing import NDArray
from torch import Tensor

from neurodev_phase586.data import SUPERVISED_FAMILIES, load_families
from neurodev_phase586.models import (
    Condition,
    CrossFamilyOrganism,
    FamilySpec,
    initialize_organism,
    normalized_rl_score,
)


@dataclass(frozen=True, slots=True)
class CampaignConfig:
    seeds: tuple[int, ...] = tuple(range(8701, 8709))
    batch_size: int = 192
    supervised_steps: tuple[int, ...] = (96, 96, 128, 160)
    recovery_supervised_steps: tuple[int, ...] = (48, 48, 64, 80)
    rl_vector_steps: tuple[int, ...] = (500, 1200)
    recovery_rl_vector_steps: tuple[int, ...] = (300, 700)
    vector_envs: int = 8
    learning_rate: float = 7.0e-4
    weight_decay: float = 8.0e-5
    auxiliary_genome_weight: float = 0.35
    replay_batch_size: int = 128
    maximum_active_branches: int = 4
    parameter_cap: int = 2_500_000
    plateau_delta: float = 0.015
    prune_output_rms: float = 0.0005


DEFAULT_CONFIG = CampaignConfig()


RL_ENVIRONMENTS = {"cartpole": "CartPole-v1", "acrobot": "Acrobot-v1"}
FAMILY_ORDER = (*SUPERVISED_FAMILIES, *RL_ENVIRONMENTS)


def _family_specs(families: dict[str, FamilyDataset]) -> list[FamilySpec]:
    specs = [
        FamilySpec(
            name,
            families[name].input_features,
            families[name].classes,
            families[name].partitions.manifest.domain,
        )
        for name in SUPERVISED_FAMILIES
    ]
    specs.extend(
        (
            FamilySpec("cartpole", 4, 2, "reinforcement_learning"),
            FamilySpec("acrobot", 6, 3, "reinforcement_learning"),
        )
    )
    return specs


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")


def _balanced_accuracy(predictions: Tensor, targets: Tensor, classes: int) -> float:
    recalls: list[Tensor] = []
    for label in range(classes):
        mask = targets == label
        if bool(mask.any()):
            recalls.append((predictions[mask] == targets[mask]).float().mean())
    if not recalls:
        return 0.0
    return float(torch.stack(recalls).mean().cpu())


def evaluate_supervised(
    model: CrossFamilyOrganism,
    family: FamilyDataset,
    split: str,
    device: torch.device,
    *,
    batch_size: int = 512,
) -> float:
    model.eval()
    predictions: list[Tensor] = []
    targets: list[Tensor] = []
    indices = family.indices(split)
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            selected = indices[start : start + batch_size]
            observations = family.observations(selected).to(device)
            labels = family.labels(selected).to(device)
            logits, _ = model(family.name, observations)
            predictions.append(logits.argmax(dim=-1).cpu())
            targets.append(labels.cpu())
    return _balanced_accuracy(torch.cat(predictions), torch.cat(targets), family.classes)


def _auc(curve: list[dict[str, float]], maximum_step: int) -> float:
    x = np.asarray([row["step"] / maximum_step for row in curve], dtype=np.float64)
    y = np.asarray([row["score"] for row in curve], dtype=np.float64)
    return float(np.trapezoid(y, x))


def _maybe_grow(
    model: CrossFamilyOrganism,
    optimizer: torch.optim.Optimizer,
    previous_score: float,
    score: float,
    config: CampaignConfig,
    family: str,
    step: int,
) -> dict[str, Any] | None:
    delta = score - previous_score
    if delta >= config.plateau_delta:
        return None
    if model.active_branches >= config.maximum_active_branches:
        return None
    branch = model.add_branch().to(next(model.parameters()).device)
    if model.active_parameters > config.parameter_cap:
        model.branch_active[-1] = False
        return None
    optimizer.add_param_group({"params": list(branch.parameters())})
    return {
        "action": "GROW_SHARED_RESIDUAL",
        "family": family,
        "step": step,
        "delta": delta,
        "active_branches": model.active_branches,
        "active_parameters": model.active_parameters,
    }


def _train_supervised(
    model: CrossFamilyOrganism,
    family: FamilyDataset,
    steps: int,
    seed: int,
    optimizer: torch.optim.Optimizer,
    config: CampaignConfig,
    device: torch.device,
    *,
    checkpoint_split: str,
    enable_homeostasis: bool,
) -> dict[str, Any]:
    stream = IndexBatchStream(family.indices("train"), config.batch_size, seed)
    checkpoints = {0, steps // 4, steps // 2, 3 * steps // 4, steps}
    initial = evaluate_supervised(model, family, checkpoint_split, device)
    curve: list[dict[str, float]] = [{"step": 0.0, "score": initial}]
    homeostasis: list[dict[str, Any]] = []
    previous_checkpoint = initial
    weights = family.partitions.class_weights.to(device)
    for step in range(1, steps + 1):
        model.train()
        selected = stream.next_indices()
        observations = family.observations(selected).to(device)
        targets = family.labels(selected).to(device)
        logits, gene_logits = model(family.name, observations)
        loss = torch.nn.functional.cross_entropy(logits.float(), targets, weight=weights)
        if gene_logits is not None and model.condition is not Condition.FROZEN_INHERITED:
            loss = loss + config.auxiliary_genome_weight * torch.nn.functional.cross_entropy(
                gene_logits.float(), targets, weight=weights
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        optimizer.step()
        if step in checkpoints:
            score = evaluate_supervised(model, family, checkpoint_split, device)
            curve.append({"step": float(step), "score": score})
            if enable_homeostasis and step >= steps // 2:
                event = _maybe_grow(
                    model,
                    optimizer,
                    previous_checkpoint,
                    score,
                    config,
                    family.name,
                    step,
                )
                if event is not None:
                    homeostasis.append(event)
            previous_checkpoint = score
    if enable_homeostasis:
        pruned = model.prune_redundant(config.prune_output_rms)
        if pruned:
            homeostasis.append(
                {
                    "action": "PRUNE_REDUNDANT",
                    "family": family.name,
                    "step": steps,
                    "indices": pruned,
                    "active_branches": model.active_branches,
                }
            )
    return {
        "family": family.name,
        "domain": family.partitions.manifest.domain,
        "curve": curve,
        "auc": _auc(curve, steps),
        "initial": initial,
        "final": curve[-1]["score"],
        "homeostasis": homeostasis,
    }


class ReplayBuffer:
    def __init__(self, observation_dimension: int, capacity: int, seed: int) -> None:
        self.observations = np.zeros((capacity, observation_dimension), dtype=np.float32)
        self.next_observations = np.zeros_like(self.observations)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.capacity = capacity
        self.position = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_observations: np.ndarray,
        done: np.ndarray,
    ) -> None:
        for index in range(len(observations)):
            slot = self.position
            self.observations[slot] = observations[index]
            self.actions[slot] = actions[index]
            self.rewards[slot] = rewards[index]
            self.next_observations[slot] = next_observations[index]
            self.done[slot] = done[index]
            self.position = (self.position + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> tuple[Tensor, ...]:
        indices = self.rng.integers(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.observations[indices]).to(device),
            torch.from_numpy(self.actions[indices]).to(device),
            torch.from_numpy(self.rewards[indices]).to(device),
            torch.from_numpy(self.next_observations[indices]).to(device),
            torch.from_numpy(self.done[indices]).to(device),
        )


def _evaluate_rl(
    model: CrossFamilyOrganism,
    family: str,
    seed: int,
    device: torch.device,
    episodes: int,
) -> tuple[float, float]:
    environment = gym.make(RL_ENVIRONMENTS[family])
    returns: list[float] = []
    model.eval()
    with torch.inference_mode():
        for episode in range(episodes):
            observation, _ = environment.reset(seed=seed + episode)
            terminated = truncated = False
            total = 0.0
            while not (terminated or truncated):
                values = torch.as_tensor(observation, dtype=torch.float32, device=device)[None]
                logits, _ = model(family, values)
                action = int(logits.argmax(dim=-1).item())
                observation, reward, terminated, truncated, _ = environment.step(action)
                total += float(reward)
            returns.append(total)
    environment.close()  # type: ignore[no-untyped-call]
    mean_return = statistics.mean(returns)
    return mean_return, normalized_rl_score(family, mean_return)


def _make_vector_environment(family: str, count: int) -> gym.vector.SyncVectorEnv:
    env_name = RL_ENVIRONMENTS[family]
    return gym.vector.SyncVectorEnv(
        [lambda name=env_name: gym.make(name) for _ in range(count)]  # type: ignore[misc]
    )


def _train_rl(
    model: CrossFamilyOrganism,
    family: str,
    vector_steps: int,
    seed: int,
    optimizer: torch.optim.Optimizer,
    config: CampaignConfig,
    device: torch.device,
    *,
    enable_homeostasis: bool,
) -> dict[str, Any]:
    environment = _make_vector_environment(family, config.vector_envs)
    reset_output: tuple[Any, Any] = environment.reset(
        seed=[seed + index for index in range(config.vector_envs)]
    )
    observations: NDArray[np.float32] = np.asarray(reset_output[0], dtype=np.float32)
    buffer = ReplayBuffer(observations.shape[1], 80_000, seed)
    target = copy.deepcopy(model).to(device).eval()
    checkpoints = {0, vector_steps // 4, vector_steps // 2, 3 * vector_steps // 4, vector_steps}
    raw, initial = _evaluate_rl(model, family, seed + 100_000, device, 6)
    curve: list[dict[str, float]] = [{"step": 0.0, "score": initial, "mean_return": raw}]
    homeostasis: list[dict[str, Any]] = []
    previous_checkpoint = initial
    rng = np.random.default_rng(seed + 17)
    for step in range(1, vector_steps + 1):
        epsilon = max(0.05, 1.0 - step / max(1.0, vector_steps * 0.75))
        with torch.inference_mode():
            values, _ = model(
                family, torch.as_tensor(observations, dtype=torch.float32, device=device)
            )
            greedy = values.argmax(dim=-1).cpu().numpy()
        random_actions = rng.integers(0, model.family_specs[family].outputs, config.vector_envs)
        actions = np.where(rng.random(config.vector_envs) < epsilon, random_actions, greedy)
        transition: tuple[Any, Any, Any, Any, Any] = environment.step(actions)
        next_observations: NDArray[np.float32] = np.asarray(transition[0], dtype=np.float32)
        rewards: NDArray[np.float32] = np.asarray(transition[1], dtype=np.float32)
        terminated: NDArray[np.bool_] = np.asarray(transition[2], dtype=np.bool_)
        truncated: NDArray[np.bool_] = np.asarray(transition[3], dtype=np.bool_)
        done = np.logical_or(terminated, truncated).astype(np.float32)
        buffer.add(observations, actions, rewards, next_observations, done)
        observations = next_observations
        if buffer.size >= max(256, config.replay_batch_size):
            model.train()
            obs, acts, rews, nxt, terminal = buffer.sample(config.replay_batch_size, device)
            q_values, gene_q = model(family, obs)
            selected_q = q_values.gather(1, acts[:, None]).squeeze(1)
            # no_grad creates an ordinary detached target; inference tensors cannot
            # participate in SmoothL1's saved backward state.
            with torch.no_grad():
                next_values, _ = target(family, nxt)
                td_target = rews + 0.99 * (1.0 - terminal) * next_values.max(dim=1).values
            loss = torch.nn.functional.smooth_l1_loss(selected_q, td_target)
            if gene_q is not None and model.condition is not Condition.FROZEN_INHERITED:
                gene_selected = gene_q.gather(1, acts[:, None]).squeeze(1)
                loss = loss + config.auxiliary_genome_weight * torch.nn.functional.smooth_l1_loss(
                    gene_selected, td_target
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        if step % 100 == 0:
            target = copy.deepcopy(model).to(device).eval()
        if step in checkpoints:
            raw, score = _evaluate_rl(model, family, seed + 100_000, device, 6)
            curve.append({"step": float(step), "score": score, "mean_return": raw})
            if enable_homeostasis and step >= vector_steps // 2:
                event = _maybe_grow(
                    model,
                    optimizer,
                    previous_checkpoint,
                    score,
                    config,
                    family,
                    step,
                )
                if event is not None:
                    homeostasis.append(event)
                    target = copy.deepcopy(model).to(device).eval()
            previous_checkpoint = score
    environment.close()
    if enable_homeostasis:
        pruned = model.prune_redundant(config.prune_output_rms)
        if pruned:
            homeostasis.append(
                {
                    "action": "PRUNE_REDUNDANT",
                    "family": family,
                    "step": vector_steps,
                    "indices": pruned,
                    "active_branches": model.active_branches,
                }
            )
    return {
        "family": family,
        "domain": "reinforcement_learning",
        "curve": curve,
        "auc": _auc(curve, vector_steps),
        "initial": initial,
        "final": curve[-1]["score"],
        "final_mean_return": curve[-1]["mean_return"],
        "homeostasis": homeostasis,
    }


def _new_optimizer(model: CrossFamilyOrganism, config: CampaignConfig) -> torch.optim.Optimizer:
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    return torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=config.weight_decay)


def _run_sequence(
    model: CrossFamilyOrganism,
    families: dict[str, FamilyDataset],
    seed: int,
    config: CampaignConfig,
    device: torch.device,
    *,
    recovery: bool,
) -> list[dict[str, Any]]:
    optimizer = _new_optimizer(model, config)
    supervised_steps = config.recovery_supervised_steps if recovery else config.supervised_steps
    rl_steps = config.recovery_rl_vector_steps if recovery else config.rl_vector_steps
    results: list[dict[str, Any]] = []
    for index, family_name in enumerate(SUPERVISED_FAMILIES):
        results.append(
            _train_supervised(
                model,
                families[family_name],
                supervised_steps[index],
                seed + index * 10_000,
                optimizer,
                config,
                device,
                checkpoint_split="development",
                enable_homeostasis=not recovery,
            )
        )
    for index, family_name in enumerate(RL_ENVIRONMENTS):
        results.append(
            _train_rl(
                model,
                family_name,
                rl_steps[index],
                seed + (index + 4) * 10_000,
                optimizer,
                config,
                device,
                enable_homeostasis=not recovery,
            )
        )
    return results


def _frozen_inference(
    model: CrossFamilyOrganism,
    families: dict[str, FamilyDataset],
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    before = model.state_hash()
    scores: dict[str, float] = {
        family: evaluate_supervised(model, families[family], "validation", device)
        for family in SUPERVISED_FAMILIES
    }
    returns: dict[str, float] = {}
    for index, family in enumerate(RL_ENVIRONMENTS):
        mean_return, score = _evaluate_rl(model, family, seed + 700_000 + index * 1000, device, 12)
        scores[family] = score
        returns[family] = mean_return
    after = model.state_hash()
    return {
        "scores": scores,
        "raw_rl_returns": returns,
        "weights_unchanged": before == after,
    }


def run_lifetime(
    *,
    seed: int,
    condition: Condition,
    source_checkpoint: Path,
    data_root: Path,
    output_path: Path,
    device: torch.device,
    config: CampaignConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    _seed_everything(seed)
    families = load_families(data_root)
    model = initialize_organism(_family_specs(families), condition, source_checkpoint, seed, device)
    started = time.perf_counter()
    pass_1 = _run_sequence(model, families, seed, config, device, recovery=False)
    pass_2 = _frozen_inference(model, families, seed, device)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = output_path.with_suffix(".pt")
    torch.save(
        {
            "schema": "phase5.86-checkpoint-v1",
            "seed": seed,
            "condition": condition.value,
            "model_state_dict": model.state_dict(),
            "branch_active": model.branch_active,
            "families": [asdict(item) for item in model.family_specs.values()],
        },
        checkpoint,
    )
    target_auc = statistics.mean(row["auc"] for row in pass_1[2:])
    source_retention = statistics.mean(pass_2["scores"][family] for family in ("text20", "har"))
    result: dict[str, Any] = {
        "schema": "phase5.86-lifetime-v1",
        "seed": seed,
        "condition": condition.value,
        "source_checkpoint": str(source_checkpoint),
        "pass_1_acquisition": pass_1,
        "pass_2_frozen_inference": pass_2,
        "summary": {
            "source_acquisition_auc": statistics.mean(row["auc"] for row in pass_1[:2]),
            "held_out_adaptation_auc": target_auc,
            "frozen_source_retention": source_retention,
            "frozen_all_score": statistics.mean(pass_2["scores"].values()),
        },
        "architecture": model.architecture(),
        "wall_seconds": time.perf_counter() - started,
        "official_test_loaded": False,
        "controller_updates": 0,
        "checkpoint": str(checkpoint),
    }
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _load_final_genome(
    checkpoint: Path,
    families: dict[str, FamilyDataset],
    seed: int,
    source_checkpoint: Path,
    device: torch.device,
) -> tuple[CrossFamilyOrganism, CrossFamilyOrganism]:
    payload = cast(dict[str, Any], torch.load(checkpoint, map_location="cpu", weights_only=True))
    inherited = initialize_organism(
        _family_specs(families),
        Condition.FULL_INHERITED_DUAL,
        source_checkpoint,
        seed,
        device,
    )
    reset = initialize_organism(
        _family_specs(families),
        Condition.GENOME_RESET_DUAL,
        source_checkpoint,
        seed,
        device,
    )
    if inherited.genome is None or reset.genome is None:
        raise RuntimeError("recovery requires genomes")
    final_state = cast(dict[str, Tensor], payload["model_state_dict"])
    gene_state = {
        name.removeprefix("genome."): value
        for name, value in final_state.items()
        if name.startswith("genome.")
    }
    inherited.genome.load_state_dict(gene_state)
    # Both bodies were initialized with the same seed; only the genome differs.
    for name, parameter in inherited.named_parameters():
        if not name.startswith("genome."):
            parameter.data.copy_(dict(reset.named_parameters())[name].data)
    return inherited, reset


def run_recovery(
    *,
    seed: int,
    lifetime_checkpoint: Path,
    source_checkpoint: Path,
    data_root: Path,
    output_path: Path,
    device: torch.device,
    config: CampaignConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    _seed_everything(seed + 900_000)
    families = load_families(data_root)
    inherited, reset = _load_final_genome(
        lifetime_checkpoint,
        families,
        seed + 900_000,
        source_checkpoint,
        device,
    )
    inherited_rows = _run_sequence(
        inherited, families, seed + 900_000, config, device, recovery=True
    )
    reset_rows = _run_sequence(reset, families, seed + 900_000, config, device, recovery=True)
    effects = {
        inherited_row["family"]: inherited_row["auc"] - reset_row["auc"]
        for inherited_row, reset_row in zip(inherited_rows, reset_rows, strict=True)
    }
    result: dict[str, Any] = {
        "schema": "phase5.86-recovery-v1",
        "seed": seed,
        "conditions": {
            "FRESH_BODY_INHERITED_GENOME": inherited_rows,
            "FRESH_BODY_RESET_GENOME": reset_rows,
        },
        "paired_auc_effects": effects,
        "mean_paired_auc_effect": statistics.mean(effects.values()),
        "official_test_loaded": False,
        "controller_updates": 0,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def source_seed(seed: int) -> int:
    return 8601 + (seed - 8701)


def run_campaign_subset(
    *,
    seeds: tuple[int, ...],
    source_root: Path,
    data_root: Path,
    output_root: Path,
    device: torch.device,
) -> dict[str, Any]:
    completed = 0
    for seed in seeds:
        source = source_root / f"{source_seed(seed)}_DUAL.pt"
        for condition in Condition:
            output = output_root / "lifetimes" / f"{seed}_{condition.value}.json"
            if not (output.exists() and output.with_suffix(".pt").exists()):
                run_lifetime(
                    seed=seed,
                    condition=condition,
                    source_checkpoint=source,
                    data_root=data_root,
                    output_path=output,
                    device=device,
                )
            completed += 1
    return {"status": "SUBSET_COMPLETE", "lifetimes": completed, "seeds": seeds}


def run_recovery_subset(
    *,
    seeds: tuple[int, ...],
    source_root: Path,
    data_root: Path,
    output_root: Path,
    device: torch.device,
) -> dict[str, Any]:
    completed = 0
    for seed in seeds:
        output = output_root / "recovery" / f"{seed}_INHERITED_VS_RESET.json"
        if not output.exists():
            run_recovery(
                seed=seed,
                lifetime_checkpoint=output_root
                / "lifetimes"
                / f"{seed}_{Condition.FULL_INHERITED_DUAL.value}.pt",
                source_checkpoint=source_root / f"{source_seed(seed)}_DUAL.pt",
                data_root=data_root,
                output_path=output,
                device=device,
            )
        completed += 1
    return {"status": "RECOVERY_SUBSET_COMPLETE", "recoveries": completed}
