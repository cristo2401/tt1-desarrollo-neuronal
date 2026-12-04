"""DQN estructural pareado para CartPole y Acrobot."""

from __future__ import annotations

import os
import platform
import socket
import time
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

import gymnasium as gym
import numpy as np
import torch
from neurodev.core.ids import new_run_id
from neurodev.core.specs import SeedSpec
from neurodev.observability.hashing import canonical_sha256
from neurodev.training.reproducibility import configure_reproducibility
from neurodev_phase2.development.engine import StructuralEngine, StructuralSafetyKernel
from neurodev_phase2.development.events import JsonlStructuralEvents
from neurodev_phase2.development.identity import initial_snapshot
from neurodev_phase2.development.transaction import OrganismState
from neurodev_phase2.models.dynamic_mlp import DynamicMLP
from neurodev_phase3.resources.vram import VRAMContract
from omegaconf import OmegaConf
from torch import Tensor, nn

from neurodev_phase35.control.capacity_controller import (
    CapacityController,
    CapacityControllerConfig,
)
from neurodev_phase35.control.plans import PairedControlPlan
from neurodev_phase35.experiments.checkpoint import save_checkpoint
from neurodev_phase35.experiments.runner import (
    CONDITIONS,
    JsonlSink,
    _execute_growth,
    _file_sha256,
    _gpu_metadata,
    _representation_participation,
    _source_tree_hash,
    _verify_checkpoint_restore,
    _write_json,
)
from neurodev_phase35.models.anatomy import (
    ArchitectureSpec,
    build_model,
    model_spec,
    training_macs,
)


@dataclass(frozen=True, slots=True)
class PolicyEvaluation:
    mean_return: float
    return_std: float
    score: float
    success_rate: float
    episodes: int


class ReplayBuffer:
    def __init__(self, capacity: int, observation_features: int) -> None:
        self.capacity = capacity
        self.observations = np.empty((capacity, observation_features), dtype=np.float32)
        self.next_observations = np.empty((capacity, observation_features), dtype=np.float32)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.terminal = np.empty(capacity, dtype=np.float32)
        self.position = 0
        self.size = 0

    def add(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        terminal: bool,
    ) -> None:
        self.observations[self.position] = observation
        self.next_observations[self.position] = next_observation
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.terminal[self.position] = float(terminal)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int, rng: np.random.Generator, device: torch.device
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        indices = rng.integers(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.observations[indices]).to(device),
            torch.from_numpy(self.actions[indices]).to(device),
            torch.from_numpy(self.rewards[indices]).to(device),
            torch.from_numpy(self.next_observations[indices]).to(device),
            torch.from_numpy(self.terminal[indices]).to(device),
        )

    def diagnostic_observations(self, requested: int, device: torch.device) -> Tensor:
        count = min(requested, self.size)
        return torch.from_numpy(self.observations[:count]).to(device)


def validate_rl_config(config: dict[str, Any]) -> None:
    if str(config.get("schema_version")) != "3.5.1":
        raise ValueError("RL capacity suite requires schema 3.5.1")
    if config.get("suite") != "RL_CAPACITY":
        raise ValueError("suite must be RL_CAPACITY")
    if config.get("condition") not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    if config.get("scenario") not in {"cartpole", "acrobot"}:
        raise ValueError("RL scenario must be cartpole or acrobot")
    if not bool(config["runtime"]["training_enabled"]):
        raise PermissionError("training requires runtime.training_enabled=true")
    widths = tuple(int(item) for item in config["model"]["width_ladder"])
    if tuple(sorted(set(widths))) != widths:
        raise ValueError("width ladder must be strictly increasing")
    if int(config["model"]["initial_width"]) != widths[0]:
        raise ValueError("initial width must start width ladder")
    diagnostic = int(config["training"]["diagnostic_interval"])
    if int(config["controller"]["cooldown_steps"]) % diagnostic:
        raise ValueError("RL cooldown must align with diagnostics")


def execute_rl_experiment(
    config: dict[str, Any],
    project_dir: Path,
    *,
    control_plan_path: Path | None = None,
) -> Path:
    validate_rl_config(config)
    condition = str(config["condition"])
    seed = int(config["runtime"]["seed"])
    device = torch.device(str(config["runtime"]["device"]))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    plan = PairedControlPlan.load(control_plan_path) if control_plan_path else None
    if condition in {"STATIC_FINAL", "STATIC_COMPUTE", "YOKED_COMPUTE"} and plan is None:
        raise ValueError(f"{condition} requires a paired adaptive control plan")
    if plan is not None and plan.seed != seed:
        raise ValueError("control plan seed differs from run seed")
    configure_reproducibility(
        SeedSpec(seed, seed + 1, seed + 2, seed + 3, seed + 4),
        deterministic=bool(config["runtime"]["deterministic"]),
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    env_id = str(config["environment"]["id"])
    env = gym.make(env_id)
    observation, _ = env.reset(seed=seed)
    env.action_space.seed(seed + 1)
    observation = np.asarray(observation, dtype=np.float32)
    initial_spec = _condition_initial_spec(config, condition, plan)
    online = build_model(initial_spec).to(device)
    target = build_model(initial_spec).to(device)
    target.load_state_dict(online.state_dict())
    target.eval()
    optimizer = torch.optim.AdamW(
        online.parameters(),
        lr=float(config["optimizer"]["learning_rate"]),
        weight_decay=float(config["optimizer"]["weight_decay"]),
    )
    run_id = str(new_run_id())
    run_dir = _resolve(project_dir, str(config["logging"]["runs_dir"])) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "architectures").mkdir()
    (run_dir / "resolved_config.yaml").write_text(
        OmegaConf.to_yaml(OmegaConf.create(config), resolve=True), encoding="utf-8"
    )
    events = JsonlSink(run_dir / "events.jsonl")
    traces = JsonlSink(run_dir / "training_trace.jsonl")
    engine = StructuralEngine(
        OrganismState(online, optimizer, initial_snapshot(online, ("hidden",))),
        safety=StructuralSafetyKernel(
            hard_parameter_cap=int(config["model"]["hard_parameter_cap"]),
            float32_tolerance=float(config["model"]["shadow_absolute_tolerance"]),
            float32_relative_tolerance=float(config["model"]["shadow_relative_tolerance"]),
            max_loss_shock=float(config["model"]["shadow_max_loss_shock"]),
        ),
        events=JsonlStructuralEvents(run_dir / "structural_events.jsonl", run_id),
        history_dir=run_dir / "architectures",
    )
    controller = _build_controller(config)
    contract = VRAMContract(**cast(dict[str, Any], config["resources"]))
    buffer = ReplayBuffer(
        int(config["training"]["replay_capacity"]), initial_spec.input_features
    )
    action_rng = np.random.default_rng(seed + 10)
    replay_rng = np.random.default_rng(seed + 11)
    _fill_replay(
        env,
        buffer,
        observation,
        int(config["training"]["replay_warmup"]),
        action_rng,
    )
    observation, _ = env.reset(seed=seed + 20)
    observation = np.asarray(observation, dtype=np.float32)
    schedule = {item.step: item for item in plan.yoked_schedule} if plan else {}
    manifest = {
        "schema_version": "3.5.1",
        "run_id": run_id,
        "experiment_id": config["experiment_id"],
        "config_hash": canonical_sha256(config),
        "suite": config["suite"],
        "scenario": config["scenario"],
        "domain": "reinforcement_learning",
        "environment": env_id,
        "gymnasium": gym.__version__,
        "condition": condition,
        "seed": seed,
        "device": str(device),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "mamba_environment": os.environ.get("CONDA_DEFAULT_ENV"),
        "source_tree_sha256": _source_tree_hash(project_dir),
        "protocol_sha256": _file_sha256(project_dir / "docs" / "MULTIDOMAIN_PROTOCOL.md"),
        "gpu": _gpu_metadata(device),
        "control_plan": str(control_plan_path.resolve()) if control_plan_path else None,
        "paired_adaptive_run_id": plan.adaptive_run_id if plan else None,
        "sealed_test_accessed": False,
        "development_seed_base": int(config["evaluation"]["development_seed_base"]),
        "validation_seed_base": int(config["evaluation"]["validation_seed_base"]),
        "test_seed_base_hash": canonical_sha256(
            {"base": int(config["evaluation"]["sealed_test_seed_base"])}
        ),
        "architecture_initial": initial_spec.to_dict(),
        "vram_contract": contract.to_dict(),
    }
    _write_json(run_dir / "manifest.json", manifest)
    events.write({"event": "RUN_STARTED", **manifest})

    total_steps = int(config["training"]["steps"])
    batch_size = int(config["training"]["batch_size"])
    diagnostic_interval = int(config["training"]["diagnostic_interval"])
    report_interval = int(config["training"]["report_interval"])
    target_sync_interval = int(config["training"]["target_sync_interval"])
    console_interval = int(config["training"]["console_interval"])
    gamma = float(config["training"]["gamma"])
    growth_events: list[dict[str, Any]] = []
    trajectory: list[dict[str, Any]] = []
    training_macs_total = 0
    parameter_steps_total = 0
    rollbacks = 0
    resource_rejections = 0
    mutation_latency_ms: list[float] = []
    td_loss_ema = 0.0
    episode_score_ema = 0.0
    ema_initialized = False
    episode_return = 0.0
    completed_returns: list[float] = []

    development = _evaluate_policy(
        config, cast(DynamicMLP, engine.state.model), "development", device
    )
    validation = _evaluate_policy(
        config, cast(DynamicMLP, engine.state.model), "validation", device
    )
    trajectory.append(_report_row(0, development, validation, initial_spec, 0, 0))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()

    for step in range(1, total_steps + 1):
        current = cast(DynamicMLP, engine.state.model)
        epsilon = _epsilon(config, step)
        if float(action_rng.random()) < epsilon:
            action = int(env.action_space.sample())
        else:
            with torch.inference_mode():
                action = int(
                    current(torch.from_numpy(observation).to(device).unsqueeze(0))
                    .argmax(dim=1)
                    .item()
                )
        next_observation, reward, terminated, truncated, _ = env.step(action)
        next_array = np.asarray(next_observation, dtype=np.float32)
        terminal = bool(terminated or truncated)
        buffer.add(observation, action, float(reward), next_array, terminal)
        observation = next_array
        episode_return += float(reward)
        if terminal:
            completed_returns.append(episode_return)
            episode_score = _return_score(config, episode_return)
            episode_score_ema = (
                episode_score
                if not ema_initialized
                else 0.95 * episode_score_ema + 0.05 * episode_score
            )
            episode_return = 0.0
            observation, _ = env.reset()
            observation = np.asarray(observation, dtype=np.float32)

        observations, actions, rewards, next_observations, terminals = buffer.sample(
            batch_size, replay_rng, device
        )
        current_optimizer = engine.state.optimizer
        spec_before = model_spec(current)
        current_optimizer.zero_grad(set_to_none=True)
        chosen_q = current(observations).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            next_actions = current(next_observations).argmax(dim=1)
            target_q = target(next_observations).gather(1, next_actions[:, None]).squeeze(1)
            expected_q = rewards + gamma * (1.0 - terminals) * target_q
        loss = nn.functional.smooth_l1_loss(chosen_q, expected_q)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite TD loss at step {step}")
        loss.backward()  # type: ignore[no-untyped-call]
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            current.parameters(), float(config["optimizer"]["gradient_clip_norm"])
        )
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError(f"non-finite gradient at step {step}")
        current_optimizer.step()
        engine.state.global_step = step
        td_loss = float(loss.detach().item())
        td_loss_ema = td_loss if not ema_initialized else 0.97 * td_loss_ema + 0.03 * td_loss
        ema_initialized = True
        training_macs_total += training_macs(spec_before, batch_size)
        parameter_steps_total += spec_before.parameters

        if step % target_sync_interval == 0:
            target.load_state_dict(current.state_dict())

        if condition == "YOKED_COMPUTE" and step in schedule:
            scheduled = schedule[step]
            probe_x = buffer.diagnostic_observations(
                int(config["evaluation"]["representation_probe_size"]), device
            )
            probe_y = _shadow_actions(current, probe_x)
            outcome = _execute_growth(
                engine,
                scheduled.action,
                scheduled.target_spec,
                step,
                probe_x,
                probe_y,
                contract,
                run_id,
            )
            rollbacks += int(not outcome["committed"])
            resource_rejections += int(outcome["resource_rejected"])
            mutation_latency_ms.append(float(outcome["latency_ms"]))
            event = {
                "step": step,
                "source": "YOKED_COMPUTE",
                "action": scheduled.action,
                "reason_codes": ["YOKED_COMPUTE_MATCHED_SCHEDULE"],
                "target_spec": scheduled.target_spec.to_dict(),
                **outcome,
            }
            growth_events.append(event)
            events.write({"event": "GROWTH_OUTCOME", **event})
            if outcome["committed"]:
                target = _synchronized_target(cast(DynamicMLP, engine.state.model), device)

        if condition == "ADAPTIVE" and step % diagnostic_interval == 0:
            development = _evaluate_policy(
                config, cast(DynamicMLP, engine.state.model), "development", device
            )
            probe_x = buffer.diagnostic_observations(
                int(config["evaluation"]["representation_probe_size"]), device
            )
            probe_y = _shadow_actions(cast(DynamicMLP, engine.state.model), probe_x)
            rank, rank_fraction = _representation_participation(
                cast(DynamicMLP, engine.state.model), probe_x
            )
            decision = controller.diagnose_and_decide(
                step=step,
                train_loss_ema=td_loss_ema,
                train_accuracy_ema=episode_score_ema,
                development_loss=1.0 - development.score,
                development_accuracy=development.score,
                representation_rank=rank,
                rank_fraction=rank_fraction,
                current_spec=model_spec(cast(DynamicMLP, engine.state.model)),
            )
            events.write({"event": "CAPACITY_DIAGNOSTIC", **decision.to_dict()})
            if decision.action != "NOOP" and decision.target_spec is not None:
                outcome = _execute_growth(
                    engine,
                    decision.action,
                    decision.target_spec,
                    step,
                    probe_x,
                    probe_y,
                    contract,
                    run_id,
                )
                rollbacks += int(not outcome["committed"])
                resource_rejections += int(outcome["resource_rejected"])
                mutation_latency_ms.append(float(outcome["latency_ms"]))
                if outcome["committed"]:
                    controller.record_growth(step, 1.0 - development.score)
                    target = _synchronized_target(cast(DynamicMLP, engine.state.model), device)
                else:
                    controller.record_rejection(step)
                event = {
                    "step": step,
                    "source": "ADAPTIVE_DIAGNOSTIC",
                    "action": decision.action,
                    "reason_codes": list(decision.reason_codes),
                    "diagnostic": decision.diagnostic.to_dict(),
                    "target_spec": decision.target_spec.to_dict(),
                    **outcome,
                }
                growth_events.append(event)
                events.write({"event": "GROWTH_OUTCOME", **event})

        if step % report_interval == 0 or step == total_steps:
            development = _evaluate_policy(
                config, cast(DynamicMLP, engine.state.model), "development", device
            )
            validation = _evaluate_policy(
                config, cast(DynamicMLP, engine.state.model), "validation", device
            )
            row = _report_row(
                step,
                development,
                validation,
                model_spec(cast(DynamicMLP, engine.state.model)),
                training_macs_total,
                parameter_steps_total,
            )
            trajectory.append(row)
            traces.write(row)
        if step % console_interval == 0:
            spec = model_spec(cast(DynamicMLP, engine.state.model))
            print(
                f"[{config['scenario']}/{condition} seed={seed}] step={step}/{total_steps} "
                f"td={td_loss_ema:.3f} episode_score={episode_score_ema:.3f} "
                f"width={spec.width} blocks={spec.residual_blocks}",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_seconds = time.perf_counter() - started
    env.close()  # type: ignore[no-untyped-call]
    final_model = cast(DynamicMLP, engine.state.model)
    final_spec = model_spec(final_model)
    development = _evaluate_policy(config, final_model, "development", device)
    validation = _evaluate_policy(config, final_model, "validation", device)
    vram = contract.snapshot(device)
    probe_x = buffer.diagnostic_observations(
        int(config["evaluation"]["representation_probe_size"]), device
    )
    summary = {
        "schema_version": "3.5.1",
        "status": "COMPLETED",
        "run_id": run_id,
        "suite": config["suite"],
        "scenario": config["scenario"],
        "domain": "reinforcement_learning",
        "condition": condition,
        "seed": seed,
        "global_steps": total_steps,
        "optimizer_steps": total_steps,
        "environment_steps": total_steps + int(config["training"]["replay_warmup"]),
        "batch_size": batch_size,
        "wall_seconds": wall_seconds,
        "gpu_seconds": wall_seconds if device.type == "cuda" else 0.0,
        "architecture_initial": initial_spec.to_dict(),
        "architecture_final": final_spec.to_dict(),
        "parameters_initial": initial_spec.parameters,
        "parameters_final": final_spec.parameters,
        "parameters_peak": max(
            [initial_spec.parameters]
            + [int(item["target_spec"]["parameters"]) for item in growth_events]
        ),
        "parameter_steps_total": parameter_steps_total,
        "mean_parameters_per_step": parameter_steps_total / total_steps,
        "training_macs_total": training_macs_total,
        "primary_metric": "normalized_return",
        "development_metric": development.score,
        "validation_metric": validation.score,
        "validation_return": validation.mean_return,
        "validation_return_std": validation.return_std,
        "validation_success_rate": validation.success_rate,
        "best_validation_metric": max(float(item["validation_metric"]) for item in trajectory),
        "validation_auc": _metric_auc(trajectory, total_steps),
        "growth_events": growth_events,
        "growth_credits": controller.growth_credits,
        "growth_count": sum(bool(item["committed"]) for item in growth_events),
        "first_growth_step": next(
            (int(item["step"]) for item in growth_events if item["committed"]), None
        ),
        "rollbacks": rollbacks,
        "resource_rejections": resource_rejections,
        "nonfinite_events": 0,
        "completed_training_episodes": len(completed_returns),
        "mutation_latency_ms_mean": (
            sum(mutation_latency_ms) / len(mutation_latency_ms) if mutation_latency_ms else 0.0
        ),
        "vram": vram.to_dict(),
        "vram_peak_gib": vram.peak_allocated_bytes / 1024**3,
        "report_trajectory": trajectory,
        "sealed_test_accessed": False,
        "checkpoint_restore_verified": False,
    }
    save_checkpoint(
        run_dir / "final.pt",
        organism=engine.state,
        controller=controller,
        stream_state={
            "replay_position": buffer.position,
            "replay_size": buffer.size,
            "action_rng_state": action_rng.bit_generator.state,
            "replay_rng_state": replay_rng.bit_generator.state,
        },
        config=config,
        growth_events=growth_events,
        counters={
            "training_macs_total": training_macs_total,
            "parameter_steps_total": parameter_steps_total,
            "td_loss_ema": td_loss_ema,
            "episode_score_ema": episode_score_ema,
        },
    )
    summary["checkpoint_restore_verified"] = _verify_checkpoint_restore(
        run_dir / "final.pt", final_model, probe_x
    )
    _write_json(run_dir / "summary.json", summary)
    events.write({"event": "RUN_COMPLETED", **summary})
    return run_dir


def evaluate_policy_on_seeds(
    model: DynamicMLP,
    env_id: str,
    seeds: tuple[int, ...],
    device: torch.device,
    *,
    score_min_return: float,
    score_max_return: float,
    success_return: float,
) -> PolicyEvaluation:
    training = model.training
    model.eval()
    returns: list[float] = []
    environment = gym.make(env_id)
    with torch.inference_mode():
        for seed in seeds:
            observation, _ = environment.reset(seed=seed)
            total = 0.0
            terminated = truncated = False
            while not (terminated or truncated):
                tensor = torch.as_tensor(
                    observation, dtype=torch.float32, device=device
                ).unsqueeze(0)
                action = int(model(tensor).argmax(dim=1).item())
                observation, reward, terminated, truncated, _ = environment.step(action)
                total += float(reward)
            returns.append(total)
    environment.close()  # type: ignore[no-untyped-call]
    model.train(training)
    values = np.asarray(returns, dtype=np.float64)
    mean_return = float(values.mean())
    score = _scale_return(mean_return, score_min_return, score_max_return)
    success_rate = float((values >= success_return).mean())
    return PolicyEvaluation(mean_return, float(values.std(ddof=1)), score, success_rate, len(seeds))


def _fill_replay(
    env: Any,
    buffer: ReplayBuffer,
    initial_observation: np.ndarray,
    steps: int,
    rng: np.random.Generator,
) -> None:
    observation = initial_observation
    for _ in range(steps):
        action = int(rng.integers(0, env.action_space.n))
        next_observation, reward, terminated, truncated, _ = env.step(action)
        next_array = np.asarray(next_observation, dtype=np.float32)
        terminal = bool(terminated or truncated)
        buffer.add(observation, action, float(reward), next_array, terminal)
        observation = next_array
        if terminal:
            observation, _ = env.reset()
            observation = np.asarray(observation, dtype=np.float32)


def _evaluate_policy(
    config: dict[str, Any], model: DynamicMLP, split: str, device: torch.device
) -> PolicyEvaluation:
    values = config["evaluation"]
    base = int(values[f"{split}_seed_base"])
    episodes = int(values[f"{split}_episodes"])
    return evaluate_policy_on_seeds(
        model,
        str(config["environment"]["id"]),
        tuple(base + index for index in range(episodes)),
        device,
        score_min_return=float(values["score_min_return"]),
        score_max_return=float(values["score_max_return"]),
        success_return=float(values["success_return"]),
    )


def _return_score(config: dict[str, Any], episode_return: float) -> float:
    values = config["evaluation"]
    return _scale_return(
        episode_return,
        float(values["score_min_return"]),
        float(values["score_max_return"]),
    )


def _scale_return(value: float, minimum: float, maximum: float) -> float:
    return max(0.0, min(1.0, (value - minimum) / max(maximum - minimum, 1e-8)))


def _epsilon(config: dict[str, Any], step: int) -> float:
    values = config["exploration"]
    fraction = min(1.0, step / max(1, int(values["decay_steps"])))
    return float(values["initial_epsilon"]) + fraction * (
        float(values["final_epsilon"]) - float(values["initial_epsilon"])
    )


def _synchronized_target(model: DynamicMLP, device: torch.device) -> DynamicMLP:
    target = build_model(model_spec(model)).to(device)
    target.load_state_dict(model.state_dict())
    target.eval()
    return target


def _shadow_actions(model: DynamicMLP, observations: Tensor) -> Tensor:
    """Targets sin grafo, pero no inference-tensors: shadow ejecuta un dry backward."""
    with torch.no_grad():
        return cast(Tensor, model(observations).argmax(dim=1))


def _condition_initial_spec(
    config: dict[str, Any], condition: str, plan: PairedControlPlan | None
) -> ArchitectureSpec:
    base = ArchitectureSpec(
        int(config["model"]["input_features"]),
        int(config["model"]["initial_width"]),
        int(config["model"]["classes"]),
    )
    if condition == "STATIC_FINAL":
        assert plan is not None
        return plan.final_spec
    if condition == "STATIC_COMPUTE":
        assert plan is not None
        return plan.compute_matched_spec
    return base


def _build_controller(config: dict[str, Any]) -> CapacityController:
    values = config["controller"]
    return CapacityController(
        CapacityControllerConfig(
            warmup_steps=int(values["warmup_steps"]),
            cooldown_steps=int(values["cooldown_steps"]),
            persistence_windows=int(values["persistence_windows"]),
            plateau_window=int(values["plateau_window"]),
            plateau_relative_improvement=float(values["plateau_relative_improvement"]),
            underfit_target_accuracy=float(values["underfit_target_accuracy"]),
            maximum_generalization_gap=float(values["maximum_generalization_gap"]),
            minimum_rank_fraction=float(values["minimum_rank_fraction"]),
            growth_pressure_threshold=float(values["growth_pressure_threshold"]),
            minimum_post_growth_relative_gain=float(
                values["minimum_post_growth_relative_gain"]
            ),
            width_ladder=tuple(int(item) for item in config["model"]["width_ladder"]),
            maximum_residual_blocks=int(config["model"]["maximum_residual_blocks"]),
            hard_parameter_cap=int(config["model"]["hard_parameter_cap"]),
        )
    )


def _report_row(
    step: int,
    development: PolicyEvaluation,
    validation: PolicyEvaluation,
    spec: ArchitectureSpec,
    macs: int,
    parameter_steps: int,
) -> dict[str, Any]:
    return {
        "step": step,
        "development_metric": development.score,
        "development_return": development.mean_return,
        "validation_metric": validation.score,
        "validation_return": validation.mean_return,
        "validation_success_rate": validation.success_rate,
        "architecture": spec.to_dict(),
        "training_macs_cumulative": macs,
        "parameter_steps_cumulative": parameter_steps,
    }


def _metric_auc(trajectory: list[dict[str, Any]], total_steps: int) -> float:
    area = 0.0
    for before, after in pairwise(trajectory):
        delta = int(after["step"]) - int(before["step"])
        area += delta * (
            float(before["validation_metric"]) + float(after["validation_metric"])
        ) / 2
    return area / max(1, total_steps)


def _resolve(project_dir: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (project_dir / path).resolve()
