"""Procedural, balanced mechanistic arenas that never expose task IDs to programs."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import StrEnum

import torch
from torch import Tensor
from torch.utils.data import Dataset

from .contracts import JsonValue, canonical_sha256
from .r2_api import Layout


class ArenaSplit(StrEnum):
    SEARCH_TRAIN = "SEARCH_TRAIN"
    SEARCH_INNER = "SEARCH_INNER"
    LOCKED_SELECT = "LOCKED_SELECT"
    FROZEN_OOD = "FROZEN_OOD"
    FRESH_RECOVERY = "FRESH_RECOVERY"
    POSTFREEZE_ECOLOGY = "POSTFREEZE_ECOLOGY"
    ADAPT_TRAIN = "ADAPT_TRAIN"
    ADAPT_EVAL = "ADAPT_EVAL"
    ANCHOR_TRAIN = "ANCHOR_TRAIN"
    ANCHOR_EVAL = "ANCHOR_EVAL"


class Mechanism(StrEnum):
    SET_COPY = "SET_COPY"
    SET_BINDING = "SET_BINDING"
    SET_COMPOSITION = "SET_COMPOSITION"
    SET_EPISODIC = "SET_EPISODIC"
    SEQUENCE_LAG = "SEQUENCE_LAG"
    SEQUENCE_DELAYED = "SEQUENCE_DELAYED"
    SEQUENCE_ROUTING = "SEQUENCE_ROUTING"
    SEQUENCE_EPISODIC = "SEQUENCE_EPISODIC"
    GRID_LOCAL = "GRID_LOCAL"
    GRID_DISTANT = "GRID_DISTANT"
    GRID_MULTISCALE = "GRID_MULTISCALE"
    GRID_EPISODIC = "GRID_EPISODIC"

    @property
    def layout(self) -> Layout:
        if self.value.startswith("SET_"):
            return Layout.SET
        if self.value.startswith("SEQUENCE_"):
            return Layout.SEQUENCE
        return Layout.GRID

    @property
    def episodic(self) -> bool:
        return self.value.endswith("EPISODIC")


@dataclass(frozen=True, slots=True)
class ArenaExample:
    tokens: Tensor
    target: Tensor
    episode_reset: Tensor


class MechanisticDataset(Dataset[ArenaExample]):
    def __init__(
        self,
        mechanism: Mechanism,
        split: ArenaSplit,
        *,
        seed: int,
        examples: int = 256,
    ) -> None:
        if seed < 0 or examples < 2 or examples % 2:
            raise ValueError("arena requires a nonnegative seed and an even example count")
        self.mechanism = mechanism
        self.split = split
        self.seed = seed
        self.examples = examples
        self._tokens, self._targets, self._resets = _generate(
            mechanism,
            split,
            seed=seed,
            examples=examples,
        )
        self._sha256 = _dataset_sha256(self._tokens, self._targets, self._resets)
        self._device_tensors: dict[str, tuple[Tensor, Tensor, Tensor]] = {}

    def __len__(self) -> int:
        return self.examples

    def __getitem__(self, index: int) -> ArenaExample:
        return ArenaExample(self._tokens[index], self._targets[index], self._resets[index])

    @property
    def sha256(self) -> str:
        return self._sha256

    def manifest(self) -> dict[str, JsonValue]:
        payload: dict[str, JsonValue] = {
            "schema": "phase5-galaxy2-mechanistic-dataset-v1",
            "mechanism": self.mechanism.value,
            "layout": self.mechanism.layout.value,
            "split": self.split.value,
            "seed": self.seed,
            "examples": self.examples,
            "balanced_targets": bool(self._targets.sum().item() * 2 == self.examples),
            "dataset_sha256": self.sha256,
            "program_inputs_contain_task_id": False,
        }
        payload["manifest_sha256"] = canonical_sha256(payload)
        return payload

    def tensors(self) -> tuple[Tensor, Tensor, Tensor]:
        return self._tokens.clone(), self._targets.clone(), self._resets.clone()

    def device_tensors(self, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
        """Read-only resident panel; callers must use out-of-place indexing."""
        key = str(device)
        if key not in self._device_tensors:
            self._device_tensors[key] = tuple(
                item.to(device) for item in (self._tokens, self._targets, self._resets)
            )
        return self._device_tensors[key]


def split_seed(base_seed: int, mechanism: Mechanism, split: ArenaSplit) -> int:
    payload = f"GALAXY2:{base_seed}:{mechanism.value}:{split.value}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63 - 1)


def _generate(
    mechanism: Mechanism,
    split: ArenaSplit,
    *,
    seed: int,
    examples: int,
) -> tuple[Tensor, Tensor, Tensor]:
    generator = torch.Generator().manual_seed(split_seed(seed, mechanism, split))
    scale = 1.0 if split is not ArenaSplit.FROZEN_OOD else 1.35
    if mechanism.episodic:
        return _generate_episodic(mechanism, generator, examples, scale)
    accepted_tokens: list[Tensor] = []
    accepted_targets: list[int] = []
    per_class = examples // 2
    counts = [0, 0]
    attempts = 0
    while min(counts) < per_class:
        attempts += 1
        if attempts > examples * 100:
            raise RuntimeError("arena balancing failed")
        token = torch.randn((8, 48), generator=generator) * scale
        target = _target(mechanism, token)
        if counts[target] >= per_class:
            continue
        accepted_tokens.append(token)
        accepted_targets.append(target)
        counts[target] += 1
    order = torch.randperm(examples, generator=generator)
    tokens = torch.stack(accepted_tokens)[order]
    targets = torch.tensor(accepted_targets, dtype=torch.long)[order]
    resets = torch.ones(examples, dtype=torch.bool)
    return tokens.contiguous(), targets.contiguous(), resets


def _generate_episodic(
    mechanism: Mechanism,
    generator: torch.Generator,
    examples: int,
    scale: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Generate shuffled episodes while preserving first→second causal adjacency."""

    episodes: list[tuple[Tensor, Tensor, int, int]] = []
    per_class = examples // 2
    counts = [0, 0]
    attempts = 0
    while sum(counts) < examples:
        attempts += 1
        if attempts > examples * 1_000:
            raise RuntimeError("episodic arena balancing failed")
        first = torch.randn((8, 48), generator=generator) * scale
        second = torch.randn((8, 48), generator=generator) * scale
        first_target = _episodic_target(mechanism, first, second, second_call=False)
        second_target = _episodic_target(mechanism, first, second, second_call=True)
        additions = [
            int(first_target == 0) + int(second_target == 0),
            int(first_target == 1) + int(second_target == 1),
        ]
        if any(counts[label] + additions[label] > per_class for label in (0, 1)):
            continue
        episodes.append((first, second, first_target, second_target))
        counts[0] += additions[0]
        counts[1] += additions[1]
    order = torch.randperm(len(episodes), generator=generator).tolist()
    tokens: list[Tensor] = []
    targets: list[int] = []
    for index in order:
        first, second, first_target, second_target = episodes[index]
        tokens.extend((first, second))
        targets.extend((first_target, second_target))
    resets = torch.zeros(examples, dtype=torch.bool)
    resets[::2] = True
    return (
        torch.stack(tokens).contiguous(),
        torch.tensor(targets, dtype=torch.long),
        resets,
    )


def _episodic_target(
    mechanism: Mechanism,
    first: Tensor,
    second: Tensor,
    *,
    second_call: bool,
) -> int:
    if not mechanism.episodic:
        raise ValueError("episodic target requires an episodic mechanism")
    # The first label is locally answerable.  The second combines a cue from
    # the previous call with a query in the current call, so a stateless body
    # cannot reconstruct the exact label from the second carrier alone.
    if not second_call:
        score = first[:, 2].mean() - 0.25 * first[:, 3].mean()
    elif mechanism is Mechanism.SET_EPISODIC:
        score = first[:, 0].mean() + second[:, 1].mean()
    elif mechanism is Mechanism.SEQUENCE_EPISODIC:
        score = first[:4, 0].mean() - second[4:, 1].mean()
    elif mechanism is Mechanism.GRID_EPISODIC:
        first_grid = first.reshape(2, 4, 48)
        second_grid = second.reshape(2, 4, 48)
        score = first_grid[0, :, 0].mean() - second_grid[1, :, 1].mean()
    else:  # pragma: no cover - exhaustive episodic guard
        raise AssertionError(mechanism)
    return int(float(score.item()) > 0.0)


def _target(mechanism: Mechanism, x: Tensor) -> int:
    if mechanism is Mechanism.SET_COPY:
        # SET contracts are permutation invariant: no absolute token index may
        # carry label information.
        score = x[:, 0].mean() - x[:, 1].mean()
    elif mechanism is Mechanism.SET_BINDING:
        score = (x[:, 0] * x[:, 1]).mean() + (x[:, 2] * x[:, 3]).mean()
    elif mechanism is Mechanism.SET_COMPOSITION:
        score = torch.tanh(x[:, :4]).sum() + 0.2 * x[:, 4:8].square().sum() - 3.2
    elif mechanism is Mechanism.SET_EPISODIC:
        score = x[0, 0] + x[1, 1] - x[6, 0]
    elif mechanism is Mechanism.SEQUENCE_LAG:
        score = (x[1:, 0] * x[:-1, 1]).sum()
    elif mechanism is Mechanism.SEQUENCE_DELAYED:
        score = x[0, 0] * x[-1, 0] + x[1, 1] * x[-2, 1]
    elif mechanism is Mechanism.SEQUENCE_ROUTING:
        score = torch.where(x[0, 0] > 0, x[2:5, 1].sum(), x[5:, 1].sum())
    elif mechanism is Mechanism.SEQUENCE_EPISODIC:
        score = x[:2, 0].sum() - x[-2:, 1].sum()
    elif mechanism is Mechanism.GRID_LOCAL:
        grid = x.reshape(2, 4, 48)
        score = (grid[:, 1:, 0] * grid[:, :-1, 0]).sum()
    elif mechanism is Mechanism.GRID_DISTANT:
        grid = x.reshape(2, 4, 48)
        score = grid[0, 0, 0] * grid[1, 3, 0] - grid[0, 3, 1] * grid[1, 0, 1]
    elif mechanism is Mechanism.GRID_MULTISCALE:
        grid = x.reshape(2, 4, 48)
        score = grid[:, :2, :2].mean() - grid[:, 2:, :2].mean() + 0.2 * grid.square().mean()
    elif mechanism is Mechanism.GRID_EPISODIC:
        grid = x.reshape(2, 4, 48)
        score = grid[0, :, 0].mean() - grid[1, :, 0].mean()
    else:  # pragma: no cover - exhaustive enum guard
        raise AssertionError(mechanism)
    return int(float(score.item()) > 0.0)


def _dataset_sha256(tokens: Tensor, targets: Tensor, resets: Tensor) -> str:
    digest = hashlib.sha256()
    for name, tensor in (("tokens", tokens), ("targets", targets), ("resets", resets)):
        cpu = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(cpu.dtype).encode())
        digest.update(str(tuple(cpu.shape)).encode())
        digest.update(cpu.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
