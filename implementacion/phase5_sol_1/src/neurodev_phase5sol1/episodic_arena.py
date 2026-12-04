"""Cross-fragment memory probes for SOL.1 retrospective discovery.

Unlike the token-local ``DELAYED_MEMORY`` capability, every sample here has a context
fragment followed by a query fragment.  The query is exactly paired across labels, so a
stateless model cannot recover the target from query content alone.  Episode identifiers and
generation facts remain private metadata and are never returned by ``__getitem__``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor
from torch.utils.data import Dataset

from .arena import DIMENSION, TOKENS, DiscoverySplit

EPISODIC_ARENA_SCHEMA: Final = "phase5-sol1-episodic-memory-arena-v1"
DEFAULT_EPISODIC_SEED: Final = 5_911_901


def _tensor_hash(*tensors: Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        cpu = tensor.detach().cpu().contiguous()
        digest.update(str(cpu.dtype).encode())
        digest.update(str(tuple(cpu.shape)).encode())
        digest.update(cpu.numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class EpisodicMetadata:
    split: DiscoverySplit
    pair_index: int
    pair_member: int
    generation_seed: int
    context_hash: str
    query_hash: str
    sample_hash: str
    confirmatory: bool = False


class EpisodicMemoryDataset(Dataset[dict[str, Tensor]]):
    """Paired context→query episodes requiring explicit cross-call state."""

    _VISIBLE_KEYS: Final = frozenset(
        {
            "context_tokens",
            "context_valid",
            "query_tokens",
            "query_valid",
            "coords",
            "layout",
            "target",
        }
    )

    def __init__(
        self,
        split: DiscoverySplit,
        *,
        generation_seed: int = DEFAULT_EPISODIC_SEED,
        pairs: int = 32,
    ) -> None:
        if pairs < 1:
            raise ValueError("episodic arena requires at least one pair")
        self.split = split
        self.generation_seed = generation_seed
        self.pairs = pairs
        self._items: list[dict[str, Tensor]] = []
        self._metadata: list[EpisodicMetadata] = []
        self._generate()

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {name: value.clone() for name, value in self._items[index].items()}

    def metadata(self, index: int) -> EpisodicMetadata:
        return self._metadata[index]

    @property
    def dataset_hash(self) -> str:
        payload = {
            "schema": EPISODIC_ARENA_SCHEMA,
            "split": self.split.value,
            "generation_seed": self.generation_seed,
            "pairs": self.pairs,
            "samples": [metadata.sample_hash for metadata in self._metadata],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode()).hexdigest()

    def audit_integrity(self) -> dict[str, object]:
        for index, (item, metadata) in enumerate(zip(self._items, self._metadata, strict=True)):
            if frozenset(item) != self._VISIBLE_KEYS:
                raise ValueError(f"episodic visible schema corruption at {index}")
            if item["context_tokens"].shape != (TOKENS, DIMENSION):
                raise ValueError(f"episodic context shape corruption at {index}")
            if item["query_tokens"].shape != (TOKENS, DIMENSION):
                raise ValueError(f"episodic query shape corruption at {index}")
            if item["context_valid"].shape != (TOKENS,) or item["query_valid"].shape != (
                TOKENS,
            ):
                raise ValueError(f"episodic mask corruption at {index}")
            observed = _tensor_hash(*item.values())
            if observed != metadata.sample_hash:
                raise ValueError(f"episodic sample hash corruption at {index}")
        for pair_index in range(self.pairs):
            left = self._items[2 * pair_index]
            right = self._items[2 * pair_index + 1]
            if not torch.equal(left["query_tokens"], right["query_tokens"]):
                raise ValueError("paired episodic queries must be exactly identical")
            if int(left["target"].item()) == int(right["target"].item()):
                raise ValueError("paired episodic targets must be opposite")
        return {
            "status": "PASS",
            "schema": EPISODIC_ARENA_SCHEMA,
            "samples": len(self),
            "pairs": self.pairs,
            "query_pair_bitwise_equal": True,
            "metadata_visible": False,
            "confirmatory": False,
            "dataset_hash": self.dataset_hash,
        }

    def _generate(self) -> None:
        split_offset = list(DiscoverySplit).index(self.split) * 1_000_003
        coords = torch.stack(
            (torch.linspace(0.0, 1.0, TOKENS), torch.zeros(TOKENS)), dim=-1
        )
        context_valid = torch.ones(TOKENS, dtype=torch.bool)
        query_valid = torch.zeros(TOKENS, dtype=torch.bool)
        query_valid[0] = True
        for pair_index in range(self.pairs):
            seed = self.generation_seed + split_offset + pair_index * 997
            generator = torch.Generator().manual_seed(seed)
            common_context = torch.randn(TOKENS, DIMENSION, generator=generator) * 0.03
            query = torch.randn(TOKENS, DIMENSION, generator=generator) * 0.03
            # Query contains only a request marker and distractors.  It is identical for
            # both members; the answer bit exists exclusively in the prior fragment.
            query[0, 1] = 1.0
            for pair_member, (bit, target) in enumerate(((1.0, 1), (-1.0, 0))):
                context = common_context.clone()
                # Place the write immediately before the fragment boundary.  Harder
                # distractor gaps are a later ablation; this first probe isolates whether
                # state crosses calls at all.
                context[-1, 0] = bit
                context[-1, 1] = 1.0
                item = {
                    "context_tokens": context,
                    "context_valid": context_valid.clone(),
                    "query_tokens": query.clone(),
                    "query_valid": query_valid.clone(),
                    "coords": coords.clone(),
                    "layout": torch.tensor(1, dtype=torch.long),
                    "target": torch.tensor(target, dtype=torch.long),
                }
                context_hash = _tensor_hash(context, context_valid)
                query_hash = _tensor_hash(query, query_valid)
                self._items.append(item)
                self._metadata.append(
                    EpisodicMetadata(
                        split=self.split,
                        pair_index=pair_index,
                        pair_member=pair_member,
                        generation_seed=seed,
                        context_hash=context_hash,
                        query_hash=query_hash,
                        sample_hash=_tensor_hash(*item.values()),
                    )
                )
