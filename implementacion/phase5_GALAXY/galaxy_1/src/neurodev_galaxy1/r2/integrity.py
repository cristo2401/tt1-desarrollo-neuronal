"""Content hashing, deep cloning and complete RNG snapshots for R2."""

from __future__ import annotations

import copy
import hashlib
import math
import random
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True, slots=True)
class RNGSnapshot:
    python_state: tuple[Any, ...]
    numpy_algorithm: str
    numpy_keys: Tensor
    numpy_position: int
    numpy_has_gauss: int
    numpy_cached_gaussian: float
    torch_cpu: Tensor
    torch_cuda: tuple[Tensor, ...]


def capture_rng_state() -> RNGSnapshot:
    numpy_state = np.random.get_state()
    cuda = (
        tuple(item.detach().cpu().clone() for item in torch.cuda.get_rng_state_all())
        if torch.cuda.is_available()
        else ()
    )
    return RNGSnapshot(
        python_state=copy.deepcopy(random.getstate()),
        numpy_algorithm=str(numpy_state[0]),
        numpy_keys=torch.from_numpy(numpy_state[1].copy()),
        numpy_position=int(numpy_state[2]),
        numpy_has_gauss=int(numpy_state[3]),
        numpy_cached_gaussian=float(numpy_state[4]),
        torch_cpu=torch.get_rng_state().detach().cpu().clone(),
        torch_cuda=cuda,
    )


def restore_rng_state(snapshot: RNGSnapshot) -> None:
    random.setstate(snapshot.python_state)
    np.random.set_state(
        (
            snapshot.numpy_algorithm,
            snapshot.numpy_keys.detach().cpu().numpy().copy(),
            snapshot.numpy_position,
            snapshot.numpy_has_gauss,
            snapshot.numpy_cached_gaussian,
        )
    )
    torch.set_rng_state(snapshot.torch_cpu.detach().cpu())
    if snapshot.torch_cuda:
        if not torch.cuda.is_available() or len(snapshot.torch_cuda) != torch.cuda.device_count():
            raise RuntimeError("CUDA RNG topology differs from the recorded snapshot")
        torch.cuda.set_rng_state_all([item.detach().cpu() for item in snapshot.torch_cuda])


def deep_clone(value: Any) -> Any:
    if isinstance(value, Tensor):
        return value.detach().clone()
    if isinstance(value, Mapping):
        return {copy.deepcopy(key): deep_clone(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(deep_clone(item) for item in value)
    if isinstance(value, list):
        return [deep_clone(item) for item in value]
    if isinstance(value, set):
        return {deep_clone(item) for item in value}
    return copy.deepcopy(value)


def state_sha256(value: Any) -> str:
    digest = hashlib.sha256()
    _update_hash(digest, value)
    return digest.hexdigest()


def _update_hash(digest: Any, value: Any) -> None:
    if isinstance(value, Tensor):
        tensor = value.detach().cpu().contiguous()
        digest.update(b"tensor\0")
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(repr(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    elif isinstance(value, Mapping):
        digest.update(b"mapping\0")
        for key in sorted(value, key=lambda item: (type(item).__name__, repr(item))):
            _update_hash(digest, key)
            _update_hash(digest, value[key])
    elif is_dataclass(value) and not isinstance(value, type):
        digest.update(b"dataclass\0")
        digest.update(type(value).__qualname__.encode("utf-8"))
        for field in fields(value):
            digest.update(field.name.encode("utf-8"))
            _update_hash(digest, getattr(value, field.name))
    elif isinstance(value, (tuple, list)):
        digest.update(b"tuple\0" if isinstance(value, tuple) else b"list\0")
        for item in value:
            _update_hash(digest, item)
    elif isinstance(value, (set, frozenset)):
        digest.update(b"set\0")
        for item in sorted(value, key=lambda entry: (type(entry).__name__, repr(entry))):
            _update_hash(digest, item)
    elif isinstance(value, str):
        digest.update(b"str\0")
        digest.update(value.encode("utf-8"))
    elif isinstance(value, bytes):
        digest.update(b"bytes\0")
        digest.update(value)
    elif value is None:
        digest.update(b"none\0")
    elif isinstance(value, bool):
        digest.update(b"bool1" if value else b"bool0")
    elif isinstance(value, int):
        digest.update(b"int\0")
        digest.update(str(value).encode("ascii"))
    elif isinstance(value, float):
        digest.update(b"float\0")
        digest.update(value.hex().encode("ascii") if math.isfinite(value) else repr(value).encode())
    elif isinstance(value, np.ndarray):
        digest.update(b"ndarray\0")
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(repr(value.shape).encode("ascii"))
        digest.update(value.tobytes())
    else:
        digest.update(type(value).__qualname__.encode("utf-8"))
        digest.update(repr(value).encode("utf-8"))


def rng_to_payload(snapshot: RNGSnapshot) -> dict[str, Any]:
    return {
        "python_state": deep_clone(snapshot.python_state),
        "numpy_algorithm": snapshot.numpy_algorithm,
        "numpy_keys": snapshot.numpy_keys.detach().clone(),
        "numpy_position": snapshot.numpy_position,
        "numpy_has_gauss": snapshot.numpy_has_gauss,
        "numpy_cached_gaussian": snapshot.numpy_cached_gaussian,
        "torch_cpu": snapshot.torch_cpu.detach().clone(),
        "torch_cuda": [item.detach().clone() for item in snapshot.torch_cuda],
    }


def rng_from_payload(payload: Mapping[str, Any]) -> RNGSnapshot:
    return RNGSnapshot(
        python_state=deep_clone(payload["python_state"]),
        numpy_algorithm=str(payload["numpy_algorithm"]),
        numpy_keys=payload["numpy_keys"].detach().clone(),
        numpy_position=int(payload["numpy_position"]),
        numpy_has_gauss=int(payload["numpy_has_gauss"]),
        numpy_cached_gaussian=float(payload["numpy_cached_gaussian"]),
        torch_cpu=payload["torch_cpu"].detach().clone(),
        torch_cuda=tuple(item.detach().clone() for item in payload["torch_cuda"]),
    )
