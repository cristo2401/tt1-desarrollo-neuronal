"""Datos y flujo emparejado del piloto. Sólo archivos de entrenamiento."""
import gzip
import hashlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "phase1" / "data"
CACHE = Path.home() / ".cache" / "tt1" / "vision_transfer"
BLOCKS, STEPS, BATCH, REPLAY = 5, 64, 192, 64
SEEDS = tuple(range(901, 906))
DATASETS = ("mnist", "cifar10", "cifar100")
POLICIES = ("joint", "phenotype", "fixed", "fixed_conv1d", "random_branch", "cnn", "dino", "flat_mlp")


def signature(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


def read_images(name):
    if name == "kmnist":
        directory = DATA / name
        with np.load(directory / "kmnist-train-imgs.npz") as f:
            raw = f["arr_0"][:, None, :, :]
        with np.load(directory / "kmnist-train-labels.npz") as f:
            labels = f["arr_0"]
        images = np.pad(raw, ((0, 0), (0, 0), (2, 2), (2, 2)))
    elif name in ("mnist", "fashion-mnist"):
        directory = DATA / name / "raw"
        with gzip.open(directory / "train-images-idx3-ubyte.gz") as f:
            raw = np.frombuffer(f.read()[16:], np.uint8).reshape(-1, 1, 28, 28)
        with gzip.open(directory / "train-labels-idx1-ubyte.gz") as f:
            labels = np.frombuffer(f.read()[8:], np.uint8)
        images = np.pad(raw, ((0, 0), (0, 0), (2, 2), (2, 2)))
    else:
        directory = DATA / name / "extracted" / ("cifar-10-batches-bin" if name == "cifar10" else "cifar-100-binary")
        headers = 1 if name == "cifar10" else 2
        paths = sorted(directory.glob("data_batch_*.bin")) if headers == 1 else [directory / "train.bin"]
        raw = np.concatenate([np.fromfile(p, np.uint8).reshape(-1, 3072 + headers) for p in paths])
        images = np.ascontiguousarray(raw[:, headers:].reshape(-1, 3, 32, 32))
        labels = raw[:, headers - 1]
    assert len(labels) == (60000 if name in ("mnist", "fashion-mnist", "kmnist") else 50000)
    return images, labels.astype(np.int64)


def partition(labels, classes):
    rng = np.random.default_rng(42019)
    train, valid, exam = [], [], []
    for k in range(classes):
        group = rng.permutation(np.flatnonzero(labels == k))
        a, b = 5000 // classes, 6000 // classes
        exam.extend(group[:a])
        valid.extend(group[a:b])
        train.extend(group[b:])
    parts = [rng.permutation(idx) for idx in (train, valid, exam)]
    assert len(np.unique(np.concatenate(parts))) == len(labels)
    return parts


def stream(labels, classes, seed, mixed=False, steps=STEPS, *, parts=None):
    train, valid, exam = partition(labels, classes) if parts is None else parts
    rng = np.random.default_rng(seed)
    groups = rng.permutation(classes).reshape(BLOCKS, -1)
    if mixed:
        # Use the same outer split, but each training block gets a disjoint,
        # stratified fifth of every class rather than all images of K/5 classes.
        parts = [np.array_split(rng.permutation(train[labels[train] == k]), BLOCKS) for k in range(classes)]
        pools = [np.concatenate([part[b] for part in parts]) for b in range(BLOCKS)]
    else:
        pools = [train[np.isin(labels[train], group)] for group in groups]
    blocks = []
    for b, pool in enumerate(pools):
        current = rng.choice(pool, (steps, BATCH - (REPLAY if b else 0)))
        previous = pools[:b]
        # One past group per update, rotating as in the original curriculum.
        replay = [rng.choice(previous[(s + seed) % b], REPLAY) for s in range(steps)] if b else []
        blocks.append((current, np.asarray(replay, dtype=np.int64), rng.choice(pool, 256, replace=False)))
    return groups, blocks, valid, exam


def image_tensors(images, train, *, return_stats=False):
    x = torch.from_numpy(images).cuda().float().div_(255)
    # Streaming channel statistics restrict the materialized intermediate to one chunk.
    pix = sums = squares = 0
    for idx in np.array_split(train, 16):
        chunk = x[idx]
        sums = sums + chunk.sum((0, 2, 3), dtype=torch.float64)
        squares = squares + chunk.square().sum((0, 2, 3), dtype=torch.float64)
        pix += len(idx) * x.shape[2] * x.shape[3]
    mean = (sums / pix).float()
    sd = (squares / pix - (sums / pix).square()).sqrt().float().clamp_min(1e-6)
    x.sub_(mean.view(1, -1, 1, 1)).div_(sd.view(1, -1, 1, 1))
    tokens = x.reshape(len(x), x.shape[1], 8, 4, 8, 4).permute(0, 2, 4, 1, 3, 5).reshape(len(x), 64, -1).contiguous()
    pixels = x.contiguous(memory_format=torch.channels_last)
    if return_stats:
        return pixels, tokens, (mean.flatten().cpu(), sd.flatten().cpu())
    return pixels, tokens
