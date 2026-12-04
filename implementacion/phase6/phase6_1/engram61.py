"""Fully specified binary formats for the two eight-coefficient GALAXY heads."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import struct

import numpy as np
from scipy.linalg import qr
from sklearn.cluster import KMeans

from arena_r9 import features
from base61 import BUDGETS, OUT, PANELS, npz
from cohort61 import cases
from lesions import read_student


CODECS = ("structure", "direct", "grid", "lstsq", "ridge", "hard", "prior", "hybrid", "dictionary",
          "permuted", "other", "permuted_dict", "dictionary_only")
LEARNED = ("prior", "hybrid", "dictionary")
CONVENTIONAL = ("direct", "grid", "lstsq", "ridge")
GRID = features(*np.array(list(product((-1., 1.), repeat=3))).T)
RIDGE = .04


def training_resources():
    samples, examples = [], {}
    for p in PANELS:
        for life in range(12):
            for _, row, state, _ in cases(p, life, True):
                m = read_student(state)
                w = np.stack([h.weights(row["branch"]) for h in m.body.heads])
                samples.append(w.reshape(-1))
                examples.setdefault(row["task"]//2, w)
    data = np.array(samples)
    centers = KMeans(32, n_init=12, max_iter=300, random_state=6101).fit(data).cluster_centers_
    cov = np.cov(data.T) + .00001 * np.eye(16)
    npz(OUT / "resources.npz", centers=centers.astype("<f4"), mean=data.mean(0).astype("<f4"),
        cov=cov.astype("<f4"), donors=np.stack([examples[d] for d in range(4)]).astype("<f4"),
        n=np.array(len(data)))


@lru_cache(maxsize=1)
def resources():
    with np.load(OUT / "resources.npz", allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def quantize(weights, limit):
    w = np.asarray(weights).reshape(16)
    for size, kind in ((128, "<f8"), (64, "<f4"), (32, "<f2")):
        if limit >= size:
            return w.astype(kind).tobytes()
    bits = (limit - 2) // 2
    if not 2 <= bits <= 14:
        raise ValueError("Invalid integer quantizer budget")
    maximum = (1 << (bits-1)) - 1
    scale = np.float16(max(float(np.max(np.abs(w))), 1e-6))
    values = np.clip(np.rint(w / float(scale) * maximum), -maximum, maximum).astype(int) + maximum
    packed = sum(int(value) << (i*bits) for i, value in enumerate(values))
    return struct.pack("<e", scale) + packed.to_bytes(2*bits, "little")


def dequantize(raw, limit):
    for size, kind in ((128, "<f8"), (64, "<f4"), (32, "<f2")):
        if limit >= size:
            return np.frombuffer(raw, dtype=kind, count=16).astype(float).reshape(2,8)
    bits = (limit - 2) // 2
    maximum = (1 << (bits-1)) - 1
    scale, = struct.unpack("<e", raw[:2])
    number = int.from_bytes(raw[2:2+2*bits], "little")
    values = [(number >> (i*bits) & ((1<<bits)-1)) - maximum for i in range(16)]
    return (np.array(values, dtype=float) * (scale/maximum)).reshape(2,8)


@dataclass
class Writer:
    local: np.ndarray
    routes: int
    tag: int
    domain: int
    replay_x: np.ndarray
    replay_y: np.ndarray
    indices: np.ndarray

    @classmethod
    def before_lesion(cls, learner, branch, tag, domain):
        head = learner.body.heads[0]
        local = np.stack([h.weights(branch) for h in learner.body.heads])
        routes = sum(1 << t for t, b in head.routes.items() if b == branch)
        x, y, tags = map(np.asarray, zip(*learner.rows, strict=True))
        available = np.flatnonzero(tags == tag)
        if len(available):
            pivots = qr(x[available].T, pivoting=True, mode="economic")[2]
            available = available[pivots[:8]]
        return cls(local, routes, tag, domain, x, y, available)


def fit_trace(x, residual, ridge):
    if not len(x):
        return np.zeros((2,8))
    if ridge:
        return np.linalg.solve(x.T@x + RIDGE*np.eye(8), x.T@residual).T
    return np.linalg.lstsq(x, residual, rcond=1e-10)[0].T


def conditional(x, y, prior):
    w = np.asarray(prior, dtype=float).reshape(16)
    if not len(x):
        return w.reshape(2,8)
    design = np.kron(np.eye(2), x)
    cov_cross = resources()["cov"].astype(float) @ design.T
    delta = np.linalg.solve(design@cov_cross + .0004*np.eye(2*len(x)), y.T.reshape(-1) - design@w)
    return (w + cov_cross@delta).reshape(2,8)


def center_index(w):
    return int(np.square(resources()["centers"] - w.reshape(1,16)).sum(1).argmin())


def grid_format(limit):
    kind = "<f8" if limit >= 128 else "<f4" if limit >= 64 else "<f2"
    return kind, min(8, limit // (2*np.dtype(kind).itemsize))


def encode(writer, method, limit):
    if method not in CODECS or limit not in (*BUDGETS, 0, 1):
        raise ValueError("Unknown format or budget")
    body, count = b"", 0
    if method == "direct":
        body = quantize(writer.local, limit)
    elif method == "grid":
        kind, count = grid_format(limit)
        body = (GRID[:count] @ writer.local.T).astype(kind).tobytes()
    elif method in ("dictionary", "permuted_dict", "dictionary_only"):
        code = center_index(writer.local)
        body = bytes([code])
        if method != "dictionary_only":
            center = resources()["centers"][code].reshape(2,8)
            body += quantize(writer.local - center, limit-1)
    elif method != "structure":
        count = min(len(writer.indices), (1, 2, 4, 8, 8)[BUDGETS.index(limit)])
        ix = writer.indices[:count]
        if method == "hybrid":
            body = bytes([center_index(writer.local)])
        body += ix.astype("u1").tobytes()
        if method == "hard":
            y = writer.replay_y[ix]
            body += ((y[:, 0] > 0) + 2*(y[:,1] > 0)).astype("u1").tobytes()
        else:
            local = resources()["donors"][(writer.domain+1)%4] if method == "other" else writer.local
            residual = writer.replay_x[ix] @ local.T
            if method == "permuted":
                residual = np.roll(residual, 1, axis=0)
            body += residual.astype("<f4" if limit == 128 else "<f2").tobytes()
    if len(body) > limit:
        raise ValueError("Exceeded packet capacity")
    header = bytes((1, CODECS.index(method), writer.routes, count))
    return header + body.ljust(limit, b"\0"), len(header) + len(body)


def decode(packet, pupil):
    version, index, mask, count = packet[:4]
    if version != 1 or index >= len(CODECS):
        raise ValueError("Invalid engram")
    method = CODECS[index]
    data = packet[4:]
    limit = len(data)
    if method == "structure":
        return np.zeros((2,8)), mask
    if method == "direct":
        return dequantize(data, limit), mask
    if method == "grid":
        kind, k = grid_format(limit)
        assert count == k
        y = np.frombuffer(data, dtype=kind, count=k*2).astype(float).reshape(k,2)
        return y.T @ GRID[:k] / 8, mask
    if method in ("dictionary", "permuted_dict", "dictionary_only", "hybrid"):
        code = data[0]
        index = (code+1) % len(resources()["centers"]) if method == "permuted_dict" else code
        center = resources()["centers"][index].astype(float).reshape(2,8)
        data = data[1:]
        if method in ("dictionary", "permuted_dict"):
            return center + dequantize(data, limit-1), mask
        if method == "dictionary_only":
            return center, mask
    indices = list(data[:count])
    if len(set(indices)) != count or any(i >= len(pupil.rows) for i in indices):
        raise ValueError("Bad replay positions in trace")
    x = np.asarray([pupil.rows[i][0] for i in indices]).reshape(-1,8)
    if method == "hard":
        codes = np.frombuffer(data[count:], dtype="u1", count=count)
        labels = 2*((codes[:,None].astype(int) >> np.arange(2)) & 1)-1
        common = np.stack([h.common for h in pupil.body.heads])
        return fit_trace(x, labels - x[:,1,None] - x@common.T, True), mask
    y = np.frombuffer(data[count:], dtype="<f4" if limit == 128 else "<f2", count=2*count).astype(float).reshape(-1,2)
    if method in ("prior", "hybrid", "permuted", "other"):
        prior = center if method == "hybrid" else resources()["mean"]
        return conditional(x, y, prior), mask
    return fit_trace(x, y, method == "ridge"), mask


def arm_menu():
    fixed = [("replay",0), ("replay_fit",0), ("scratch",0), ("structure",0), ("dictionary_only",1)]
    return fixed + [(codec, budget) for budget in BUDGETS for codec in CODECS if codec not in ("structure","dictionary_only")]
