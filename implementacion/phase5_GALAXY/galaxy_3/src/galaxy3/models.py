"""Small supervised baselines, two-encoder network and masked repair-only inputs."""

from __future__ import annotations

import base64
import hashlib
import pickle

import numpy as np
import torch
from neurodev_galaxy2.durability import load_checkpoint, load_json, save_checkpoint
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from torch import nn

from .common import put
from .dataset import columns


class TwoEncoder(nn.Module):
    def __init__(self, names, width, seed):
        super().__init__()
        self.p = [i for i, k in enumerate(names) if k.startswith(("p_", "s_"))]
        self.c = [i for i, k in enumerate(names) if k.startswith(("c_", "r_"))]
        self.f = [i for i, k in enumerate(names) if k.startswith("f_")]
        self.d = [i for i, k in enumerate(names) if k.startswith("d_")]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.program = nn.Sequential(nn.Linear(len(self.p), width), nn.Tanh())
            self.context = nn.Sequential(nn.Linear(len(self.c), width), nn.Tanh())
            self.shared = nn.Sequential(nn.Linear(3 * width + len(self.f), width), nn.Tanh())
            self.out = nn.Linear(width, 6)
            self.repair = nn.Linear(width + len(self.d), 1)
        assert sum(p.numel() for p in self.parameters()) <= 100000

    def forward(self, x):
        p, c = self.program(x[:, self.p]), self.context(x[:, self.c])
        h = self.shared(torch.cat((p, c, p * c, x[:, self.f]), dim=1))
        ordinary = self.out(h)
        repair = self.repair(torch.cat((h, x[:, self.d]), dim=1))
        return torch.cat((ordinary[:, :3], repair, ordinary[:, 4:]), dim=1)


class Predictor:
    def __init__(self, kind="ridge", mode="full", value=1.0, seed=731):
        self.kind, self.mode, self.value, self.seed = kind, mode, value, seed

    def fit(self, x, y, names, weights=None, checkpoint=None, epochs=160, device="cpu"):
        self.names = names
        self.mean, self.scale = x.mean(0), x.std(0).clip(1e-6)
        z = ((x - self.mean) / self.scale).clip(-20, 20)
        self.available = np.isfinite(y).sum(0) >= 8
        self.center = np.array([np.nanmean(y[:, k]) if self.available[k] else 0 for k in range(6)])
        self.spread = np.array(
            [max(float(np.nanstd(y[:, k])), 0.01) if self.available[k] else 1 for k in range(6)]
        )
        self.estimators = []
        weights = np.ones(len(x)) if weights is None else weights
        if self.kind != "mlp":
            for k in range(6):
                ix = columns(names, self.mode, k)
                valid = np.isfinite(y[:, k])
                if not self.available[k]:
                    self.estimators.append(None)
                    continue
                if self.kind == "ridge":
                    estimator = Ridge(alpha=self.value)
                elif self.kind == "trees":
                    estimator = ExtraTreesRegressor(
                        n_estimators=64,
                        max_depth=int(self.value),
                        min_samples_leaf=8,
                        n_jobs=1,
                        random_state=self.seed,
                    )
                elif self.kind == "knn":
                    estimator = KNeighborsRegressor(
                        n_neighbors=min(5, int(valid.sum())), weights="distance"
                    )
                elif self.kind == "mean":
                    self.estimators.append(float(np.average(y[valid, k], weights=weights[valid])))
                    continue
                elif self.kind == "zero":
                    self.estimators.append(0.0)
                    continue
                else:
                    raise ValueError(self.kind)
                kwargs = {} if self.kind == "knn" else {"sample_weight": weights[valid]}
                estimator.fit(z[valid][:, ix], y[valid, k], **kwargs)
                self.estimators.append(estimator)
            return self
        network = TwoEncoder(names, int(self.value), self.seed).to(device)
        optimizer = torch.optim.AdamW(network.parameters(), lr=0.002, weight_decay=0.01)
        xx = torch.tensor(z, dtype=torch.float32, device=device)
        mask = torch.tensor(np.isfinite(y), dtype=torch.float32, device=device)
        yy = torch.tensor(
            np.nan_to_num((y - self.center) / self.spread), dtype=torch.float32, device=device
        )
        ww = torch.tensor(weights, dtype=torch.float32, device=device)[:, None]
        identity = hashlib.sha256(
            x.tobytes() + y.tobytes() + str((self.seed, self.value, epochs)).encode()
        ).hexdigest()
        start = 0
        if checkpoint is not None and checkpoint.exists():
            state = load_checkpoint(checkpoint, device=torch.device(device))
            assert state["identity"] == identity
            network.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["rng"].cpu())
            if device == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng"].cpu())
            start = state["epoch"]
        for epoch in range(start, epochs):
            optimizer.zero_grad(set_to_none=True)
            prediction = network(xx)
            loss = (((prediction - yy) ** 2) * mask * ww).sum() / (mask * ww).sum().clamp_min(1)
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 3, error_if_nonfinite=True)
            optimizer.step()
            if checkpoint is not None:
                save_checkpoint(
                    checkpoint,
                    {
                        "identity": identity,
                        "model": network.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "epoch": epoch + 1,
                        "rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
                    },
                )
        self.network = network.cpu().eval()
        return self

    def predict(self, x):
        z = ((np.asarray(x) - self.mean) / self.scale).clip(-20, 20)
        if self.kind == "mlp":
            with torch.inference_mode():
                pred = (
                    self.network(torch.tensor(z, dtype=torch.float32)).numpy() * self.spread
                    + self.center
                )
        else:
            pred = np.zeros((len(z), 6))
            for k, estimator in enumerate(self.estimators):
                if estimator is None:
                    continue
                if isinstance(estimator, float):
                    pred[:, k] = estimator
                else:
                    pred[:, k] = estimator.predict(z[:, columns(self.names, self.mode, k)])
        pred[:, ~self.available] = np.nan
        return np.clip(pred, -1, 1)


def save_predictor(path, model):
    payload = base64.b64encode(pickle.dumps(model, protocol=5)).decode()
    return put(path, {"schema": "galaxy3-local-trusted-predictor-v1", "payload": payload})


def load_predictor(path):
    # Only local artifacts created here, envelope checked and included in the reserved freeze.
    return pickle.loads(base64.b64decode(load_json(path)["payload"]))
