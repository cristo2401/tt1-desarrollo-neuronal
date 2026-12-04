import hashlib

import numpy as np
import torch
from neurodev_galaxy2.durability import load_checkpoint, save_checkpoint

from galaxy3.models import Predictor, load_predictor, save_predictor

from .common import V1, settings
from .data import columns, groups


def pair_indices(rows, y):
    left, right, sign, weights = [], [], [], []
    for indices in groups(rows).values():
        pairs = [
            (i, j)
            for k, i in enumerate(indices)
            for j in indices[k + 1 :]
            if np.isfinite(y[i, 0]) and np.isfinite(y[j, 0]) and abs(y[i, 0] - y[j, 0]) > 0.005
        ]
        for i, j in pairs:
            left.append(i)
            right.append(j)
            sign.append(float(np.sign(y[i, 0] - y[j, 0])))
            weights.append(min(1.0, abs(y[i, 0] - y[j, 0]) / 0.05) / len(pairs))
    return np.array(left), np.array(right), np.array(sign), np.array(weights)


class Ranker:
    def __init__(self, config):
        self.config = config

    def fit(self, x, y, names, rows, directory):
        self.names = names
        self.indices = columns(names, self.config["mode"])
        weights = np.zeros(len(rows))
        for indices in groups(rows).values():
            weights[indices] = 1 / len(indices)
        weights *= len(weights) / weights.sum()
        self.effects = Predictor("trees", "full", self.config.get("depth", 8)).fit(
            x[:, self.indices], y, [names[i] for i in self.indices], weights
        )
        self.rank_indices = [i for i in self.indices if not names[i].startswith("d_")]
        if self.config["kind"] == "regression":
            return self
        xx = x[:, self.rank_indices]
        self.mean, self.scale = xx.mean(0), xx.std(0).clip(1e-6)
        xx = torch.tensor(((xx - self.mean) / self.scale).clip(-20, 20), dtype=torch.float32)
        left, right, sign, weights = pair_indices(rows, y)
        if len(left) < 8:
            raise ValueError("insufficient within-context pairs")
        left, right = torch.tensor(left), torch.tensor(right)
        sign, weights = (
            torch.tensor(sign, dtype=torch.float32),
            torch.tensor(weights, dtype=torch.float32),
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(481731)
            self.network = (
                torch.nn.Linear(xx.shape[1], 1)
                if self.config["kind"] == "linear"
                else torch.nn.Sequential(
                    torch.nn.Linear(xx.shape[1], 64), torch.nn.Tanh(), torch.nn.Linear(64, 1)
                )
            )
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=0.002, weight_decay=0.01)
        identity = hashlib.sha256(x.tobytes() + y.tobytes() + str(self.config).encode()).hexdigest()
        checkpoint = directory / "ranker.json"
        start = 0
        if checkpoint.exists():
            saved = load_checkpoint(checkpoint, device=torch.device("cpu"))
            assert saved["identity"] == identity
            self.network.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            torch.set_rng_state(saved["rng"])
            start = saved["epoch"]
        for epoch in range(start, settings()["ranker_epochs"]):
            optimizer.zero_grad(set_to_none=True)
            scores = self.network(xx).flatten()
            loss = (
                torch.nn.functional.softplus(-sign * (scores[left] - scores[right])) * weights
            ).sum() / weights.sum()
            loss = loss + 0.001 * scores.square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 3, error_if_nonfinite=True)
            optimizer.step()
            save_checkpoint(
                checkpoint,
                {
                    "identity": identity,
                    "model": self.network.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch + 1,
                    "rng": torch.get_rng_state(),
                },
            )
        self.network.eval()
        return self

    def predict(self, x):
        means = self.effects.predict(x[:, self.indices])
        if self.config["kind"] == "regression":
            return means, means[:, 0]
        xx = ((x[:, self.rank_indices] - self.mean) / self.scale).clip(-20, 20)
        with torch.inference_mode():
            scores = self.network(torch.tensor(xx, dtype=torch.float32)).flatten().numpy()
        return means, scores


def fit(config, x, y, names, rows, directory):
    path = directory / "model.json"
    if path.exists():
        return load_predictor(path)
    model = Ranker(config).fit(x, y, names, rows, directory)
    save_predictor(path, model)
    return model


def configurations():
    values = [
        {"name": f"{mode}_trees_{d}", "kind": "regression", "mode": mode, "depth": d}
        for mode in ("base", "program", "rich", "no_gradient")
        for d in (4, 8)
    ]
    values += [
        {"name": f"{mode}_rank_{kind}", "kind": kind, "mode": mode, "depth": 8}
        for mode in ("base", "rich")
        for kind in ("linear", "mlp")
    ]
    return values


def frozen_v1(x, names):
    members = load_predictor(V1 / "learning/learned/model.json")
    from galaxy3.learning import predict

    indices = [names.index(k) for k in members[0].names]
    mean = predict(members, x[:, indices])
    return mean, mean[:, 0]
