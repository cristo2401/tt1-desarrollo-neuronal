import hashlib
import time
from collections import defaultdict

import numpy as np
import torch
from neurodev_galaxy2.durability import derived_seed, load_checkpoint, load_json, save_checkpoint
from neurodev_galaxy2.provenance import file_sha256
from sklearn.ensemble import ExtraTreesRegressor

from galaxy3.learning import clean
from galaxy3.models import load_predictor, save_predictor

from .catalog import queries
from .common import ART, parent_key, put, query_key
from .experiment import controls


def dataset(catalog):
    rows, groups = [], {}
    for q in queries(catalog):
        key = query_key(q)
        f = load_json(ART / "features" / (key + ".json"))
        r = load_json(ART / "contexts" / key / "result.json")
        c, n = r["candidate"], controls(r)["NOOP"]
        qualified = load_json(ART / "parents" / parent_key(q) / "result.json")["mastered"]
        y = (
            [None] * 3
            if c is None
            else [
                c["outer"]["B"] - n["outer"]["B"],
                c["outer"]["A"] - n["outer"]["A"] if qualified else None,
                c["noise_B"] - n["noise_B"]
                if c["noise_B"] is not None and n["noise_B"] is not None
                else None,
            ]
        )
        row = {
            "query": q,
            "key": key,
            "group": parent_key(q),
            "noop": False,
            "features": f["features"],
            "failure": f["failure"],
            "labels": y,
            "innerB": None if c is None else c["inner"]["B"] - n["inner"]["B"],
        }
        rows.append(row)
        groups.setdefault(row["group"], row)
    for group, r in groups.items():
        f = {
            k: v if k.startswith(("c_", "r_", "e_A_", "e_B_")) else 0.0
            for k, v in r["features"].items()
        }
        f["r_is_noop"] = 1.0
        rows.append(
            {
                **r,
                "key": "NOOP:" + group,
                "noop": True,
                "features": f,
                "failure": None,
                "labels": [0.0, None if r["labels"][1] is None else 0.0, 0.0],
                "innerB": 0.0,
            }
        )
    return rows


def groups(rows):
    result = defaultdict(list)
    for i, r in enumerate(rows):
        result[r["group"]].append(i)
    return result


def choose(rows, scores, noop_only=False):
    decisions = []
    for group, indices in groups(rows).items():
        noop = next(i for i in indices if rows[i]["noop"])
        eligible = [i for i in indices if not rows[i]["noop"] and rows[i]["failure"] is None]
        ranked = (
            [] if noop_only else sorted(eligible, key=lambda i: (-scores[i], rows[i]["key"]))[:2]
        )
        selected, value = noop, 0.0
        for i in ranked:
            b = rows[i]["innerB"]
            if b is not None and b > value:
                selected, value = i, b
        decisions.append(
            {
                "group": group,
                "chosen": selected,
                "revealed": ranked,
                "direct": ranked[0] if ranked and scores[ranked[0]] > scores[noop] else noop,
            }
        )
    return decisions


def summary(rows, decisions):
    def aggregate(ds):
        selected = [rows[d["chosen"]] for d in ds]
        assert all(r["labels"][0] is not None for r in selected)
        return {
            "decisions": len(ds),
            "accepted": sum(not r["noop"] for r in selected),
            "B": float(np.mean([r["labels"][0] for r in selected])),
            "A": float(np.mean([r["labels"][1] for r in selected if r["labels"][1] is not None]))
            if any(r["labels"][1] is not None for r in selected)
            else None,
            "noise_B": float(
                np.mean([r["labels"][2] for r in selected if r["labels"][2] is not None])
            ),
            "direct_B": float(np.mean([rows[d["direct"]]["labels"][0] or 0.0 for d in ds])),
        }

    return {
        "all": aggregate(decisions),
        **{
            regime: aggregate(
                [d for d in decisions if rows[d["chosen"]]["query"]["regime"] == regime]
            )
            for regime in ("scratch", "transfer")
        },
    }


def columns(names, mode):
    if mode == "base":
        return [i for i, n in enumerate(names) if not n.startswith(("e_", "g_", "u_"))]
    if mode == "compact":
        return [i for i, n in enumerate(names) if not n.startswith(("e_", "g_"))]
    return list(range(len(names)))


class Predictor:
    def __init__(self, config):
        self.config = config

    def fit(self, x, y, rows, directory):
        self.mean, self.scale = x.mean(0), x.std(0).clip(1e-6)
        z = ((x - self.mean) / self.scale).clip(-20, 20)
        self.effects = []
        for k in range(3):
            valid = np.isfinite(y[:, k])
            model = ExtraTreesRegressor(
                n_estimators=64,
                max_depth=self.config["depth"],
                min_samples_leaf=8,
                n_jobs=1,
                random_state=713151,
            )
            model.fit(z[valid], y[valid, k])
            self.effects.append(model)
        self.network = None
        if self.config.get("pairwise"):
            left, right, sign, weights = [], [], [], []
            for indices in groups(rows).values():
                pairs = [
                    (i, j)
                    for a, i in enumerate(indices)
                    for j in indices[a + 1 :]
                    if np.isfinite(y[i, 0])
                    and np.isfinite(y[j, 0])
                    and abs(y[i, 0] - y[j, 0]) > 0.005
                ]
                for i, j in pairs:
                    left.append(i)
                    right.append(j)
                    sign.append(float(np.sign(y[i, 0] - y[j, 0])))
                    weights.append(min(1.0, abs(y[i, 0] - y[j, 0]) / 0.05) / len(pairs))
            if not left:
                raise ValueError("no within-pool learning signal")
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(713151)
                self.network = torch.nn.Linear(z.shape[1], 1)
            opt = torch.optim.AdamW(self.network.parameters(), lr=0.002, weight_decay=0.01)
            zz, ss, ww = (torch.tensor(v, dtype=torch.float32) for v in (z, sign, weights))
            identity = hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest()
            checkpoint, start = directory / "ranker.json", 0
            if checkpoint.exists():
                saved = load_checkpoint(checkpoint, device=torch.device("cpu"))
                assert saved["identity"] == identity
                self.network.load_state_dict(saved["model"])
                opt.load_state_dict(saved["optimizer"])
                start = saved["epoch"]
            for epoch in range(start, 200):
                opt.zero_grad(set_to_none=True)
                scores = self.network(zz).flatten()
                loss = (
                    torch.nn.functional.softplus(-ss * (scores[left] - scores[right])) * ww
                ).sum() / ww.sum() + 0.001 * scores.square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.network.parameters(), 3, error_if_nonfinite=True
                )
                opt.step()
                save_checkpoint(
                    checkpoint,
                    {
                        "model": self.network.state_dict(),
                        "optimizer": opt.state_dict(),
                        "epoch": epoch + 1,
                        "identity": identity,
                    },
                )
        return self

    def predict(self, x):
        z = ((x - self.mean) / self.scale).clip(-20, 20)
        effects = np.column_stack([m.predict(z) for m in self.effects])
        with torch.no_grad():
            score = (
                effects[:, 0].copy()
                if self.network is None
                else self.network(torch.tensor(z, dtype=torch.float32)).flatten().numpy()
            )
        return effects, score


def run(catalog, deadline=float("inf"), stopped=None):
    path = ART / "learning/summary.json"
    if path.exists():
        return load_json(path)
    inputs = list((ART / "features").glob("*.json"))
    inputs += list((ART / "contexts").glob("*/result.json"))
    inputs += list((ART / "controls").glob("*/result.json"))
    inputs += list((ART / "parents").glob("*/result.json"))
    put(ART / "learning/input_manifest.json", {"files": {str(p): file_sha256(p) for p in inputs}})
    rows = dataset(catalog)
    names = sorted(rows[0]["features"])
    assert all(set(r["features"]) == set(names) for r in rows)
    assert not any(n.startswith("d_") for n in names)
    x = np.asarray([[r["features"][k] for k in names] for r in rows])
    y = np.asarray([[np.nan if v is None else v for v in r["labels"]] for r in rows])
    folds = [r["query"]["fold"] for r in rows]
    configs = [
        {"name": f"{mode}_trees_{depth}", "mode": mode, "depth": depth}
        for mode in ("base", "compact", "rich")
        for depth in (4, 8)
    ]
    configs.append({"name": "compact_pair_linear", "mode": "compact", "depth": 8, "pairwise": True})
    results = {}
    put(
        ART / "learning/rows.json",
        {
            "rows": [{k: v for k, v in r.items() if k != "features"} for r in rows],
            "feature_names": names,
        },
    )
    for config in configs:
        if stopped or time.perf_counter() >= deadline:
            return None
        outputs = np.full((len(rows), 3), np.nan)
        score = np.full(len(rows), np.nan)
        cols = columns(names, config["mode"])
        for fold in range(4):
            train, val = (
                np.flatnonzero(np.asarray(folds) != fold),
                np.flatnonzero(np.asarray(folds) == fold),
            )
            assert not {rows[i]["query"]["family"] for i in train} & {
                rows[i]["query"]["family"] for i in val
            }
            assert not {
                (rows[i]["query"]["mechanism"], rows[i]["query"]["replica"]) for i in train
            } & {(rows[i]["query"]["mechanism"], rows[i]["query"]["replica"]) for i in val}
            directory = ART / "learning" / config["name"] / str(fold)
            model_path = directory / "model.json"
            if model_path.exists():
                model = load_predictor(model_path)
            else:
                model = Predictor(config).fit(
                    x[train][:, cols], y[train], [rows[i] for i in train], directory
                )
                save_predictor(model_path, model)
            outputs[val], score[val] = model.predict(x[val][:, cols])
        for i, r in enumerate(rows):
            if r["noop"]:
                outputs[i] = 0
                if not config.get("pairwise"):
                    score[i] = 0
        decisions = choose(rows, score)
        result = {
            "config": config,
            "metrics": summary(rows, decisions),
            "decisions": decisions,
            "OOF_mean": outputs.tolist(),
            "OOF_scores": score.tolist(),
        }
        put(ART / "learning" / config["name"] / "result.json", clean(result))
        results[config["name"]] = result["metrics"]
        print({"model": config["name"], "metrics": result["metrics"]}, flush=True)
    for name in ("uniform", "small", "large", "noop"):
        score = [
            0.0
            if r["noop"]
            else derived_seed("R2_UNIFORM", r["key"]) / 2**62
            if name == "uniform"
            else (-1 if name == "small" else 1) * r["features"]["p_resident_parameters"]
            for r in rows
        ]
        decisions = choose(rows, score, noop_only=name == "noop")
        results[name] = summary(rows, decisions)
        put(
            ART / "learning" / name / "result.json",
            {"metrics": results[name], "decisions": decisions},
        )
    return put(
        path,
        {
            "models": results,
            "all_results_exploratory_OOF": True,
            "selection_never_uses_retention": True,
            "final_model_promoted": False,
            "galaxy4_advance_allowed": False,
        },
    )
