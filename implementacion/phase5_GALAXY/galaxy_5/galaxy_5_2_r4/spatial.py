"""Read-only tracing and diagnostic readouts for the R3 organisms."""
from pathlib import Path

import torch

from controls import PositiveGRU
from design import ART as R3, panel as r3_panel
from galaxy50.runtime import fingerprint
from galaxy52.runtime import restore
from neurodev_galaxy2.durability import load_checkpoint, load_json


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
MODES = ("natural", "aligned", "orthogonal")
VIEWS = ("mean", "row", "col")
PAIRS = {"fit": 256, "cal": 128, "test": 512}


def masks(x):
    return x.new_tensor([[1, 1, 1, 1, -1, -1, -1, -1],
                         [1, 1, -1, -1, 1, 1, -1, -1]])


def fresh(q, split, delay, device):
    sample = r3_panel(dict(q, id="R4_SPATIAL_" + q["id"]), "B", split, delay, pairs=PAIRS[split])
    x, y = sample.x.to(device), sample.y[:, -1].to(device)
    assert torch.equal(x[::2, 1:], x[1::2, 1:]) and torch.equal(y[::2], 1-y[1::2])
    return x, y, sample.sha256


def write_intervention(x, q, mode):
    if mode == "natural":
        return x
    if mode not in ("aligned", "orthogonal", "erase"):
        raise ValueError(mode)
    new = x.clone()
    if mode == "erase":
        new[:, 0, :, q["channel"]] = 0
    else:
        assert q["layout"] == "GRID"
        new[:, 0, :, q["channel"]] *= masks(x)[q["rule"] ^ int(mode == "orthogonal")]
    return new


def state_features(state, like):
    values = [state[g][key].flatten(1) for g in sorted(state) for key in sorted(state[g])]
    return torch.cat(values, 1) if values else like.new_zeros(len(like), 1)


def distinct(values):
    dif = values[::2] - values[1::2]
    return int((dif != 0).any(1).sum().item())


def trace(model, x, *, gru=False, guard=False):
    """Capture the exact representation delivered to the real head."""
    state = {}
    retained_write = None
    for i in range(x.shape[1]-1):
        _, state, _ = model(x[:, i], state)
        if i == 0:
            retained_write = state_features(state, x)
    before = state_features(state, x)
    features = dict(input=x[:, 0].flatten(1), write=retained_write, hold=before)
    hooks, capture = [], {}
    if not gru:
        def on_body(module, args, output):
            capture["tokens"] = args[0] + output
        def on_head(module, args):
            capture["mean"] = args[0]
        hooks.append(model.body.register_forward_hook(on_body))
        hooks.append(model.heads["B"].register_forward_pre_hook(on_head))
    try:
        logits, _, _ = model(x[:, -1], state)
    finally:
        for hook in hooks:
            hook.remove()
    if not gru:
        tokens = capture["tokens"]
        assert torch.equal(tokens.mean(1), capture["mean"])
        row, col = masks(x)
        features.update(tokens=tokens.flatten(1), mean=capture["mean"],
                        row=(tokens*row[:, None]).mean(1), col=(tokens*col[:, None]).mean(1))
    interventions = {}
    if guard:
        indices = torch.arange(len(x), device=x.device) ^ 1
        swapped = {g: {k: v[indices] for k, v in items.items()} for g, items in state.items()}
        reset, _, _ = model(x[:, -1], {})
        swap, _, _ = model(x[:, -1], swapped)
        assert torch.equal(reset[::2], reset[1::2])
        assert torch.allclose(swap, logits[indices], rtol=1e-5, atol=1e-5)
        assert torch.equal(swap.argmax(1), logits.argmax(1)[indices])
        interventions = {"reset": reset.argmax(1), "swap": swap.argmax(1)}
    return features, logits.argmax(1), interventions


def fit_ridge(x, labels):
    x = x.double()
    y = (2*labels - 1).double()
    center = x.mean(0)
    z = x - center
    scale = z.square().mean().sqrt().clamp_min(1e-6)
    z = z / scale
    gram = z.T @ z
    gram.diagonal().add_(.01*len(x))
    beta = torch.linalg.solve(gram, z.T @ (y-y.mean())) / scale
    bias = y.mean() - center @ beta
    assert torch.isfinite(beta).all() and torch.isfinite(bias)
    return torch.cat((beta, bias[None]))


def correct(choices, labels):
    return int((choices == labels).sum().item())


def decode(x, reader):
    return (x.double() @ reader[:-1] + reader[-1]) > 0


def score(features, labels, readers, native, interventions):
    record = {k: correct(decode(x, readers[k]), labels) for k, x in features.items()}
    record["fixed_writer"] = correct(decode(features["hold"], readers["write"]), labels)
    record.update(native=correct(native, labels), n=len(labels),
                  write_pairs_distinct=distinct(features["write"]),
                  hold_pairs_distinct=distinct(features["hold"]))
    record.update({key: correct(v, labels) for key, v in interventions.items()})
    if "reset" in interventions:
        assert record["reset"] == len(labels)//2
        assert record["swap"] + record["native"] == len(labels)
    return record


def trained(q, index, device):
    path = R3/"fits"/q["id"]/str(index)/"B/model.json"
    model, checkpoint = restore(path, device=device)
    assert model.active_task == "B" and fingerprint(model) == checkpoint["fingerprint"]
    return model.eval()


def positive(q, device):
    model = PositiveGRU(q).to(device)
    saved = load_checkpoint(R3/"gru_fits"/q["id"]/"model.json", device=device)
    model.load_state_dict(saved["model"])
    assert fingerprint(model) == saved["fingerprint"]
    return model.eval()


def bank_model(q, triple, device):
    model, _ = restore(R3/"fits"/q["id"]/"A/model.json", device=device)
    model.add_task("B", "A")
    model.install("Q1", triple["arms"][1]["row"], seed=triple["init"])
    model.configure("isolate", "B", "Q1")
    model.gates["Q1"].fill_(torch.atanh(torch.tensor(.5)).item())
    return model.eval()


def policies(q):
    decision = load_json(R3/"decisions"/(q["id"]+".json"))["long"]
    keys = ["CONTEXT", "BASE"] if q["layout"] == "GRID" else ["CONTEXT"]
    return {**{k: str(decision[k]) for k in keys}, "NOOP": "-1", "GRU": "gru"}


def models(q, device):
    for sid in sorted(set(policies(q).values())):
        if sid == "gru":
            yield sid, positive(q, device), ("natural",), (1, 2, 4)
        else:
            modes = MODES if q["layout"] == "GRID" else ("natural",)
            yield sid, trained(q, int(sid), device), modes, (1, 2, 4)
    if q["layout"] == "GRID":
        bank = load_json(R3/"banks"/(q["id"]+".json"))
        for i, triple in enumerate(bank["triples"]):
            yield f"bank_{i:02d}", bank_model(q, triple, device), MODES, (2,)
