"""Inference only: six immutable R1 predictors, no optimizer or target access."""
from pathlib import Path
import torch
from galaxy46r1.learning import Predictor, SEEDS, KINDS
from galaxy46.construction import features as inherited_features
from neurodev_galaxy2.durability import load_json, load_checkpoint
from neurodev_galaxy2.provenance import file_sha256
from .common import ROOT
from .experiment import result, memory_vector

OLD = ROOT.parent/'galaxy_4_6_r1/artifacts'


def verify_models():
    seal = load_json(OLD/'model_seal.json')
    for p, h in seal['files'].items():
        if file_sha256(Path(p)) != h:
            raise ValueError('historical model changed')
    return seal


def features(parent, action, noop, loader=None):
    loader = (lambda a: result(parent['query'], a, 'probe')) if loader is None else loader
    r, n = loader(action), loader(noop)
    x = inherited_features(parent, action, r, n, 'FUNCTIONAL')
    x += [0.]*10 if action['program'] is None else action['behavior']['vector']
    x += memory_vector(r['memory'])
    if len(x) != 322 or not torch.isfinite(torch.tensor(x)).all():
        raise ValueError('features contract')
    return x


def scores(parent, actions, noop, kind, loader=None):
    if kind not in KINDS:
        raise ValueError(kind)
    x = torch.tensor([features(parent, a, noop, loader) for a in actions])
    values = []
    for s in SEEDS:
        ck = load_checkpoint(OLD/'models'/kind/str(s)/'checkpoint.json', device=torch.device('cpu'))
        m = Predictor(s); m.load_state_dict(ck['model'])
        with torch.no_grad():
            values.append(m((x-ck['mean'])/ck['std']))
    return torch.stack(values).mean(0).tolist()
