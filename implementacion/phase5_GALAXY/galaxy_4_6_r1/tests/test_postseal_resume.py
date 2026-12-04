"""Additional delivery test; synthetic tensors only, no campaign outcomes."""
import pytest
import torch
from neurodev_galaxy2.durability import load_checkpoint
from galaxy46r1 import learning as l
from galaxy46r1.common import initialize, put


def test_new_rank_and_mse_exact_resume(tmp_path, monkeypatch):
    initialize()
    rng = torch.Generator().manual_seed(461099)
    rows = [{'context': str(c), 'action': str(a),
             'x': torch.randn(322, generator=rng).tolist(), 'y': .1*a}
            for c in range(3) for a in range(4)]
    monkeypatch.setattr(l, 'training_rows', lambda _: rows)
    monkeypatch.setattr(l, 'TECH', tmp_path/'tech')
    put(tmp_path/'tech/benchmark.json', {'selected': 'cpu'})
    monkeypatch.setattr(l, 'ART', tmp_path/'whole')
    l.fit_models([], lambda: None)
    monkeypatch.setattr(l, 'ART', tmp_path/'resume')
    def interrupt():
        raise RuntimeError('technical interruption after committed checkpoint')
    with pytest.raises(RuntimeError, match='technical interruption'):
        l.fit_models([], interrupt)
    l.fit_models([], lambda: None)
    for k in l.KINDS:
        for s in l.SEEDS:
            a = load_checkpoint(tmp_path/'whole/models'/k/str(s)/'checkpoint.json', device=torch.device('cpu'))
            b = load_checkpoint(tmp_path/'resume/models'/k/str(s)/'checkpoint.json', device=torch.device('cpu'))
            assert a['step'] == b['step'] == 600
            assert all(torch.equal(a['model'][n], b['model'][n]) for n in a['model'])
            assert a['loss'] == b['loss']
