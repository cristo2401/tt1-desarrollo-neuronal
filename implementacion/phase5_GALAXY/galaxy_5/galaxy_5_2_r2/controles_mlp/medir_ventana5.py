"""Compara dos alineaciones causales de cinco observaciones con los resultados históricos."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from torch import nn

from galaxy52r2.auditor import outer
from galaxy52r2.common import design, initialize_worker, seed, settings
from galaxy52r2.data import panel
from galaxy52r2.statistics import interval
from galaxy52r2.training import fit
from medir import DELAYS, HERE, counts, size


class FullHistoryMLP(nn.Module):
    def __init__(self, query, alignment, width):
        super().__init__()
        self.query, self.active_task = query, 'B'
        self.alignment, self.width = alignment, width
        channels = 48 if query['layout'] == 'SET' else 384
        with torch.random.fork_rng():
            torch.manual_seed(seed(query['id'], 'mlp_full_history_shared_v1'))
            self.classifier = nn.Sequential(nn.Linear(5 * channels, width),
                                            nn.ReLU(), nn.Linear(width, 2))

    def description(self):
        return dict(schema='MLP_FIVE_FRAMES_V1', query=self.query, width=self.width,
                    alignment=self.alignment)

    def encode(self, tokens, state):
        current = tokens.mean(1) if self.query['layout'] == 'SET' else tokens.flatten(1)
        frame = current.unsqueeze(1)
        previous = (state or {}).get('public', {}).get('history')
        history = frame if previous is None else torch.cat((previous[:, -4:], frame), dim=1)
        padding = current.new_zeros(current.shape[0], 5 - history.shape[1], current.shape[-1])
        slots = (padding, history) if self.alignment == 'consulta' else (history, padding)
        return torch.cat(slots, dim=1).flatten(1), history

    def forward(self, tokens, state=None):
        features, history = self.encode(tokens, state)
        return self.classifier(features), {'public': {'history': history}, 'private': {}}, 1


def verify_input(model, data):
    tokens = data.x[:8]
    state = {}
    for t in range(tokens.shape[1]):
        features, history = model.encode(tokens[:, t], state)
        state = {'public': {'history': history}}
    raw = tokens.mean(2) if model.query['layout'] == 'SET' else tokens.flatten(2)
    assert raw.shape[1] == 5 and torch.equal(features, raw.flatten(1))
    assert torch.equal(raw[::2, 1:], raw[1::2, 1:])
    assert (raw[::2, 0] != raw[1::2, 0]).any(-1).all()


def run(old):
    q = old['query']
    training = {d: panel(q, 'B', 'train', d) for d in (1, 2)}
    inner = {d: panel(q, 'B', 'inner', d) for d in (1, 2)}
    external = {d: outer(q, 'B', d) for d in DELAYS}
    hashes = {str(d): p.sha256 for d, p in external.items()}
    assert hashes == old['outer_sha256']
    results, details = {}, {}
    for align in ('consulta', 'inicio'):
        model = FullHistoryMLP(q, align, old['mlps']['MLP3']['width'])
        verify_input(model, external[4])
        trained = fit(model, 'B', training[1], inner, updates=settings()['updates'],
                      stream=seed(q['id'], 'B_stream'), alternate=training[2],
                      directory=HERE/'checkpoints'/q['id']/('MLP5_'+align))
        assert trained['status'] == 'COMPLETE' and trained['updates'] == 2048
        results[align] = counts(model, external)
        details[align] = dict(parameters=size(model), width=model.width, fit=trained)
    print(q['id'], results, flush=True)
    return dict(query=q, counts=results, mlps=details, outer_sha256=hashes)


def main():
    old = json.loads((HERE/'resultados.json').read_text())['contexts']
    assert [r['query'] for r in old] == design('EVAL')
    with ProcessPoolExecutor(max_workers=8, initializer=initialize_worker) as pool:
        records = list(pool.map(run, old))
    summary = {}
    for layout in ('SET', 'GRID'):
        summary[layout] = {}
        for group, delays in [('primary', (1, 2)), ('delay4', (4,))]:
            values = {}
            for base, new in zip(old, records, strict=True):
                assert base['query'] == new['query']
                if new['query']['layout'] != layout:
                    continue
                for name, result in {**base['counts'], **new['counts']}.items():
                    values.setdefault(name, []).append(sum(result[str(d)] for d in delays))
            assert all(len(v) == 16 for v in values.values())
            denom = len(delays) * 2 * settings()['outer_pairs']
            stats = {name: interval(v, denom, tag=(layout, group, name))
                     for name, v in values.items()}
            pairs = [(a,b) for a in ('inicio','consulta') for b in ('MLP3','LIBRARY_BASE','GRU')]
            pairs.append(('inicio','consulta'))
            contrasts = {f'{a}_menos_{b}': interval([x-y for x,y in zip(values[a],values[b])],
                           denom, tag=(layout, group, a, b)) for a,b in pairs}
            summary[layout][group] = dict(models=stats, contrasts=contrasts)
    path = HERE/'resultados_ventana5.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(contexts=records,summary=summary),indent=2)+'\n')
    tmp.replace(path)


if __name__ == '__main__':
    main()
