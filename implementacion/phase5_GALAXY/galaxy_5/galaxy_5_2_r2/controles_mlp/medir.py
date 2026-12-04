"""Controles externos fijos para la tarea B de GALAXY.5.2-R2."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import torch
from torch import nn
from galaxy52.training import measure
from galaxy50.runtime import fingerprint
from galaxy52r2.auditor import PositiveGRU, outer
from galaxy52r2.common import OUT, design, initialize_worker, seed, settings
from galaxy52r2.data import panel
from galaxy52r2.statistics import interval
from galaxy52r2.training import fit
from neurodev_galaxy2.durability import load_checkpoint, load_json

HERE = Path(__file__).resolve().parent
DELAYS = (1, 2, 4)
POLICIES = ('RAW_BASE', 'LIBRARY_BASE', 'SHUFFLED_BASE')


class WindowMLP(nn.Module):
    def __init__(self, query, window, parameter_budget):
        super().__init__()
        self.query, self.window, self.active_task = query, window, 'B'
        channels = 48 if query['layout'] == 'SET' else 384
        features = channels * window
        self.width = max(1, round((parameter_budget - 2) / (features + 3)))
        with torch.random.fork_rng():
            torch.manual_seed(seed(query['id'], 'mlp_control_v1', window))
            self.classifier = nn.Sequential(nn.Linear(features, self.width),
                                            nn.ReLU(), nn.Linear(self.width, 2))

    def description(self):
        return dict(schema='FIXED_WINDOW_MLP_V1', query=self.query,
                    window=self.window, width=self.width)

    def forward(self, tokens, state=None):
        current = tokens.mean(1) if self.query['layout'] == 'SET' else tokens.flatten(1)
        if self.window == 1:
            return self.classifier(current), {'public': {}, 'private': {}}, 1
        history = (state or {}).get('public', {}).get('history')
        if history is None:
            history = current.new_zeros(current.shape[0], self.window - 1, current.shape[1])
        frames = torch.cat((history, current.unsqueeze(1)), dim=1)
        return self.classifier(frames.flatten(1)), {'public': {'history': frames[:, 1:]}, 'private': {}}, 1


def size(model):
    return sum(p.numel() for p in model.parameters())


def counts(model, panels):
    return {str(d): measure(model, 'B', p)['intact']['final_correct']
            for d, p in panels.items()}


def run(query):
    qid = query['id']
    result = load_json(OUT / 'contexts' / (qid + '.json'))
    checkpoint = load_checkpoint(OUT / 'positive_controls' / qid / 'checkpoint.json',
                                 device=torch.device('cpu'))
    gru = PositiveGRU(query)
    gru.load_state_dict(checkpoint['model'])
    cfg = settings()
    panels = {d: outer(query, 'B', d) for d in DELAYS}
    per_model = {'GRU': counts(gru, panels)}
    source_gru = result['positive']
    assert fingerprint(gru) == source_gru['fit']['fingerprint']
    assert size(gru) == source_gru['parameters']
    assert all(per_model['GRU'][str(d)] == source_gru['metrics'][str(d)]['intact']['final_correct']
               for d in DELAYS)
    for policy in POLICIES:
        values = result['candidates'][result['selected'][policy]]
        per_model[policy] = {str(d): values[str(d)]['intact']['final_correct'] for d in DELAYS}
    training = {d: panel(query, 'B', 'train', d) for d in (1, 2)}
    inner = {d: panel(query, 'B', 'inner', d) for d in (1, 2)}
    details = {}
    for window in (1, 3):
        name = 'MLP' + str(window)
        model = WindowMLP(query, window, size(gru))
        trained = fit(model, 'B', training[1], inner, updates=cfg['updates'],
                      stream=seed(qid, 'B_stream'), directory=HERE/'checkpoints'/qid/name,
                      alternate=training[2])
        assert trained['status'] == 'COMPLETE' and trained['updates'] == 2048
        per_model[name] = counts(model, panels)
        details[name] = dict(width=model.width, parameters=size(model), fit=trained)
    assert all(v == cfg['outer_pairs'] for v in per_model['MLP1'].values())
    assert per_model['MLP3']['4'] == cfg['outer_pairs']
    record = dict(query=query, gru_parameters=size(gru), mlps=details, counts=per_model,
                  outer_sha256={d: p.sha256 for d, p in panels.items()})
    print(qid, per_model['MLP3'], flush=True)
    return record


def main():
    queries = design('EVAL')
    with ProcessPoolExecutor(max_workers=8, initializer=initialize_worker) as pool:
        records = list(pool.map(run, queries))
    summary = {}
    for layout in ('SET', 'GRID'):
        subset = [r for r in records if r['query']['layout'] == layout]
        assert len(subset) == 16
        summary[layout] = {}
        for key, delays in [('primary', (1, 2)), ('delay4', (4,))]:
            values = {model: [sum(r['counts'][model][str(d)] for d in delays) for r in subset]
                      for model in subset[0]['counts']}
            denom = 2 * settings()['outer_pairs'] * len(delays)
            stats = {model: interval(v, denom, tag=(layout, key, model)) for model, v in values.items()}
            contrasts = {model: interval([a - b for a, b in zip(values['LIBRARY_BASE'], v)],
                                         denom, tag=('library_diff', layout, key, model))
                         for model, v in values.items() if model != 'LIBRARY_BASE'}
            summary[layout][key] = dict(models=stats, library_minus=contrasts)
    tmp = HERE / 'resultados.tmp'
    tmp.write_text(json.dumps(dict(contexts=records, summary=summary), indent=2)+'\n')
    tmp.replace(HERE/'resultados.json')


if __name__ == '__main__':
    main()
