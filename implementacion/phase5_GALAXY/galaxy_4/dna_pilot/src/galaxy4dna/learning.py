import copy
import time
import torch
from torch import nn
from torch.nn import functional as F
from neurodev_galaxy2.durability import load_json, save_checkpoint, load_checkpoint
from .common import ART, TECH, seed, settings, digest, utility, put
from .construction import action_features
from .experiment import arm_job, path_for


class Policy(nn.Module):
    def __init__(self, action_dim, context_dim, initialization):
        super().__init__()
        self.action_dim, self.context_dim = action_dim, context_dim
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(initialization)
            self.prior = nn.Sequential(nn.Linear(action_dim, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1))
            self.residual = nn.Sequential(nn.Linear(action_dim + context_dim, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1)) if context_dim else None
            if self.residual is not None:
                nn.init.zeros_(self.residual[-1].weight)
                nn.init.zeros_(self.residual[-1].bias)

    def forward(self, a, c):
        y = self.prior(a).squeeze(-1)
        return y if self.residual is None else y + self.residual(torch.cat((a, c), -1)).squeeze(-1)

    def freeze_prior(self):
        for p in self.prior.parameters():
            p.requires_grad_(False)


def model_path(profile, policy_seed, kind):
    return ART / 'policies' / profile / str(policy_seed) / kind / 'checkpoint.json'


def snapshot(model):
    return {'action_dim': model.action_dim, 'context_dim': model.context_dim,
            'model': model.state_dict()}


def from_snapshot(s, device='cpu'):
    m = Policy(s['action_dim'], s['context_dim'], 0).to(device)
    m.load_state_dict(s['model'])
    if m.context_dim:
        m.freeze_prior()
    return m


def load_policy(profile, policy_seed, kind, device='cpu'):
    return from_snapshot(load_checkpoint(model_path(profile, policy_seed, kind), device=torch.device(device)), device)


def tensors(parent, device='cpu'):
    a = torch.tensor([action_features(x) for x in parent['menu']['actions']], dtype=torch.float32, device=device)
    c = torch.tensor(parent['context'], dtype=torch.float32, device=device).expand(len(a), -1)
    return a, c


def distribution(model, a, c):
    pi = torch.softmax(model(a, c) / settings()['temperature'], 0)
    return (1 - settings()['exploration']) * pi + settings()['exploration'] / len(pi)


def fit_supervised(model, rows, path, *, steps, identity, check_stop=lambda: None):
    device = next(model.parameters()).device
    x = torch.tensor([r['action_features'] for r in rows], device=device)
    c = torch.tensor([r['context'] for r in rows], device=device)
    y = torch.tensor([10 * r['utility'] for r in rows], device=device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
        lr=settings()['policy_lr'], weight_decay=settings()['policy_weight_decay'], foreach=False)
    step, elapsed = 0, 0.
    if path.exists():
        s = load_checkpoint(path, device=device)
        if s['identity'] != identity:
            raise ValueError('supervised checkpoint identity')
        model.load_state_dict(s['model'])
        optimizer.load_state_dict(s['optimizer'])
        step, elapsed = s['step'], s['seconds']
    start = time.perf_counter()
    for step in range(step + 1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(x, c), y)
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite supervised policy')
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
        optimizer.step()
        if step % 25 == 0 or step == steps:
            save_checkpoint(path, {**snapshot(model), 'optimizer': optimizer.state_dict(),
                'step': step, 'seconds': elapsed + time.perf_counter() - start,
                'identity': identity, 'training_mse': float(loss.detach()), 'torch_rng': torch.get_rng_state()})
            check_stop()
    return model


def labelled_row(parent, action_index, result, noop, profile):
    return {'context_id': parent['query']['id'], 'action_index': action_index,
            'context': parent['context'], 'action_features': action_features(parent['menu']['actions'][action_index]),
            'utility': utility(result, noop, profile), 'failure': result.get('failure')}


def fit_initial(parents, observations, profile, policy_seed, device, check_stop):
    rows = []
    for p in parents:
        q = p['query']; menu = p['menu']['actions']
        noop = load_json(path_for(q, menu[0])[0] / 'result.json')
        # NOOP is an observed zero-return baseline, not another sampled example.
        rows.append(labelled_row(p, 0, noop, noop, profile))
        for i in observations[q['id']]['indices']:
            result = load_json(path_for(q, menu[i])[0] / 'result.json')
            rows.append(labelled_row(p, i, result, noop, profile))
    ad, cd = len(rows[0]['action_features']), len(rows[0]['context'])
    global_model = Policy(ad, 0, seed('policy', profile, policy_seed)).to(device)
    global_model = fit_supervised(global_model, rows, model_path(profile, policy_seed, 'GLOBAL'), steps=settings()['policy_steps'],
        identity={'kind': 'GLOBAL', 'rows': digest(rows), 'profile': profile, 'seed': policy_seed}, check_stop=check_stop)
    model = Policy(ad, cd, seed('contextual_policy', profile, policy_seed)).to(device)
    model.prior.load_state_dict(global_model.prior.state_dict()); model.freeze_prior()
    fit_supervised(model, rows, model_path(profile, policy_seed, 'SUP'), steps=settings()['policy_steps'],
        identity={'kind': 'SUP', 'rows': digest(rows), 'profile': profile, 'seed': policy_seed}, check_stop=check_stop)
    return rows


def fit_reward(parents, initial_rows, profile, policy_seed, device, pool, check_stop):
    model = load_policy(profile, policy_seed, 'SUP', device)
    reference = copy.deepcopy(model)
    for p in reference.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
        lr=settings()['policy_lr'], weight_decay=settings()['policy_weight_decay'], foreach=False)
    path = model_path(profile, policy_seed, 'RL')
    identity = {'profile': profile, 'seed': policy_seed, 'initial_rows': digest(initial_rows),
                'parents': [p['query']['id'] for p in parents], 'episodes': settings()['rl_episodes']}
    done, history, elapsed = 0, [], 0.
    if path.exists():
        s = load_checkpoint(path, device=device)
        if s['identity'] != identity:
            raise ValueError('RL checkpoint identity')
        model.load_state_dict(s['model']); optimizer.load_state_dict(s['optimizer'])
        done, history, elapsed = s['episodes'], s['history'], s['seconds']
    start = time.perf_counter()
    batch = settings()['rl_batch']
    tables = [tensors(p, device) for p in parents]
    for offset in range(done, settings()['rl_episodes'], batch):
        check_stop()
        decisions, logps, kls, entropies, baselines, jobs = [], [], [], [], [], []
        for episode in range(offset, offset + batch):
            # Balanced cyclic task exposure; order fixed independently of reward.
            ix = (episode + policy_seed) % len(parents)
            p = parents[ix]; a, c = tables[ix]
            probs = distribution(model, a, c)
            with torch.no_grad():
                refprobs = distribution(reference, a, c)
                baseline = (probs.detach() * reference(a, c)).sum()
            rng = torch.Generator().manual_seed(seed('action', profile, policy_seed, episode))
            index = int(torch.multinomial(probs.detach().cpu(), 1, generator=rng))
            logps.append(probs[index].log())
            kls.append((probs * (probs.log() - refprobs.log())).sum())
            entropies.append(-(probs * probs.log()).sum()); baselines.append(baseline)
            decisions.append({'episode': episode, 'context_id': p['query']['id'], 'parent_index': ix,
                              'action_index': index, 'probability': float(probs[index].detach()),
                              'action_id': p['menu']['actions'][index]['id']})
            jobs.append((p['query'], p['menu']['actions'][index], None))
        batchpath = path.parent / f'decisions_{offset:03d}.json'
        put(batchpath, {'identity': identity, 'decisions': decisions})
        # Duplicate queries are dispatched once; every logical episode remains logged.
        unique = {str(path_for(*j)[0]): j for j in jobs}
        results = list(pool.map(arm_job, unique.values()))
        bypath = {str(path_for(*j)[0]): r for j, r in zip(unique.values(), results)}
        targets = []
        for d, job in zip(decisions, jobs):
            p = parents[d['parent_index']]
            noop = load_json(path_for(p['query'], p['menu']['actions'][0])[0] / 'result.json')
            row = labelled_row(p, d['action_index'], bypath[str(path_for(*job)[0])], noop, profile)
            history.append({**d, 'label': row})
            targets.append(10 * row['utility'])
        advantage = torch.tensor(targets, device=device) - torch.stack(baselines)
        loss = -(torch.stack(logps) * advantage.detach()).mean()
        loss += settings()['policy_kl'] * torch.stack(kls).mean() - settings()['policy_entropy'] * torch.stack(entropies).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite RL loss')
        optimizer.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True); optimizer.step()
        save_checkpoint(path, {**snapshot(model), 'optimizer': optimizer.state_dict(), 'identity': identity,
            'episodes': offset + batch, 'history': history, 'seconds': elapsed + time.perf_counter() - start,
            'last_loss': float(loss.detach()), 'torch_rng': torch.get_rng_state(),
            'sampling_rng': 'stateless per episode derived seed'})
        print(f'RL {profile} seed={policy_seed} episodes={offset+batch}/96', flush=True)
    equal = load_policy(profile, policy_seed, 'SUP', device)
    rows = initial_rows + [r['label'] for r in history]
    fit_supervised(equal, rows, model_path(profile, policy_seed, 'SUP_EQUAL'), steps=settings()['policy_steps'],
        identity={'kind': 'SUP_EQUAL', 'rows': digest(rows), 'profile': profile, 'seed': policy_seed}, check_stop=check_stop)
