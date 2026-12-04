"""Exact opposite-label twins: the final observation alone contains no answer."""
import hashlib
from dataclasses import dataclass
import torch
from galaxy2_r14.core import LinearAnchor
from neurodev_galaxy2.arena import Mechanism, MechanisticDataset, ArenaSplit
from .common import seed, settings

@dataclass
class Panel:
    x: torch.Tensor  # episodes, calls, tokens, channels
    y: torch.Tensor  # episodes, calls; -1 denotes an unsupervised write/delay
    paired: bool
    role: str

    @property
    def sha256(self):
        h = hashlib.sha256()
        for t in (self.x, self.y):
            h.update(str((t.dtype, tuple(t.shape))).encode())
            h.update(t.contiguous().numpy().tobytes())
        return h.hexdigest()

    def tensors(self, device):
        return self.x.to(device), self.y.to(device)

def _paired(q, role, pairs, delay=1):
    if delay not in (1, 2, 4):
        raise ValueError('delay')
    g = torch.Generator().manual_seed(seed(q['id'], 'paired', role, delay))
    x = .5 * torch.randn(pairs, delay+1, 8, 48, generator=g)
    # Stage markers never encode the answer. The cue channel is blank later.
    x[:, 1:, :, 0] = 0
    x[:, :, :, 47] = 0
    x[:, 0, :, 47], x[:, -1, :, 47] = 1, -1
    x = x.repeat_interleave(2, 0)
    bit = torch.arange(2*pairs) % 2
    cue = (2*bit-1).float()
    x[:, 0, :, 0] = cue[:, None]
    if q['layout'] == 'GRID':
        x[:, 0, 4:, 0] *= -1  # zero global mean; position matters
    elif q['layout'] != 'SET':
        raise ValueError('layout')
    y = torch.full((2*pairs, delay+1), -1, dtype=torch.long)
    y[:, -1] = bit
    return Panel(x.contiguous(), y, True, role)

def _local(q, task, role):
    ds = LinearAnchor(seed(q['id'], task, 'data'), 'g52_'+role,
                      2048 if role in ('train', 'recovery') else 1024, q['layout'])
    x, y, _ = ds.device_tensors(torch.device('cpu'))
    return Panel(x[:, None], y[:, None], False, role)

def _original(q, role):
    split = {'train': ArenaSplit.SEARCH_TRAIN, 'inner': ArenaSplit.SEARCH_INNER,
             'recovery': ArenaSplit.FRESH_RECOVERY, 'outer': ArenaSplit.LOCKED_SELECT}[role]
    ds = MechanisticDataset(Mechanism(q['layout']+'_EPISODIC'), split,
                            seed=seed(q['id'], 'original'), examples=4096 if role == 'train' else 1024)
    x, y, _ = ds.tensors()
    return Panel(x.reshape(-1, 2, 8, 48), y.reshape(-1, 2), False, role)

def panel(q, task, role, delay=1):
    if role not in ('train', 'inner', 'recovery'):
        raise ValueError('worker cannot request external panel')
    if task == 'B':
        n = settings()['train_pairs' if role != 'inner' else 'inner_pairs']
        return _paired(q, role, n, delay)
    if task in ('A', 'C'):
        return _local(q, task, role)
    if task == 'O':
        return _original(q, role)
    raise ValueError('task')
