import torch
from galaxy2_r14.core import LinearAnchor
from galaxy4r1.programs import root, row_for, check
from galaxy4r1.runtime import Carrier
from neurodev_galaxy2.arena import Mechanism, MechanisticDataset, ArenaSplit
from neurodev_galaxy2.contracts import SearchStratum
from .common import seed


def panels(q, train_n=4096, outer=False):
    roles = [('a_train', 2048), ('a_qual', 1024)]
    if outer:
        roles.append(('a_eval', 1024))
    d = {r: LinearAnchor(seed(q['id'], 'A_data'), r, n, q['layout']) for r, n in roles}
    roles = [('b_train', ArenaSplit.SEARCH_TRAIN), ('b_qual', ArenaSplit.SEARCH_INNER)]
    if outer:
        roles.append(('b_eval', ArenaSplit.POSTFREEZE_ECOLOGY))
    for role, split in roles:
        d[role] = MechanisticDataset(Mechanism(q['mechanism']), split,
            seed=seed(q['id'], 'B_data'), examples=train_n if role == 'b_train' else 1024)
    return d


def fresh_root(q, role):
    rng = torch.Generator().manual_seed(seed(q['id'], role))
    for attempt in range(2000):
        try:
            g = root(rng, q['layout'], SearchStratum.CROSS_CALL_STATE, 768, 'G0')
            row = row_for(g, lineage=q['id'], origin={'role': role, 'attempt': attempt})
            check(row, 768)
            return row
        except (ValueError, TypeError):
            continue
    raise RuntimeError('root attempts exhausted')


def initial(q, p):
    return Carrier(seed(q['id'], 'host'), layout=q['layout']).install(
        'P', p, seed=seed(q['id'], 'P'))

