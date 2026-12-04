"""Same G1/M1 physics; state-transmission stratification, not a human memory motif."""
from collections import Counter
import torch
from galaxy4r1.programs import root, mutate, row_for, check
from galaxy46r2.behavior import descriptor
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.durability import load_json
from .common import ART, put, seed, settings, resource_guard

def pool(q):
    path = ART/'pools'/f"{q['id']}.json"
    if path.exists():
        return load_json(path)
    bank, rejects = {}, Counter()
    for attempt in range(settings()['bank_attempts']):
        if attempt % 128 == 0:
            resource_guard(ART)
        rng = torch.Generator().manual_seed(seed(q['id'], 'factory', attempt))
        try:
            genome = root(rng, q['layout'], SearchStratum.CROSS_CALL_STATE, 768, 'G1')
            edits = []
            for _ in range((0, 1, 2, 4)[attempt % 4]):
                genome, tr = mutate(genome, rng, 'G1', 'M1'); edits.append(tr)
            row = row_for(genome, lineage=q['id'], origin=dict(attempt=attempt, edits=edits))
            check(row)
            h = row['program_sha256']
            if h in bank:
                rejects['duplicate'] += 1
                continue
            b = descriptor(row)
            bank[h] = dict(id=h, program=row, behavior=b)
        except (ValueError, TypeError, FloatingPointError) as e:
            rejects[type(e).__name__+':'+str(e)] += 1
        if len(bank) == settings()['bank_size']:
            break
    ordered = [bank[h] for h in sorted(bank)]
    if len(ordered) != settings()['bank_size']:
        raise RuntimeError('factory exhausted')
    live = [i for i, a in enumerate(ordered) if a['behavior']['live']]
    if len(live) < settings()['menu_live']:
        return put(path, dict(query=q, bank=ordered, live_count=len(live), attempts=attempt+1,
                              rejected=dict(rejects), selected_indices=[], inclusion_probabilities={},
                              menu=[dict(id='NOOP', program=None)],
                              failure='INSUFFICIENT_LIVE_PROGRAMS', missing_planned_candidates=8))
    rng = torch.Generator().manual_seed(seed(q['id'], 'menu'))
    selected = [live[i] for i in torch.randperm(len(live), generator=rng)[:4].tolist()]
    rest = [i for i in range(len(ordered)) if i not in selected]
    selected += [rest[i] for i in torch.randperm(len(rest), generator=rng)[:4].tolist()]
    # Marginal inclusion probabilities for the two-stage sample, including overlap.
    prob_live = 4/len(live) + (1-4/len(live))*4/124
    probabilities = {a['id']: prob_live if i in live else 4/124 for i, a in enumerate(ordered)}
    return put(path, dict(query=q, bank=ordered, live_count=len(live), attempts=attempt+1,
                         rejected=dict(rejects), selected_indices=selected,
                         inclusion_probabilities=probabilities,
                         menu=[dict(id='NOOP', program=None)]+[ordered[i] for i in selected]))
