from __future__ import annotations

from collections import Counter
from itertools import product

import torch
from galaxy35r1.catalog import temporal_probe
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.generation import GeneKind
from galaxy2_r14.core import verified_from

from .common import ART, LAYOUTS, put, seed, settings
from .programs import capacity_root, row_for, check_resources


def design():
    rows = []
    for li, pool, root in product(range(3), range(2), range(6)):
        rows.append({'id': f'g4_{LAYOUTS[li]}_{pool}_{root}', 'layout': LAYOUTS[li],
                     'pool_type': ('mixed', 'matched')[pool], 'root': root,
                     'fold': root//2, 'pilot': root < 2,
                     'p_category': ('stateless', 'read_only', 'temporal')[(root+li+pool)%3],
                     'p_parameters': (768, 1536)[(root+li+pool)%2],
                     'target': None if pool == 0 else (768, 1536)[(root+li)%2]})
    return rows


def prepare():
    path = ART/'catalog.json'
    if path.exists():
        return load_json(path)
    blocks, seen, rejections = [], set(), Counter()
    # Known exact hashes are excluded from the new root cohort, not read as labels.
    for historical in (ART.parent.parent/'galaxy_3_5/revisions/r2/artifacts/catalog.json',):
        if historical.exists():
            for b in load_json(historical)['blocks']:
                seen.update(r['program_sha256'] for r in b['members'])
    for b in design():
        rng = torch.Generator().manual_seed(seed('parent_root', b['id']))
        category = b['p_category']
        stratum = SearchStratum.STATELESS if category == 'stateless' else SearchStratum.CROSS_CALL_STATE
        for attempt in range(50000):
            try:
                g = capacity_root(rng, b['layout'], stratum, b['p_parameters'])
                if len(g.genes) < 4:
                    raise ValueError('short root')
                writes = any(x.kind == GeneKind.WRITE_STATE for x in g.genes)
                reads = any(x.kind in (GeneKind.ADD_STATE, GeneKind.MULTIPLY_STATE) for x in g.genes)
                if category == 'read_only' and (writes or not reads):
                    raise ValueError('read category')
                if category == 'temporal' and not writes:
                    raise ValueError('write category')
                row = row_for(g, lineage=b['id'], origin='new_parent_root')
                check_resources(row, parameter_target=b['p_parameters'])
                if row['program_sha256'] in seen:
                    raise ValueError('known or duplicate root')
                probe = temporal_probe(verified_from(row))
                if category == 'temporal' and not probe['temporal_transport']:
                    raise ValueError('no temporal transport')
                if category == 'read_only' and min(x['injected_reset_rms'] for x in probe['measurements'])<1e-4:
                    raise ValueError('no state sensitivity')
            except (ValueError, TypeError, FloatingPointError) as e:
                rejections[str(e)] += 1
                continue
            row.update(proposal_index=attempt, temporal_probe=probe)
            blocks.append({**b, 'P': row})
            seen.add(row['program_sha256'])
            print(f'catalog {len(blocks)}/36', flush=True)
            break
        else:
            raise RuntimeError('outcome-blind root factory exhausted')
    return put(path, {'blocks': blocks, 'rejections': dict(rejections),
                      'namespace': settings()['namespace'], 'outcomes_used': False})


def queries(block, *, discovery=False):
    mechanisms = settings()['pilot_mechanisms'][block['layout']]
    if discovery:
        return [{'block': block['id'], 'layout': block['layout'], 'mechanism': mechanisms[block['root']%2],
                 'init': 0, 'q_site': 'PRE_BODY', 'role': 'discovery'}]
    return [{'block': block['id'], 'layout': block['layout'], 'mechanism': m, 'init': i,
             'q_site': s, 'role': 'transfer'}
            for m, i, s in product(mechanisms, range(2), ('PRE_BODY', 'POST_BODY'))]


def query_key(q, parent=False):
    names = ('block', 'role', 'mechanism', 'init') + (() if parent else ('q_site',))
    return '__'.join(str(q[n]) for n in names)


def seeds(q):
    return {'data': seed(q['block'], q['role'], q['mechanism'], 'data'),
            'host': seed(q['block'], q['role'], q['mechanism'], q['init'], 'host'),
            'A': seed(q['block'], q['role'], q['mechanism'], q['init'], 'A'),
            'B': seed(q['block'], q['role'], q['mechanism'], q['init'], 'B')}
