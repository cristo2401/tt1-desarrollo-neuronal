"""An exhaustive one-edit typed neighborhood, not a catalog of human mechanisms."""
from collections import Counter
import torch
from neurodev_galaxy2.generation import Gene, GeneKind, ProgramGenome, WIDTHS, _allowed_kinds
from neurodev_galaxy2.contracts import SearchStratum
from galaxy4.programs import apply_edit
from galaxy4r1.programs import Genome, root, row_for, check
from .common import seed, digest, settings

KINDS = tuple(GeneKind)
FAMILIES = ('KEEP', 'INSERT', 'DELETE', 'REPLACE', 'NOOP')


def design(split):
    n = settings()[split + '_blocks']
    return [{'id': f'{split}_{layout}_{m}_{i}', 'split': split, 'layout': layout,
             'mechanism': mechanism, 'replica': i}
            for layout, mechanisms in settings()['pilot_mechanisms'].items()
            for m, mechanism in enumerate(mechanisms) for i in range(n // 6)]


def fresh_root(q, role):
    rng = torch.Generator().manual_seed(seed('root', q['id'], role))
    for attempt in range(2000):
        try:
            g = root(rng, q['layout'], SearchStratum.CROSS_CALL_STATE, 768, 'G0')
            r = row_for(g, lineage=q['id'], origin={'role': role, 'attempt': attempt})
            check(r, 768)
            return r
        except (ValueError, TypeError):
            continue
    raise RuntimeError('outcome-blind root generation exhausted')


def genes_for(g):
    for kind in _allowed_kinds(g.stratum, g.layout):
        if kind == GeneKind.SHIFT:
            values = (-2, -1, 1, 2)
        elif kind == GeneKind.SHIFT_Y:
            values = (-1, 1)
        elif kind == GeneKind.LINEAR:
            values = WIDTHS
        elif kind in (GeneKind.ADD_SKIP, GeneKind.MULTIPLY_SKIP, GeneKind.PAIR_DOT):
            values = (1, 2, 3, 4)
        else:
            values = (0,)
        for v in values:
            yield Gene(kind, v)


def reconstruct(source, edit):
    g = ProgramGenome.from_dict(source['genome'])
    if edit is not None:
        g = apply_edit(g, edit)
    r = row_for(Genome.legacy(g), lineage=source['lineage'], origin={'edit': edit})
    check(r)
    return r


def enumerate_actions(source):
    g = ProgramGenome.from_dict(source['genome'])
    edits = [None]
    for family in ('INSERT', 'DELETE', 'REPLACE'):
        if family == 'DELETE' and len(g.genes) <= 1:
            continue
        for i in range(len(g.genes) + int(family == 'INSERT')):
            for gene in ([None] if family == 'DELETE' else genes_for(g)):
                edits.append({'family': family, 'index': i,
                              'gene': None if gene is None else gene.to_dict()})
    programs, rejected, seen = [], Counter(), set()
    for edit in edits:
        try:
            row = reconstruct(source, edit)
            if row['program_sha256'] in seen:
                rejected['duplicate_physical_program'] += 1
                continue
            seen.add(row['program_sha256'])
            programs.append({'program': row, 'edit': edit})
        except (ValueError, TypeError) as e:
            rejected[str(e)] += 1
    actions = [{'action': 'NOOP', 'program': None, 'edit': None,
                'site': 'PRE_BODY', 'plasticity': 'ALL'}]
    for p in programs:
        for site in ('PRE_BODY', 'POST_BODY'):
            for mode in ('ALL', 'Q_ONLY'):
                actions.append({'action': 'ADD_Q', **p, 'site': site, 'plasticity': mode})
    for a in actions:
        a['id'] = digest({k: a[k] for k in ('action', 'edit', 'site', 'plasticity')})
    return {'actions': actions, 'rejections': dict(rejected), 'raw_edits': len(edits),
            'unique_programs': len(programs), 'source_hash': source['program_sha256']}


def program_features(row):
    if row is None:
        return [0.] * (2 * len(KINDS) + 6)
    genes = row['genome']['genes']
    hist = [sum(g['kind'] == k.value for g in genes) / 16 for k in KINDS]
    ordered = [sum((i + 1) * (g['kind'] == k.value) for i, g in enumerate(genes)) / 136 for k in KINDS]
    c = row['cost']
    return hist + ordered + [len(genes) / 16,
        c['resident_parameters'] / 3072, c['forward_macs_per_example'] / 250000,
        c['persistent_state_bytes_per_example'] / 65536,
        c['peak_activation_bytes_per_example'] / 4194304,
        sum(g['value'] for g in genes if g['kind'] == 'LINEAR') / 32]


def action_features(a):
    e = a['edit']
    family = 'NOOP' if a['action'] == 'NOOP' else ('KEEP' if e is None else e['family'])
    gene = None if e is None else e['gene']
    return program_features(a['program']) + [float(family == f) for f in FAMILIES] + [
        0. if e is None else e['index'] / 16,
        0. if gene is None else gene['value'] / 48,
        float(a['site'] == 'POST_BODY'), float(a['plasticity'] == 'Q_ONLY')
    ] + [float(gene is not None and gene['kind'] == k.value) for k in KINDS]


def validate_action(source, a):
    if a['site'] not in ('PRE_BODY', 'POST_BODY') or a['plasticity'] not in ('ALL', 'Q_ONLY'):
        raise ValueError('action contract')
    if a['action'] == 'NOOP':
        if a['program'] is not None or a['edit'] is not None or a['plasticity'] != 'ALL':
            raise ValueError('noncanonical NOOP')
    elif a['action'] == 'ADD_Q':
        r = reconstruct(source, a['edit'])
        if r['program_sha256'] != a['program']['program_sha256'] or r['cost'] != a['program']['cost']:
            raise ValueError('edit does not construct proposal')
    else:
        raise ValueError('unknown action')
