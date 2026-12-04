from __future__ import annotations

from dataclasses import dataclass

import torch
from galaxy2_r14.core import verified_from
from galaxy35.graph import encode
from galaxy35r1.catalog import temporal_probe
from neurodev_galaxy2.contracts import SearchStratum, canonical_sha256
from neurodev_galaxy2.generation import Gene, GeneKind, ProgramGenome, random_genome
from neurodev_galaxy2.r2_api import Layout, verify_program

from .common import SCHEMA, SITES, settings


def row_for(genome, *, lineage, origin=None):
    v = verify_program(genome.to_program())
    row = {'genome': genome.to_dict(), 'program_sha256': v.program_sha256,
           'lineage': lineage, 'origin': origin, 'cost': v.cost.to_dict()}
    row['graph'] = encode(row)
    return row


def check_resources(row, *, parameter_target=None):
    cost = verified_from(row).cost
    cfg = settings()
    if cost.resident_parameters > cfg['max_q_parameters']:
        raise ValueError('parameter budget')
    if parameter_target is not None and cost.resident_parameters != parameter_target:
        raise ValueError('matched parameter target')
    if cost.forward_macs_per_example > cfg['max_q_macs']:
        raise ValueError('MAC budget')
    if cost.persistent_state_bytes_per_example > cfg['max_q_state_bytes']:
        raise ValueError('state budget')
    if cost.peak_activation_bytes_per_example > cfg['max_q_activation_bytes']:
        raise ValueError('activation budget')
    if len(verified_from(row).physical_program.nodes) > cfg['max_q_nodes']:
        raise ValueError('node budget')
    return cost


def capacity_root(rng, layout, stratum, target):
    """Resource-constrained random genes; no human functional motif."""
    genome = random_genome(rng, layout=Layout(layout), stratum=stratum, maximum_genes=8)
    if target is None:
        return genome
    genes = [g for g in genome.genes if g.kind != GeneKind.LINEAR]
    if target:
        position = int(torch.randint(len(genes)+1, (), generator=rng))
        genes.insert(position, Gene(GeneKind.LINEAR, target//96))
    return ProgramGenome(Layout(layout), stratum, tuple(genes))


def apply_edit(genome, edit):
    if set(edit) != {'family', 'index', 'gene'}:
        raise ValueError('unknown edit fields')
    genes = list(genome.genes)
    family, i = edit['family'], edit['index']
    if type(i) is not int or i < 0:
        raise ValueError('edit index')
    g = None if edit['gene'] is None else Gene.from_dict(edit['gene'])
    if family == 'INSERT' and i <= len(genes) and g is not None and len(genes) < 16:
        genes.insert(i, g)
    elif family == 'DELETE' and i < len(genes) and g is None and len(genes)>1:
        genes.pop(i)
    elif family in ('REPLACE', 'ATTRIBUTE') and i < len(genes) and g is not None:
        if family == 'ATTRIBUTE' and g.kind != genes[i].kind:
            raise ValueError('attribute edit changed opcode')
        genes[i] = g
    else:
        raise ValueError('illegal edit')
    return ProgramGenome(genome.layout, genome.stratum, tuple(genes))


@dataclass(frozen=True)
class PatchProposal:
    parent_sha256: str
    genome_sha256: str
    action: str
    site: str
    program: dict | None
    source: dict | None
    edits: tuple[dict, ...]
    trajectory_probability: float
    piece_seed: int

    def validate(self, parent_hash, *, parameter_target=None):
        import math
        if self.parent_sha256 != parent_hash or self.site not in SITES:
            raise ValueError('stale parent or unknown site')
        if not math.isfinite(self.trajectory_probability) or not 0 < self.trajectory_probability <= 1:
            raise ValueError('invalid trajectory probability')
        if self.action == 'NOOP':
            if self.program is not None or self.edits:
                raise ValueError('NOOP cannot hide an edit')
            return
        if self.action != 'ADD_Q' or self.program is None or len(self.edits)>2:
            raise ValueError('unsupported patch')
        if self.source is not None:
            genome = ProgramGenome.from_dict(self.source['genome'])
            for edit in self.edits:
                genome = apply_edit(genome, edit)
            if verify_program(genome.to_program()).program_sha256 != self.program['program_sha256']:
                raise ValueError('edits do not construct declared program')
        elif self.edits:
            raise ValueError('edits require source')
        check_resources(self.program, parameter_target=parameter_target)

    def identity(self):
        from dataclasses import asdict
        return canonical_sha256({'schema': SCHEMA, **asdict(self), 'edits': list(self.edits)})
