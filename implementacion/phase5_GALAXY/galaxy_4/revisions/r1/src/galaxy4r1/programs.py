"""An explicit unary-edit surface on typed hidden edges, without new physics."""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from neurodev_galaxy2.generation import (
    Gene, GeneKind, ProgramGenome, MutationTrace, mutate_genome,
    _allowed_kinds, _random_gene, _randint, _gene_attribute_probability, WIDTHS,
)
from neurodev_galaxy2.contracts import ProposalProbability
from neurodev_galaxy2.r2_api import Node, Op, verify_program
from galaxy4.programs import capacity_root
from .common import settings, SCHEMA

UNARY = ('IDENTITY','RELU','GELU','TANH','SIGMOID')


@dataclass(frozen=True)
class Genome:
    base: ProgramGenome
    edges: tuple[tuple[str,...],...]

    def __post_init__(self):
        if len(self.edges)!=len(self.base.genes):raise ValueError('edge arity')
        for gene,ops in zip(self.base.genes,self.edges):
            if len(ops)>2 or any(x not in UNARY for x in ops):raise ValueError('inner opcode')
            if ops and gene.kind!=GeneKind.LINEAR:raise ValueError('inner edge must be LINEAR')

    @classmethod
    def legacy(cls,g):return cls(g,tuple(() for _ in g.genes))

    def to_dict(self):
        return {'schema':SCHEMA,'base':self.base.to_dict(),'edges':[list(e) for e in self.edges]}

    @classmethod
    def from_dict(cls,d):
        if set(d)!={'schema','base','edges'} or d['schema']!=SCHEMA:raise ValueError('genome schema')
        return cls(ProgramGenome.from_dict(d['base']),tuple(tuple(x) for x in d['edges']))

    def to_program(self):
        p=self.base.to_program()
        if not any(self.edges):return p
        nodes=[];replacement={}
        for n in p.nodes:
            n=replace(n,inputs=tuple(replacement.get(i,i) for i in n.inputs))
            nodes.append(n)
            if n.name.startswith('hidden_') and n.op==Op.MATMUL:
                i=int(n.name.split('_')[-1]);last=n.name
                for j,op in enumerate(self.edges[i]):
                    name=f'inner_{i:02d}_{j}'
                    nodes.append(Node(name,Op(op),(last,)));last=name
                replacement[n.name]=last
        return replace(p,nodes=tuple(nodes))


def verified(row):
    v=verify_program(Genome.from_dict(row['builder']).to_program())
    if v.program_sha256!=row['program_sha256']:raise ValueError('physical identity mismatch')
    if v.cost.to_dict()!=row['cost']:raise ValueError('physical cost mismatch')
    return v


def row_for(g,*,lineage,origin):
    v=verify_program(g.to_program())
    return {'builder':g.to_dict(),'genome':g.base.to_dict(),'program_sha256':v.program_sha256,
            'cost':v.cost.to_dict(),'lineage':lineage,'origin':origin}


def check(row,target=None):
    v=verified(row);c=v.cost;s=settings()
    if target is not None and c.resident_parameters!=target:raise ValueError('matched parameter target')
    for actual,cap in ((c.resident_parameters,s['max_q_parameters']),
                       (c.forward_macs_per_example,s['max_q_macs']),
                       (c.persistent_state_bytes_per_example,s['max_q_state_bytes']),
                       (c.peak_activation_bytes_per_example,s['max_q_activation_bytes']),
                       (len(v.physical_program.nodes),s['max_q_nodes'])):
        if actual>cap:raise ValueError('physical resource budget')
    return v


def root(rng,layout,stratum,target,grammar,*,common=False,inner_rng=None):
    if grammar not in ('G0','G1'):raise ValueError('grammar')
    b=capacity_root(rng,layout,stratum,target)
    inner_rng=rng if inner_rng is None else inner_rng
    edges=[]
    for gene in b.genes:
        ops=[]
        if grammar=='G1' and not common and gene.kind==GeneKind.LINEAR:
            ops=[UNARY[_randint(inner_rng,len(UNARY))] for _ in range(_randint(inner_rng,3))]
        edges.append(tuple(ops))
    return Genome(b,tuple(edges))


def _outer_m1(parent,rng):
    families=['INSERT','DELETE','REPLACE','ATTRIBUTE']
    if len(parent.genes)==1:families.remove('DELETE')
    if len(parent.genes)==16:families.remove('INSERT')
    weights=torch.ones(len(families))
    family=families[int(torch.multinomial(weights,1,generator=rng))]
    kinds=_allowed_kinds(parent.stratum,parent.layout);genes=list(parent.genes)
    before=after=None
    if family=='INSERT':
        i=_randint(rng,len(genes)+1);after=_random_gene(rng,kinds);genes.insert(i,after)
        ip=1/(len(parent.genes)+1);op=1/len(kinds);ap=_gene_attribute_probability(after)
    elif family=='DELETE':
        i=_randint(rng,len(genes));before=genes.pop(i);ip=1/len(parent.genes);op=ap=1.
    elif family=='REPLACE':
        i=_randint(rng,len(genes));before=genes[i];after=_random_gene(rng,kinds);genes[i]=after
        ip=1/len(parent.genes);op=1/len(kinds);ap=_gene_attribute_probability(after)
    else:
        mutable=[i for i,g in enumerate(genes) if g.kind in
                 (GeneKind.SHIFT,GeneKind.LINEAR,GeneKind.ADD_SKIP,GeneKind.MULTIPLY_SKIP)]
        if not mutable:
            i=_randint(rng,len(genes));before=genes[i];after=_random_gene(rng,kinds)
            ip=1/len(genes);op=1/len(kinds);ap=_gene_attribute_probability(after)
        else:
            i=mutable[_randint(rng,len(mutable))];before=genes[i]
            opts=(-2,-1,1,2) if before.kind==GeneKind.SHIFT else WIDTHS if before.kind==GeneKind.LINEAR else (1,2,3,4)
            after=Gene(before.kind,opts[_randint(rng,len(opts))]);ip=1/len(mutable);op=1.;ap=1/len(opts)
        genes[i]=after
    trace=MutationTrace(family,i,before,after,ProposalProbability(1.,1/len(families),op,ip,ap))
    return ProgramGenome(parent.layout,parent.stratum,tuple(genes)),trace


def mutate(parent,rng,grammar,mutation):
    if grammar not in ('G0','G1') or mutation not in ('M0','M1'):raise ValueError('mutation treatment')
    loci=[i for i,g in enumerate(parent.base.genes) if g.kind==GeneKind.LINEAR]
    inner=grammar=='G1' and bool(loci) and bool(torch.rand((),generator=rng)<.5)
    domain_probability=.5 if grammar=='G1' and loci else 1.
    if inner:
        i=loci[_randint(rng,len(loci))];ops=list(parent.edges[i])
        families=['INSERT'] if not ops else ['DELETE','REPLACE','ATTRIBUTE']
        if ops and len(ops)<2:families.insert(0,'INSERT')
        weights=torch.tensor([2. if mutation=='M0' and f=='DELETE' else 1. for f in families])
        fi=int(torch.multinomial(weights,1,generator=rng));f=families[fi]
        j=_randint(rng,len(ops)+int(f=='INSERT'))
        before=None if f=='INSERT' else ops[j];after=None
        if f=='DELETE':ops.pop(j)
        else:
            after=UNARY[_randint(rng,len(UNARY))]
            if f=='INSERT':ops.insert(j,after)
            else:ops[j]=after
        edges=list(parent.edges);edges[i]=tuple(ops)
        probability=domain_probability/len(loci)*float(weights[fi]/weights.sum())
        probability/=len(parent.edges[i])+int(f=='INSERT')
        if f!='DELETE':probability/=len(UNARY)
        return Genome(parent.base,tuple(edges)),{'domain':'inner','family':f,'index':i,'inner_index':j,
               'before':before,'after':after,'trajectory_probability':probability}
    b,t=mutate_genome(parent.base,rng) if mutation=='M0' else _outer_m1(parent.base,rng)
    edges=list(parent.edges)
    if t.family=='INSERT':edges.insert(t.index,())
    elif t.family=='DELETE':edges.pop(t.index)
    elif b.genes[t.index].kind!=GeneKind.LINEAR:edges[t.index]=()
    trace={**t.to_dict(),'domain':'outer','trajectory_probability':domain_probability*t.probability.joint}
    return Genome(b,tuple(edges)),trace
