"""Data-induced portable macros; executable semantics always remain in G1/M1."""
from collections import defaultdict
import copy
import torch
from galaxy4r1.programs import Genome, row_for, check
from neurodev_galaxy2.generation import Gene, GeneKind, ProgramGenome
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.r2_api import Layout
from .common import digest, settings

def tokens(genome):
    return [dict(gene=g.to_dict(),edge=list(e)) for g,e in zip(genome.base.genes,genome.edges)]

def from_tokens(layout, seq):
    return Genome(ProgramGenome(Layout(layout),SearchStratum.CROSS_CALL_STATE,
                                tuple(Gene.from_dict(t['gene']) for t in seq)),
                  tuple(tuple(t['edge']) for t in seq))

def portable(seq):
    pair=False
    for j,t in enumerate(seq):
        g=Gene.from_dict(t['gene'])
        if g.kind in (GeneKind.ADD_SKIP,GeneKind.MULTIPLY_SKIP,GeneKind.PAIR_DOT) and g.value>j:
            return False
        if g.kind==GeneKind.PAIR_DOT: pair=True
        if g.kind in (GeneKind.PAIR_NORMALIZE,GeneKind.PAIR_APPLY) and not pair: return False
    return True

def macro(layout, seq):
    if not portable(seq): raise ValueError('non-portable macro')
    # Validate layout, state effects and pair-register dependencies at definition time.
    row=row_for(from_tokens(layout,seq),lineage='MACRO_DEFINITION',origin={}); check(row)
    content=dict(schema='G52R2_MACRO_V1',layout=layout,tokens=copy.deepcopy(seq),
                 interface='carrier,current_input,original_input,episodic_state',
                 weights='fresh_per_expansion')
    return dict(id=digest(content),**content,standalone_cost=row['cost'])

def validate(m):
    rebuilt=macro(m['layout'],m['tokens'])
    if any(m[k]!=v for k,v in rebuilt.items()): raise ValueError('macro content identity')
    return m

def expand(layout, spelling, registry):
    seq=[]
    for item in spelling:
        if set(item)=={'literal'}: seq.append(copy.deepcopy(item['literal']))
        elif set(item)=={'macro'}:
            m=validate(registry[item['macro']])
            if m['layout']!=layout: raise ValueError('macro layout')
            seq.extend(copy.deepcopy(m['tokens']))
        else: raise ValueError('macro spelling')
    return from_tokens(layout,seq)

def learn(experience):
    """Only TRAIN examples with known final utility enter the library."""
    if any(r['query']['stage']!='TRAIN' for r in experience): raise ValueError('library training leak')
    groups={}
    for layout in ('SET','GRID'):
        sources={}
        for ctx in experience:
            if ctx['query']['layout']!=layout: continue
            for entry in ctx['examples']:
                if entry['program'] is None: continue
                h=entry['id']; d=sources.setdefault(h,dict(program=entry['program'],utilities=[],contexts=[]))
                d['utilities'].append(entry['utility']);d['contexts'].append(ctx['query']['id'])
        candidates={}
        for h,s in sorted(sources.items()):
            seq=tokens(Genome.from_dict(s['program']['builder']))
            for size in range(settings()['block_min'],min(settings()['block_max'],len(seq)-1)+1):
                positions=defaultdict(list)
                for i in range(len(seq)-size+1):
                    fragment=seq[i:i+size]
                    if not portable(fragment): continue
                    try: m=macro(layout,fragment)
                    except (ValueError,TypeError): continue
                    e=candidates.setdefault(m['id'],dict(macro=m,sources={},occurrences=0))
                    positions[m['id']].append(i)
                for mid,starts in positions.items():
                    accepted=[]
                    for i in starts:
                        if not accepted or i>=accepted[-1]+size: accepted.append(i)
                    e=candidates[mid];e['occurrences']+=len(accepted)
                    e['sources'][h]=dict(utility=sum(s['utilities'])/len(s['utilities']),
                                        contexts=sorted(set(s['contexts'])),positions=accepted)
        kept=[]
        for mid,e in candidates.items():
            n=len(e['macro']['tokens']); gain=e['occurrences']*(n-1)-(n+1)
            if len(e['sources'])<settings()['min_support'] or gain<=0: continue
            utility=sum(max(0,s['utility']-.5) for s in e['sources'].values())/len(e['sources'])
            kept.append(dict(**e['macro'],support=len(e['sources']),occurrences=e['occurrences'],
                             compression_gain=gain,mean_excess_utility=utility,score=gain*(.05+utility),
                             sources=e['sources']))
        kept.sort(key=lambda a:(-a['score'],a['id']))
        groups[layout]=dict(macros=kept[:settings()['library_size']],eligible=len(kept),
                            source_programs=len(sources),candidate_fragments=len(candidates))
    content=dict(schema='G52R2_LIBRARY_V1',training_contexts=sorted(r['query']['id'] for r in experience),
                 families=groups,learned_weights=False,maximum_depth=1)
    return dict(**content,version=digest(content))

def decorate(parent, lib, rng, *, shuffle=False):
    choices=lib['families'][parent.base.layout.value]['macros']
    if not choices: raise ValueError('empty learned library')
    weights=torch.tensor([m['score'] for m in choices],dtype=torch.float64)
    count=1+int(torch.randint(2,(),generator=rng))
    ids=torch.multinomial(weights,count,replacement=True,generator=rng).tolist()
    seq=tokens(parent)
    start=int(torch.randint(len(seq),(),generator=rng))
    removed=1+int(torch.randint(min(3,len(seq)-start),(),generator=rng))
    # Shuffle uses a separate RNG after choices; paired treatments retain the same cuts.
    selected=[copy.deepcopy(choices[i]) for i in ids]
    permutations=[]
    if shuffle:
        for m in selected:
            order=torch.randperm(len(m['tokens']),generator=rng).tolist()
            permutations.append(order)
            m['tokens']=[m['tokens'][j] for j in order]
            # Controls may become non-portable; reject rather than silently repair.
            m.update(macro(parent.base.layout.value,m['tokens']))
    registry={m['id']:m for m in selected}
    spelling=[{'literal':t} for t in seq[:start]]+[{'macro':m['id']} for m in selected]+[
        {'literal':t} for t in seq[start+removed:]]
    result=expand(parent.base.layout.value,spelling,registry)
    return result,dict(library_version=lib['version'],source_macro_ids=[choices[i]['id'] for i in ids],
                       expanded_macro_ids=[m['id'] for m in selected],start=start,removed=removed,
                       permutations=permutations,spelling=spelling,registry=registry)
