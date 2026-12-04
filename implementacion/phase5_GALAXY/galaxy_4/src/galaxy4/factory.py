from __future__ import annotations

import dataclasses
import math

import torch
from galaxy2_r14.core import verified_from
from neurodev_galaxy2.contracts import CausalMetrics, SearchMethod, SearchStratum
from neurodev_galaxy2.durability import load_json, worker_lock
from neurodev_galaxy2.generation import ProgramGenome
from neurodev_galaxy2.r2_api import Layout
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter
from neurodev_galaxy2.search import SearchPolicy, FunctionalDescriptor

from .catalog import queries
from .common import ART, initialize_worker, put, seed, settings
from .experiment import arm, parent_job
from .programs import capacity_root, row_for, check_resources


@torch.inference_mode()
def descriptor(row):
    model = BatchedCheckInterpreter(verified_from(row), initialization_seed=440023)
    rng = torch.Generator().manual_seed(440024)
    x = torch.randn(8,8,48,generator=rng)
    y = x.clone()
    y[:,0] += 0.1
    a, b = model(x,{}), model(y,{})
    d = (a.output-b.output).square().mean((0,2)).sqrt()
    span = float(d[1:].sum()/d.sum().clamp_min(1e-12))
    second = model(y,a.next_state)
    state_effect = float((second.output-b.output).square().mean().sqrt())
    if not math.isfinite(span+state_effect):
        raise FloatingPointError('nonfinite descriptor')
    return FunctionalDescriptor(max(0.,min(1.,span)), state_effect/(1+state_effect))


def metrics(row, result, noop):
    c = verified_from(row).cost
    delta = result['horizons']['64']['inner']['accuracy'] - noop['horizons']['64']['inner']['accuracy']
    # Endpoint-only choice: both fields equal avoids an unregistered AUC weighting.
    return CausalMetrics(delta, delta, None, None, None, None,
                         c.resident_parameters,c.forward_macs_per_example,c.persistent_state_bytes_per_example)


def search_job(payload):
    block, method, device = payload
    initialize_worker(device)
    directory = ART/'factory'/block['id']/method
    with worker_lock(directory/'.search.lock'):
        if (directory/'selection.json').exists():
            return load_json(directory/'selection.json')
        q = queries(block, discovery=True)[0]
        parent = parent_job((block,q,device))
        if not parent['qualified']:
            return put(directory/'selection.json', {'method': method,'block': block['id'],
                       'selected': [{'program':None,'reason':'unqualified_parent'}]*2,
                       'attempts':0,'valid':0,'qualified_parent':False})
        noop = arm(q,None,ART/'factory'/block['id']/'NOOP',device,exterior=False)
        policy = SearchPolicy(SearchMethod(method),seed=seed('search',block['id'],method),
                              layout=Layout(block['layout']),stratum=SearchStratum.CROSS_CALL_STATE)
        valid, seen = [], set()
        for i in range(settings()['search_attempts']):
            proposal = policy.propose()
            genome = proposal.genome
            if proposal.parent_sha256 is None:
                # Same capacity-aware base sampler for all three methods.
                genome = capacity_root(policy.generator,block['layout'],SearchStratum.CROSS_CALL_STATE,block['target'])
            path = directory/f'attempt_{i:03d}'
            record = {'index':i, 'genome':genome.to_dict(), 'parent_sha256':proposal.parent_sha256,
                      'mutation':None if proposal.trace is None else proposal.trace.to_dict(),
                      'path_probability_original_policy':proposal.policy_probability,
                      'canonical_program_probability':None,
                      'capacity_conditioned_root_probability':None,
                      'reason':None, 'program':None, 'result':None}
            if (path/'proposal.json').exists():
                stored = load_json(path/'proposal.json')
                if stored['genome'] != record['genome'] or stored['parent_sha256'] != record['parent_sha256']:
                    raise ValueError('search replay diverged')
                record = stored
            else:
                try:
                    row = row_for(genome,lineage=block['id'],origin={'method':method,'index':i})
                    check_resources(row,parameter_target=block['target'])
                    if row['program_sha256'] in seen:
                        raise ValueError('duplicate canonical candidate consumes attempt')
                    record['program'] = row
                    d = descriptor(row)
                    record['descriptor'] = dataclasses.asdict(d)
                except (ValueError,TypeError,FloatingPointError) as e:
                    record['reason'] = str(e)
                record = put(path/'proposal.json',record)
            if record['reason'] is not None:
                continue
            row = record['program']
            seen.add(row['program_sha256'])
            result = arm(q,row,path/'fit',device,stop=64,exterior=False)
            if result['failure'] is not None:
                continue
            d = FunctionalDescriptor(**record['descriptor'])
            policy.observe(row['program_sha256'],genome,metrics(row,result,noop),d)
            valid.append({'index':i,'program':row,'inner':result['horizons']['64']['inner']['accuracy']})
        top = sorted(valid,key=lambda r:(-r['inner'],r['index']))[:3]
        rest = [r for r in valid if r not in top]
        audit = []
        if rest:
            rng = torch.Generator().manual_seed(seed('long_audit',block['id'],method))
            chosen = rest[int(torch.randint(len(rest),(),generator=rng))]
            audit = [{**chosen,'audit_probability':1/len(rest)}]
        long = []
        for item in top+audit:
            result = arm(q,item['program'],directory/f"attempt_{item['index']:03d}"/'fit',device,exterior=False)
            if result['failure'] is None:
                long.append({**item,'long_inner':result['horizons']['256']['inner']['accuracy']})
        champion = min(long,key=lambda r:(-r['long_inner'],r['index'])) if long else None
        rest = [r for r in valid if champion is None or r['index'] != champion['index']]
        selected = []
        selected.append({'program':None,'reason':'no_valid_long'} if champion is None else
                        {**champion,'role':'champion','method':method})
        if rest:
            rng = torch.Generator().manual_seed(seed('nonchampion',block['id'],method))
            r = rest[int(torch.randint(len(rest),(),generator=rng))]
            selected.append({**r,'role':'nonchampion','method':method,'selection_probability':1/len(rest)})
        else:
            selected.append({'program':None,'reason':'no_nonchampion'})
        return put(directory/'selection.json',{'method':method,'block':block['id'],'selected':selected,
                   'attempts':32,'valid':len(valid),'long_indices':[x['index'] for x in top+audit],
                   'long_audit':audit,'qualified_parent':True,'outer_labels_used':False,
                   'policy_state':policy.state_dict()})
