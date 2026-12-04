"""Post-gate read-only scientific audit. Never trains or changes a decision."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import time

import torch
from neurodev_galaxy2.contracts import SearchMethod, SearchStratum, canonical_sha256
from neurodev_galaxy2.durability import load_json, load_checkpoint
from neurodev_galaxy2.provenance import file_sha256
from neurodev_galaxy2.r2_api import Layout
from neurodev_galaxy2.search import SearchPolicy, FunctionalDescriptor

from .common import ART, BASE, METHODS, initialize_worker, put, seed, settings, verify
from .catalog import query_key, queries
from .programs import capacity_root
from .factory import metrics
from .analysis import collect, choice, teacher_index, size_index, interval, mean


def audit():
    initialize_worker()
    manifest=verify()
    blocks=[b for b in load_json(ART/'catalog.json')['blocks'] if b['pilot']]
    proposal_counts=Counter(); rejects=Counter(); selected_hashes=defaultdict(set)
    source_replay=0; short_total=0; long_total=0; failed=0; search_seconds=0.
    for b in blocks:
        noop=load_json(ART/'factory'/b['id']/'NOOP/result.json')
        for method in METHODS:
            directory=ART/'factory'/b['id']/method
            policy=SearchPolicy(SearchMethod(method),seed=seed('search',b['id'],method),
                                layout=Layout(b['layout']),stratum=SearchStratum.CROSS_CALL_STATE)
            for i in range(32):
                path=directory/f'attempt_{i:03d}'
                record=load_json(path/'proposal.json')
                proposal=policy.propose();g=proposal.genome
                if proposal.parent_sha256 is None:
                    g=capacity_root(policy.generator,b['layout'],SearchStratum.CROSS_CALL_STATE,b['target'])
                if record['genome']!=g.to_dict() or record['parent_sha256']!=proposal.parent_sha256:
                    raise AssertionError('proposal replay mismatch')
                source_replay+=1;proposal_counts[method]+=1
                if record['reason'] is not None:
                    rejects[record['reason']]+=1;continue
                short=load_json(path/'fit/short_64.json');short_total+=1
                if short['failure']:
                    failed+=1;continue
                policy.observe(record['program']['program_sha256'],g,metrics(record['program'],short,noop),
                               FunctionalDescriptor(**record['descriptor']))
                long_path=path/'fit/result.json'
                if long_path.exists():
                    long=load_json(long_path);long_total+=1
                    if long['horizons']['64']!=short['horizons']['64']:
                        raise AssertionError('short/long prefix changed')
                    search_seconds+=long.get('seconds',0)
                else:search_seconds+=short.get('seconds',0)
            selection=load_json(directory/'selection.json')
            if selection['policy_state'] != policy.state_dict():
                raise AssertionError('search state replay differs')
            for r in selection['selected']:
                if r['program']:
                    selected_hashes[r['program']['program_sha256']].add(b['id'])
    pools,missing=collect(blocks)
    comparisons={}
    for label,selector in [('teacher',teacher_index),('size',size_index)]:
        selections=[choice(p,selector(p)) for p in pools]
        result={'commit_rate':sum(s['choice']!='NOOP' for s in selections)/len(pools),
                'absolute_B':mean([s['B'] for s in selections],pools),
                'absolute_A':mean([s['A'] for s in selections],pools)}
        for control in ('PARAM','MAC'):
            vals=[];ps=[]
            for p,s in zip(pools,selections):
                c=choice(p,selector(p),control)
                if c is not None:vals.append(s['B']-c['B']);ps.append(p)
            result[f'vs_same_proposal_{control}']=interval(vals,ps)
            result[f'coverage_{control}']=len(ps)
        result['by_layout']={}
        for layout in ('SET','SEQUENCE','GRID'):
            ps=[p for p in pools if p['query']['layout']==layout]
            result['by_layout'][layout]=interval([choice(p,selector(p))['B']-p['P']['outer']['B']['accuracy'] for p in ps],ps)
        comparisons[label]=result
    counts=Counter();physical_seconds=0.;neutral=0;parents=[]
    for path in sorted((ART/'parents').glob('*/result.json')):
        r=load_json(path);parents.append(r);counts['parents']+=1
        physical_seconds+=r.get('training',{}).get('seconds',0)
    for path in sorted((ART/'contexts').glob('*/*/result.json')):
        r=load_json(path);counts['transfer_arms']+=1
        counts['organism_failures']+=int(r['failure'] is not None)
        neutral+=int(r.get('neutrality',{}).get('public_and_output_neutral',False))
        physical_seconds+=r.get('seconds',0)
    noop_seconds=sum(load_json(ART/'factory'/b['id']/'NOOP/result.json').get('seconds',0) for b in blocks)
    counts.update(search_short=short_total,search_long_continuations=long_total,search_attempts=source_replay,
                  search_noop=len(blocks),search_numerical_failures=failed)
    leave_one_out={}
    main=load_json(ART/'pilot_analysis.json')
    for block in blocks:
        ps=[];values=[]
        lookup={(p['query']['block'],p['query']['mechanism'],p['query']['q_site'],p['query']['init']):p for p in pools}
        for p in pools:
            q=p['query']
            if q['block']==block['id']:continue
            other=lookup[(q['block'],q['mechanism'],q['q_site'],1-q['init'])]
            i=max(range(6),key=lambda j:(other['candidates'][j]['inner'] if other['candidates'][j]['valid'] else -1,-j))
            values.append(choice(p,i)['B']-choice(p,teacher_index(p))['B']);ps.append(p)
        leave_one_out[block['id']]=100*mean(values,ps)
    result={'posthoc_descriptive':True,'new_training_updates':0,'freeze_files_verified':len(manifest['files']),
            'counts':dict(counts),'neutral_transfer_checks':neutral,'missing':missing,
            'proposal_methods':dict(proposal_counts),'rejections':dict(rejects),
            'proposal_replay_exact':source_replay,'search_final_states_exact':len(blocks)*3,
            'unique_selected_hashes':len(selected_hashes),
            'hashes_shared_across_blocks':{h:sorted(v) for h,v in selected_hashes.items() if len(v)>1},
            'qualified_parents':sum(p['qualified'] for p in parents),
            'used_P_parents':sum(p.get('use',{}).get('used',False) for p in parents),
            'A_qualification_mean':sum(p['qualification']['accuracy'] for p in parents)/len(parents),
            'comparisons':comparisons,'leave_one_block_out_cross_minus_teacher_pp':leave_one_out,
            'worker_training_seconds_including_search':physical_seconds+search_seconds+noop_seconds,
            'campaign_active_seconds':load_json(ART/'sessions.json')['active_seconds'],
            'scientific_gate_unchanged':main['gate'],'dna_fits':0,'reserve_open':False}
    return put(ART/'scientific_audit.json',result)


def historical():
    started=time.perf_counter();reports=[]
    for name in ('r2','r3'):
        base=BASE/'galaxy_3_5/revisions'/name
        manifest=load_json(base/'artifacts/delivery_manifest.json')
        errors=[]
        for rel,expected in manifest['files'].items():
            path=base/rel
            if not path.is_file() or file_sha256(path)!=expected:errors.append(rel)
        reports.append({'revision':name,'files':len(manifest['files']),'mismatches':errors})
    return put(ART/'historical_integrity.json',{'revisions':reports,'seconds':time.perf_counter()-started})


if __name__=='__main__':
    import json,sys
    if '--historical' in sys.argv:print(json.dumps(historical(),indent=2))
    else:
        r=audit();print(json.dumps({k:v for k,v in r.items() if k not in ('hashes_shared_across_blocks',)},indent=2))
