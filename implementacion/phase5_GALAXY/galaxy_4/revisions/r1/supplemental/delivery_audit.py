"""Read-only integrity and accounting audit after the preregistered stopping decision."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from galaxy4r1.common import ART,ROOT,OLD,put,verify,initialize_worker
from galaxy4r1.experiment import data_for,parent_path
from galaxy4r1.runtime import restore
from galaxy35.training import measure
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256


def main():
    initialize_worker('cpu')
    frozen=verify();old=load_json(OLD/'artifacts/delivery_manifest.json')
    altered=[p for p,h in old['files'].items() if file_sha256(OLD/p)!=h]
    assert not altered
    selections=[load_json(p) for p in (ART/'search').rglob('selection.json')]
    assert len(selections)==96 and all(x['updates']<=3072 for x in selections)
    assert sum(x['attempts'] for x in selections)==1920
    assert not load_json(ART/'stage_C.json')['gate']['passed']
    assert not(ART/'catalog_D.json').exists() and not(ART/'chosen_correction.json').exists()
    results=[p for p in (ART/'bank').rglob('result_1024.json')]
    assert len(results)==1492 and all(load_json(p)['failure'] is None for p in results)
    bank=load_json(ROOT/'auditor_artifacts/analysis_B.json')
    references=load_json(ART/'references_B.json')['references']
    by={(r['block'],r['grammar'],r['query']['init'],r['index']):r for r in references}
    from audit_only.analysis import evaluated_path
    retention=[];parents={}
    for rank in bank['rankings']:
        b,g,i=rank['block'],rank['grammar'],rank['init'];index=rank['winner_indices']['1024'];ref=by[b,g,i,index];q=ref['query']
        if(b,i) not in parents:
            model,s=restore(parent_path(q)/'checkpoint.json');d=data_for(q,outer=True)
            parents[b,i]=measure(model,d['a_eval'],torch.device('cpu'))['accuracy']
        selected=load_json(evaluated_path(ref['path']))['horizons']['1024']
        noop=load_json(evaluated_path(ref['noop']))['horizons']['1024']
        retention.append({'block':b,'grammar':g,'init':i,'parent_A':parents[b,i],
                          'Q_A':selected['A']['accuracy'],'NOOP_A':noop['A']['accuracy'],
                          'Q_B':selected['B']['accuracy'],'NOOP_B':noop['B']['accuracy'],
                          'Q_second_B':selected['memory_Q']['second_natural']['accuracy'] if selected['memory_Q']['applicable'] else None})
    absolute={g:{k:float(np.mean([r[k] for r in retention if r['grammar']==g and r[k] is not None]))
                 for k in ('parent_A','Q_A','NOOP_A','Q_B','NOOP_B','Q_second_B')} for g in ('G0','G1')}
    # Verify that no stateless Q intervention was attributed the state of P.
    memory_cases=0
    for path in (ROOT/'auditor_artifacts/bank').rglob('exterior.json'):
        r=load_json(path)
        for h in r['horizons'].values():
            m=h['memory_Q']
            if m['applicable'] and not m['state_present']:
                assert m['natural_reset_rms']==0
                assert m['second_natural']==m['second_reset']
                assert all(x==m['second_natural'] for x in m['second_permuted'])
                memory_cases+=1
    sources=[r['program'] for r in load_json(ART/'bank_B.json')['attempts'] if r['program']]
    cprograms=[load_json(p)['program'] for p in (ART/'search').rglob('proposal.json') if load_json(p)['program']]
    def structure_counts(rows):
        hashes=Counter(r['program_sha256'] for r in rows)
        return {'proposals':len(rows),'unique_physical_hashes':len(hashes),'repeated_hashes':sum(n>1 for n in hashes.values())}
    result={'status':'CLOSED_AT_PREREGISTERED_C_GATE','original_files_verified':len(old['files']),
            'original_files_changed':altered,'R1_frozen_files_verified':len(frozen['files']),
            'B':{'parents':24,'attempts':384,'valid_structural_attempts':364,'candidate_initializations':728,
                 'control_fits':740,'NOOP_fits':24,'fit_paths':1492,'updates_including_parents':1492*1024+24*256},
            'C':{'parents':12,'NOOP_fits':12,'searches':96,'attempts':1920,'valid_short_fits':sum(x['valid'] for x in selections),
                 'candidate_updates':sum(x['updates'] for x in selections),'champions':sum(x['champion'] is not None for x in selections),
                 'rejections':dict(Counter(r['reason'] for s in selections for r in s['records'] if r['reason']))},
            'D_opened':False,'ADN_fits':0,'RL_fits':0,'GALAXY45_opened':False,'GALAXY5_opened':False,
            'stateless_Q_invariance_checks':memory_cases,'absolute_bank_metrics_descriptive':absolute,'retention_records':retention,
            'B_structure_counts':structure_counts(sources),'C_structure_counts':structure_counts(cprograms),
            'physical_hash_overlap_B_C':len({r['program_sha256'] for r in sources}&{r['program_sha256'] for r in cprograms}),
            'overlap_interpretation':'Structures can recur naturally; no B candidates/weights were provided to C. Block/data/parent/stream partitions are distinct.',
            'sessions':load_json(ART/'sessions.json'),'R1_total_bytes_before_delivery_report':sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file()),
            'interpretation':'No promotion or new training is authorized by this descriptive audit.'}
    put(ROOT/'auditor_artifacts/delivery_audit.json',result)
    print({k:v for k,v in result.items() if k!='retention_records'})


if __name__=='__main__':main()
