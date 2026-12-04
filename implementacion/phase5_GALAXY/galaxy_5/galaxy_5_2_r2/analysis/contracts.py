"""Independent data provenance, novelty, library and decision checks."""
from pathlib import Path
import numpy as np
from galaxy52r2.common import ART,OUT,design,POLICIES,put,digest,file_sha256
from galaxy52r2.library import validate,expand,tokens
from galaxy4r1.programs import row_for,verified,Genome
from neurodev_galaxy2.durability import load_json

def main():
    learned=load_json(ART/'learned/final.json');lib=load_json(ART/'learned/library.json')
    m=dict(learned);version=m.pop('version');assert digest(m)==version
    m=dict(lib);version=m.pop('version');assert digest(m)==version
    assert set(learned['training_contexts'])=={q['id'] for q in design('TRAIN')}
    assert set(learned['calibration_contexts'])=={q['id'] for q in design('CAL')}
    for layout in ('SET','GRID'):
        features={}
        expected_ids=[];expected_targets=[]
        for q in design('TRAIN'):
            if q['layout']!=layout:continue
            bank=load_json(ART/'banks/TRAIN'/f"{q['id']}_RAW.json")
            features.update({a['id']:a['features']['vector'] for a in bank['bank']})
            ctx=load_json(ART/'experience'/f"{q['id']}.json")
            for a in ctx['examples']:
                if a['program'] is not None:
                    expected_ids.append(a['id']);expected_targets.append(a['utility'])
        x=np.asarray([features[h] for h in sorted(features)],dtype=np.float64)
        fitted=learned['families'][layout]
        assert np.array_equal(x.mean(0),np.asarray(fitted['scaler']['mean']))
        assert np.array_equal(np.maximum(x.std(0),.05),np.asarray(fitted['scaler']['scale']))
        assert expected_ids==fitted['reference_ids'] and expected_targets==fitted['targets']
    sets={};macro_expansions=0;training_programs={}
    for stage in ('TRAIN','CAL','EVAL'):
        hashes=set()
        for q in design(stage):
            kinds=('RAW',) if stage!='EVAL' else ('RAW','LIBRARY','SHUFFLED')
            for kind in kinds:
                bank=load_json(ART/'banks'/stage/f"{q['id']}_{kind}.json")
                assert bank['query']==q and bank['kind']==kind
                assert len({a['id'] for a in bank['bank']})==len(bank['bank'])
                for a in bank['bank']:
                    assert a['id']==a['program']['program_sha256']
                    assert not a['features']['labels_used']
                    if stage=='TRAIN':training_programs[a['id']]=a['program']
                    for earlier in sets.values():assert a['id'] not in earlier
                    hashes.add(a['id']);trace=a['program']['origin'].get('macro')
                    if trace:
                        assert trace['library_version']==lib['version']
                        g=expand(q['layout'],trace['spelling'],trace['registry'])
                        rr=row_for(g,lineage='AUDIT',origin={})
                        assert rr['program_sha256']==a['id'] and rr['cost']==a['program']['cost']
                        macro_expansions+=1
        sets[stage]=hashes
    support=0
    for layout,group in lib['families'].items():
        for macro in group['macros']:
            validate(macro)
            assert set(macro['sources']).issubset(sets['TRAIN'])
            for h,s in macro['sources'].items():
                assert set(s['contexts']).issubset(learned['training_contexts'])
                seq=tokens(Genome.from_dict(training_programs[h]['builder']))
                for pos in s['positions']:
                    assert seq[pos:pos+len(macro['tokens'])]==macro['tokens']
            support+=len(macro['sources'])
    decisions=0
    for q in design('EVAL'):
        r=load_json(ART/'contexts'/f"{q['id']}.json")
        for p in POLICIES:
            mm=r['menus'][p];assert r['selected'][p] in mm['ids']
            assert len(set(mm['ids']))==len(mm['ids'])
            assert abs(sum(mm['inclusion_probabilities'].values())-(len(mm['ids'])-1))<1e-8
            assert not mm['selection_uses_outer'];decisions+=1
    result=dict(passed=True,novelty_unique_programs={k:len(v) for k,v in sets.items()},
                verified_macro_expansions=macro_expansions,verified_macro_source_links=support,
                decisions=decisions,training_contexts=len(learned['training_contexts']),
                calibration_contexts=len(learned['calibration_contexts']))
    put(OUT/'contracts.json',result);print(result)

if __name__=='__main__':main()
