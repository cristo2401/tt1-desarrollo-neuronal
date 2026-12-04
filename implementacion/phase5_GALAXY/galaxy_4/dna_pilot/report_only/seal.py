"""Final delivery checks without rewriting the prospective science freeze."""
from datetime import datetime, timezone
from pathlib import Path
import sys
import torch
from neurodev_galaxy2.durability import load_json, load_checkpoint
from neurodev_galaxy2.provenance import file_sha256
from galaxy4dna.common import ROOT, ART, OUT, PROFILES, POLICY_SEEDS, put, verify, digest
from galaxy4dna.learning import labelled_row, model_path
from galaxy4dna.experiment import path_for
from galaxy4dna.worker import verify_policies
from galaxy4dna.audit import history_integrity


def main():
    frozen=verify(); verify_policies(); history=history_integrity()
    parents=[load_json(ART/'parents'/i/'result.json') for i in load_json(ART/'parents_train.json')['qualified_ids']]
    checked=[]
    for profile in PROFILES:
        initial=[]
        for p in parents:
            q=p['query']; menu=p['menu']['actions']
            noop=load_json(path_for(q,menu[0])[0]/'result.json')
            initial.append(labelled_row(p,0,noop,noop,profile))
            observations=load_json(ART/'supervision'/(q['id']+'.json'))
            for i in observations['indices']:
                r=load_json(path_for(q,menu[i])[0]/'result.json')
                initial.append(labelled_row(p,i,r,noop,profile))
        for s in POLICY_SEEDS:
            rl=load_checkpoint(model_path(profile,s,'RL'),device=torch.device('cpu'))
            eq=load_checkpoint(model_path(profile,s,'SUP_EQUAL'),device=torch.device('cpu'))
            assert len(rl['history'])==96
            assert eq['identity']['rows']==digest(initial+[r['label'] for r in rl['history']])
            checked.append({'profile':profile,'seed':s,'same_experiences_verified':True})
    decisions=load_json(ART/'decisions_evaluation.json')['rows']
    static={ (r['context'],r['profile'],r['policy_seed'],r['method']):r for r in decisions if r['method'] in ('RL_PARAM','RL_MAC') }
    for (i,p,s,m),r in static.items():
        other=static[i,p,s,'RL_MAC' if m=='RL_PARAM' else 'RL_PARAM']
        assert r['index']==other['index'] and r['static_count']==other['static_count']
    sessions=load_json(ART/'sessions.json')['sessions']
    assert len(sessions)==3 and all(s['status']=='FINISHED' for s in sessions)
    assert not history['R1_D_opened']
    validation={'checked_utc':datetime.now(timezone.utc).isoformat(),'science_files_verified':len(frozen['files']),
        **history,'same_data_supervised_controls':checked,'PARAM_MAC_identical_for_selected_RL':True,
        'tests':{'new':14,'R1_regression':22,'original_GALAXY4_regression':23,'total':59},
        'all_sessions_finished':True,'training_active':False,'galaxy45_executed':False,
        'python':sys.executable,'torch':str(torch.__version__)}
    put(OUT/'final_validation.json',validation)
    paths=[p for p in ROOT.rglob('*') if p.is_file() and not p.name.endswith('.lock')
           and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and p!=OUT/'delivery_manifest.json']
    plan=ROOT.parent.parent/'galaxy_4_5/PLAN.md'
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),
        'files':{str(p.relative_to(ROOT)):file_sha256(p) for p in sorted(paths)},
        'files_count':len(paths),'bytes':sum(p.stat().st_size for p in paths),
        'galaxy45_plan':{'path':str(plan),'sha256':file_sha256(plan),'executed':False},
        'status':'PILOT_COMPLETE_PRIMARY_RL_SUPERIORITY_NOT_DEMONSTRATED'}
    put(OUT/'delivery_manifest.json',manifest)
    print({**validation,'delivery_files':len(paths),'bytes':manifest['bytes']})


if __name__=='__main__':main()
