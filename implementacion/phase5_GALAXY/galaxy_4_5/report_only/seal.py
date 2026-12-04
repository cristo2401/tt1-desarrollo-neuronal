"""Delivery validation only; excluded from and inaccessible to scientific workers."""
from datetime import datetime,timezone
import json
import torch
from neurodev_galaxy2.durability import load_json,load_checkpoint
from neurodev_galaxy2.provenance import file_sha256
from galaxy45.common import ROOT,ART,OUT,OLD,SEEDS,verify,put,digest
from galaxy45.worker import verify_models
from galaxy45.audit import history_integrity
from galaxy45.learning import model_path,training_rows


def main():
    science=verify();models=verify_models('final_model_seal');history=history_integrity()
    sessions=load_json(ART/'sessions.json')['sessions']
    assert all(s['status']=='FINISHED' for s in sessions)
    assert not history['R1_D_opened']
    assert load_json(ART/'complete_evaluation.json')['complete']
    new_data={v['dataset_sha256'] for p in (ART/'parents').glob('*/result.json') for v in load_json(p)['panels'].values()}
    old_data={v['dataset_sha256'] for p in (OLD/'artifacts/parents').glob('*/result.json') for v in load_json(p)['panels'].values()}
    assert not new_data.intersection(old_data)
    gate=load_json(ART/'adaptation_gate.json');equal=[]
    for kind in models['kinds']:
        for s in SEEDS:
            saved=load_checkpoint(model_path(kind,s),device=torch.device('cpu'))
            if kind=='FULL_RL':assert saved['episodes']==96
            else:assert saved['step']==600
    if gate['passed']:
        initial=training_rows('FULL')
        for s in SEEDS:
            rl=load_checkpoint(model_path('FULL_RL',s),device=torch.device('cpu'))
            sup=load_checkpoint(model_path('FULL_EQUAL',s),device=torch.device('cpu'))
            rows=initial+[{'features':d['features'],'target':d['target'],'context':d['context'],
                'episode':f'RL:{s}:{d["episode"]}','action':d['action']['id']} for d in rl['history']]
            assert sup['identity']['data']==digest(rows)
            equal.append({'seed':s,'verified':True,'added_real_rewards':len(rl['history'])})
    # Test decisions predate every final fit outcome, independently of scientific assertions.
    decisions=ART/'decisions_evaluation.json';t=decisions.stat().st_mtime_ns
    finals=[p for p in (ART/'arms').glob('G45V1_evaluation*/*/result.json') if load_json(p)['identity']['phase']=='final']
    assert finals and all(p.stat().st_mtime_ns>=t for p in finals)
    initial=ART/'initial_plans_evaluation.json';t0=initial.stat().st_mtime_ns
    probes=[p for p in (ART/'arms').glob('G45V1_evaluation*/*/result.json') if load_json(p)['identity']['phase']=='probe']
    assert probes and all(p.stat().st_mtime_ns>=t0 for p in probes)
    rows=load_json(decisions)['rows'];counts={}
    for r in rows:
        if r['method'] in ('FULL','BLIND','INDEPENDENT'):
            counts.setdefault(r['method'],set()).add((r['logical_probe_updates'],r['logical_final_updates']))
    assert counts['FULL']==counts['BLIND']==counts['INDEPENDENT']
    statics={(r['context'],r['seed'],r['method']):r for r in rows if r['method'] in ('FULL_PARAM','FULL_MAC')}
    identical=all(r['static_count']==statics[i,s,'FULL_MAC']['static_count'] for (i,s,m),r in statics.items() if m=='FULL_PARAM' and(i,s,'FULL_MAC') in statics)
    validation={'checked_utc':datetime.now(timezone.utc).isoformat(),'science_files_verified':len(science['files']),
        **history,'all_sessions_finished':True,'final_fit_outcomes_after_decision_commit':True,
        'first_probe_outcomes_after_independent_commit':True,'same_logical_primary_budgets':True,
        'new_training_inner_datasets':len(new_data),'old_training_inner_datasets':len(old_data),'dataset_hash_overlap':0,
        'same_data_RL_controls':equal,'RL_executed':gate['passed'],
        # This technical record is ordinary JSON; verify() already checks its frozen SHA256.
        'tests':json.loads((ROOT/'technical_artifacts/tests.json').read_text()),
        'static_PARAM_MAC_identical_for_selected_FULL':identical,'training_active':False,'galaxy5_open':False}
    put(OUT/'final_validation.json',validation)
    paths=[p for p in ROOT.rglob('*') if p.is_file() and not p.name.endswith('.lock')
        and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and p!=OUT/'delivery_manifest.json']
    record={'created_utc':datetime.now(timezone.utc).isoformat(),'files':{str(p.relative_to(ROOT)):file_sha256(p) for p in sorted(paths)},
        'count':len(paths),'bytes':sum(p.stat().st_size for p in paths),'status':'COMPLETE','galaxy5_open':False}
    put(OUT/'delivery_manifest.json',record)
    print({**validation,'delivery_files':len(paths),'bytes':record['bytes']})


if __name__=='__main__':main()
