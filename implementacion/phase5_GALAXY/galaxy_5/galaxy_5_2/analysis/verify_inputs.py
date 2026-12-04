"""Independent contract checks of the completed campaign, before delivery sealing."""
from pathlib import Path
from galaxy52.common import ROOT,ART,OUT,TECH,design,put,file_sha256,verify
from galaxy4r1.programs import check
from neurodev_galaxy2.durability import load_json

verify()
r0=load_json(ART/'freeze.json')
for name in ('factory','common','isolation'):
    assert file_sha256(TECH/f'r0_{name}.py.txt')==r0['files'][str(ROOT/'src/galaxy52'/f'{name}.py')]
amend=load_json(TECH/'amendment_before.json')
for p,h in amend['completed_contexts'].items():assert file_sha256(Path(p))==h
fit_count=menu_count=bank_count=0
failures=[]
for q in design():
    b=load_json(ART/'pools'/f"{q['id']}.json")
    c=load_json(ART/'contexts'/f"{q['id']}.json")
    e=load_json(OUT/'contexts'/f"{q['id']}.json")
    assert b['query']==c['query']==e['query']==q
    assert len(b['bank'])==128 and len({a['id'] for a in b['bank']})==128
    bank_count+=len(b['bank']);menu_count+=len(b['menu'])
    assert set(c['candidates'])=={a['id'] for a in b['menu']}
    assert c['selected']==e['selected']
    for a in b['bank']:
        v=check(a['program']);assert v.program_sha256==a['id']
        assert a['behavior']['labels_used'] is False
    if b.get('failure'):
        failures.append(q['id']);assert b['menu']==[dict(id='NOOP',program=None)]
    else:
        assert len(b['menu'])==9
        assert all(b['bank'][i]['behavior']['live'] for i in b['selected_indices'][:4])
        assert abs(sum(b['inclusion_probabilities'].values())-8)<1e-10
    for a,r in c['candidates'].items():
        assert r['status']=='COMPLETE'
        fit_count+=1
        assert r['fit']['updates']==2048
        m=e['candidates'][a]
        assert m['reset_exact_chance'] and m['sham_exact'] and m['swap_exact']
        assert m['intact']['n']==1024 and m['reset']['correct']==512
        assert m['intact']['correct']==m['donor_target_correct']
    positive=e['positive']['metrics']
    assert positive['reset_exact_chance'] and positive['sham_exact'] and positive['swap_exact']
assert failures==['G52_GRID_07'] and fit_count==menu_count==280 and bank_count==4096
summary=load_json(OUT/'summary.json')
assert summary['primary_pass'] is False and summary['families']['SET']['primary_pass'] is True
assert summary['families']['GRID']['primary_pass'] is False
print(put(OUT/'contract_verification.json',dict(bank_entries=bank_count,menus=32,candidate_fits=fit_count,
             failures=failures,original_sources_preserved=True,unchanged_pre_amendment_contexts=31,
             exact_interventions=True,positive_controls_valid=True,passed=True)))
