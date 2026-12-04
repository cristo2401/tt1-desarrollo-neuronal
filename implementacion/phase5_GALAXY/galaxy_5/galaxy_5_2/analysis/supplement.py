"""Secondary paired intervals and explicit coverage classification."""
from collections import Counter
from galaxy52.common import ART,OUT,TECH,design,put,file_sha256
from galaxy52.statistics import interval
from neurodev_galaxy2.durability import load_json
from pathlib import Path

result={}
for family in ('SET','GRID'):
    rows=[load_json(OUT/'contexts'/f"{q['id']}.json") for q in design() if q['layout']==family]
    diffs={d:interval([r['delays']['CURRICULUM'][d]['intact']['final_correct']-
                       r['delays']['LONG'][d]['intact']['final_correct'] for r in rows],1024,
                      tag=(family,'curriculum_minus_long',d)) for d in ('1','2','4')}
    result[family]=dict(curriculum_differences=diffs)
mm=load_json(OUT/'mechanisms_exploratory.json')['records']
groups=Counter()
for r in mm:
    if r['before']['intact']['final_accuracy'] >= .8: groups['successful']=groups['successful']+1
    elif r['bank_vertical_live']==0: groups['no_vertical_live_in_bank']+=1
    elif r['menu_vertical_live']==0: groups['vertical_live_in_bank_but_not_menu']+=1
    else: groups['vertical_live_in_menu_not_successful']+=1
result['grid_coverage_exploratory']=dict(groups)
abl=[r for r in mm if r['before']['intact']['final_accuracy']>=.8 and r['without_vertical_shift'] is not None]
result['successful_grid_shift_ablation']=dict(n=len(abl),
    before=sum(r['before']['intact']['final_correct'] for r in abl)/(1024*len(abl)),
    after=sum(r['without_vertical_shift']['intact']['final_correct'] for r in abl)/(1024*len(abl)),
    warning='Exploratory, selected on prior success, not a new confirmatory test')
amend=load_json(TECH/'amendment_before.json')
assert all(file_sha256(Path(p))==h for p,h in amend['completed_contexts'].items())
result['amendment_31_contexts_unchanged']=True
put(OUT/'secondary_intervals.json',result)
print(result)
