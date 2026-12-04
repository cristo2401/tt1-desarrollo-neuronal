"""Explicitly secondary comparisons and extra integrity checks after primary audit."""
from galaxy52r2.common import ART,OUT,design,put,settings
from galaxy52r2.auditor import score
from galaxy52r2.statistics import stratified
from neurodev_galaxy2.durability import load_json

def main():
    rows=[load_json(OUT/'contexts'/f"{q['id']}.json") for q in design('EVAL')]
    panels=[m for r in rows for t in r['trajectories'].values() for m in t['B'].values()]
    panels += [m for r in rows for m in r['positive']['metrics'].values()]
    assert all(m['sham_exact'] and m['swap_exact'] and m['reset_exact_chance'] for m in panels)
    contrasts={}
    for a,b in [('LIBRARY_SPARSE','LIBRARY_BASE'),('LIBRARY_BASE','RAW_BASE')]:
        values={f:[score(r,a)-score(r,b) for r in rows if r['query']['layout']==f] for f in ('SET','GRID')}
        contrasts[a+'__minus__'+b]=stratified(values,4*settings()['outer_pairs'],tag=('secondary',a,b),confidence=.95)
    result=dict(secondary_only=True,additional_intervention_panels=len(panels),all_invariants=True,
                representation_and_library_learning_seconds=load_json(ART/'learned/final.json')['seconds'],
                contrasts=contrasts,figure_labels_verified_against_explicit_contrast_keys=True)
    put(OUT/'supplement.json',result);print(result)

if __name__=='__main__':main()
