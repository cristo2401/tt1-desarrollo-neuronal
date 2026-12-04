"""Explicitly post-hoc diagnostics; never changes choices or primary criteria."""
from collections import Counter
from pathlib import Path
from neurodev_galaxy2.durability import load_json
from .common import ART, OUT, put
from .audit_results import contrast, key


def run():
    if (OUT/'posthoc_diagnostics.json').exists():
        return load_json(OUT/'posthoc_diagnostics.json')
    r = load_json(OUT/'analysis.json'); g = {(v['method'], v['context']): v for v in r['rows']}
    detail = {}
    for fam in ('SET_EPISODIC', 'GRID_MULTISCALE'):
        ids = [v['context'] for v in r['rows'] if v['split'] == 'replication' and v['family'] == fam and v['method'] == 'FUNCTIONAL/RANK']
        detail[fam] = contrast([g['FUNCTIONAL/RANK', i]['B']-g['FUNCTIONAL/BEST256', i]['B'] for i in ids],
                              [fam]*len(ids), ['posthoc_family', fam])
    decisions = load_json(ART/'decisions_spatial.json')['rows']
    promotions = load_json(ART/'promotions_spatial.json')['rows']
    dec = {(v['context'], v['factory'], v['method']): v for v in decisions}
    excluded = []; oracle_excluded = 0; axis = Counter(); programs = 0; blocks = 0
    for p in sorted((ART/'pools').glob('G46R2_spatial_GRID_MULTISCALE_*.json')):
        b = load_json(p); q = b['query']; i = q['id']; aa = [b['NOOP']]+b['SPATIAL']; blocks += 1
        pr = next(v for v in promotions if v['context'] == i and v['factory'] == 'SPATIAL')
        promoted = {aa[j]['id'] for j in pr['HALVING']}
        short = dec[i, 'SPATIAL', 'SHORT']['action']['id']
        if short not in promoted:
            excluded.append({'context': i, 'halving_minus_short_pp': 100*(g['SPATIAL/HALVING', i]['B']-g['SPATIAL/SHORT', i]['B'])})
        measurements = [load_json(OUT/'measurements'/i/(Path(key(q, a)).name+'.json')) for a in aa]
        oracle = max(range(len(aa)), key=lambda j: measurements[j]['B'])
        oracle_excluded += int(aa[oracle]['id'] not in promoted)
        for a in b['SPATIAL']:
            axis[str(a['spatial']['cell'][0])] += 1; programs += 1
    all_pools = [load_json(p) for p in (ART/'pools').glob('*.json')]
    max_params = max(load_json(p).get('resident_parameters', 0) for p in (ART/'arms').rglob('result.json'))
    return put(OUT/'posthoc_diagnostics.json', {'posthoc_exploratory': True, 'changes_to_training_or_decisions': False,
        'family_replication': detail, 'halving_GRID_MULTISCALE': {'blocks': blocks,
        'SHORT_choice_excluded_at128': len(excluded), 'finite_outer_oracle_excluded_at128': oracle_excluded, 'excluded_rows': excluded},
        'archive_axis_histogram_GRID_MULTISCALE': {'counts': dict(axis), 'proposals': programs,
            'note': '0=vertical,1=horizontal,2=similar; lexical cell order may create imbalance, not causal proof'},
        'bank_programs_summed_within_blocks': sum(len(p['bank']) for p in all_pools),
        'globally_distinct_program_hashes': len({a['program']['program_sha256'] for p in all_pools for a in p['bank']}),
        'max_organism_parameters': max_params,
        'total_updates_including_external_controls': r['accounting']['organism_updates']+r['accounting']['control_updates']})


if __name__ == '__main__':
    print(run())
