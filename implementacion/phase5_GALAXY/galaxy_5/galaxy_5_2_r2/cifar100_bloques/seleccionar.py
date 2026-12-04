import json
from collections import Counter
import torch
from modelos import PHASE, OUT, REFERENCE, Images, init, short, write
from galaxy52r2.common import seed
from galaxy52r2.library import decorate
from galaxy4r1.programs import Genome, check, row_for

ARMS = ('raw', 'historica', 'historica_barajada', 'visual', 'visual_barajada')


def read(p):
    return json.loads(p.read_text())


def menus():
    libs = dict(historica=read(PHASE/'artifacts/learned/library.json'),
                visual=read(OUT/'biblioteca_cifar.json'))
    used = {a:set() for a in ARMS}
    discovery = {x.stem for x in (OUT/'descubrimiento').glob('*.json')}
    roots = read(PHASE/'artifacts/banks/EVAL/G52R2_EVAL_GRID_01_RAW.json')['bank']
    result = []
    rejects = Counter()
    for item in sorted(roots,key=lambda a:a['id']):
        root = item['program']
        h = root['program_sha256']
        if h in discovery or h in used['raw']:
            continue
        orig = Genome.from_dict(root['builder'])
        for attempt in range(24):
            programs = {'raw':root}
            traces = {}
            rng_seed = seed('CIFAR100_vis_v1',h,attempt)
            try:
                for label, lib in libs.items():
                    for mix in (False,True):
                        key = label + ('_barajada' if mix else '')
                        genome, trace = decorate(orig,lib,torch.Generator().manual_seed(rng_seed),shuffle=mix)
                        row = row_for(genome,lineage='CIFAR100_BLOCKS',origin={})
                        check(row)
                        programs[key], traces[key] = row, trace
                    other = label+'_barajada'
                    assert all(traces[label][k]==traces[other][k] for k in ('start','removed','source_macro_ids'))
                    if programs[label]['program_sha256']==programs[other]['program_sha256']:
                        raise ValueError('permutación físicamente idéntica')
                if any(v['program_sha256'] in used[k] for k,v in programs.items()):
                    raise ValueError('programa repetido en un brazo')
            except (ValueError,TypeError,FloatingPointError) as exc:
                rejects[type(exc).__name__+': '+str(exc)[:90]] += 1
                continue
            for k,v in programs.items():
                used[k].add(v['program_sha256'])
            result.append(dict(root=h,attempt=attempt,rng_seed=rng_seed,programs=programs,traces=traces))
            break
        if len(result)==8:
            break
    if len(result)!=8:
        raise RuntimeError((len(result),rejects))
    write(OUT/'menus.json',dict(roots=result,rejections=rejects))
    return result


def main():
    init()
    data = Images()
    menu = menus()
    options = {k:[] for k in (*ARMS,*REFERENCE)}
    loc = OUT/'ajustes_seleccion'
    for i,entry in enumerate(menu):
        for kind in ARMS:
            row = entry['programs'][kind]
            r = short(data,kind,row,184903,.001,384,'select',loc/f'{kind}_{i}.json')
            options[kind].append(dict(score=r,row=row,root_index=i))
        print('Raíces evaluadas',i+1,flush=True)
    for kind in REFERENCE:
        for i,lr in enumerate((.0005,.001,.002)):
            r = short(data,kind,None,184903,lr,384,'select',loc/f'{kind}_{i}.json')
            options[kind].append(dict(score=r,row=None,root_index=None))
    winners = {k:max(v,key=lambda w:(w['score']['correct'],-w['score']['parameters'])) for k,v in options.items()}
    write(OUT/'seleccion.json',winners)
    print({k:(w['score']['correct'],w['score']['n'],w['score']['lr']) for k,w in winners.items()},flush=True)


if __name__=='__main__':
    main()
