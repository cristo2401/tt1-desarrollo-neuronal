from modelos import PHASE, OUT, Images, init, short, write
from galaxy52r2.library import learn
import json


def main():
    init()
    data = Images()
    sources = {}
    attempts = []
    for bank_id in ('00', '02', '03'):
        path = PHASE / f'artifacts/banks/EVAL/G52R2_EVAL_GRID_{bank_id}_RAW.json'
        for a in sorted(json.loads(path.read_text())['bank'], key=lambda a: a['id']):
            row = a['program']
            h = row['program_sha256']
            if h in sources:
                continue
            r = short(data, 'raw', row, 184902, .001, 128, 'discover', OUT/'descubrimiento'/(h+'.json'))
            acc = r['correct']/r['n']
            sources[h] = dict(id=h, program=row, utility=.5+.5*(acc-.01)/.99)
            if len(sources) % 16 == 0:
                print('Fuentes procesadas', len(sources), flush=True)
            if len(sources) == 48:
                original = library(sources)['families']['GRID']
                attempts.append([48,len(original['macros'])])
        lib = library(sources)
        macros = lib['families']['GRID']['macros']
        attempts.append([len(sources), len(macros)])
        write(OUT/'intentos.json', attempts)
        if macros:
            break
    write(OUT/'biblioteca_cifar.json',lib)
    write(OUT/'particiones.json',data.split_hash)
    if not macros:
        raise RuntimeError('Sin bloques elegibles tras completar presupuesto')
    print('Fuentes y fragmentos', attempts, flush=True)


def library(sources):
    return learn([dict(query=dict(id='CIFAR100_DISCOVERY_TRAIN',stage='TRAIN',layout='GRID'),examples=list(sources.values()))])

if __name__=='__main__':
    main()
