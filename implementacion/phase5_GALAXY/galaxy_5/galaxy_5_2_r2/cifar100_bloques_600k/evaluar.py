import hashlib
import json
import math
import os
import numpy as np
import torch
from ajustar import OUT, SEEDS, read, save, predictions
from red import HERE, PHASE, LIBRARY
from inferir import cargar
from modelos import DATA, Images, init, load, sha, write


def stats(values):
    values=np.array(values,dtype=float)
    n=len(values)
    sem=values.std(ddof=1)/math.sqrt(n)
    delta={3:4.30265273,5:2.77644511}[n]*sem
    return dict(mean=float(values.mean()),lo=float(values.mean()-delta),hi=float(values.mean()+delta),individual=values.tolist())


def main():
    init()
    sel=read(OUT/'seleccion.json')
    sel['alternative_identity']=sel['controls'][sel['alternative']['family']]
    listing={}
    for role in ('winner','identity','alternative','alternative_identity'):
        spec=sel[role]
        records=[]
        for seed in SEEDS[:3 if role.startswith('alternative') else 5]:
            folder=OUT/'final'/f"{spec['family']}_{spec['variant']}_{spec['rate']}_{seed}"
            r=read(folder/'resultado.json')
            assert r['parameters']==600000 and r['steps']==17500 and r['epochs']==100
            assert r['weights_sha256']==sha(HERE/r['weights'])
            records.append({k:v for k,v in r.items() if k!='history'})
        listing[role]=records
    chosen=max(listing['winner'],key=lambda r:r['correct'])
    classes=(DATA/'fine_label_names.txt').read_text().strip().splitlines()
    assert len(set(classes))==100
    deploypath=HERE/'modelo_600k.pt'
    cp=torch.load(HERE/chosen['weights'],map_location='cpu',weights_only=True)
    deploy={**cp,'classes':classes,'trainable_parameters':600000,'validation_correct':chosen['correct'],
            'validation_n':chosen['n'],'source_weights_sha256':chosen['weights_sha256'],
            'inference':'media de logits de la imagen y su espejo horizontal'}
    if deploypath.exists():
        prior=torch.load(deploypath,map_location='cpu',weights_only=True)
        assert prior['source_weights_sha256']==chosen['weights_sha256'] and prior['classes']==classes
        assert prior['weights'].keys()==cp['weights'].keys()
        assert all(torch.equal(prior['weights'][key],value) for key,value in cp['weights'].items())
    else:
        save(deploypath,deploy)
    seal=dict(training=listing,chosen=chosen,weights_deployment_sha256=sha(deploypath),
              source_sha256={p.name:sha(p) for p in [LIBRARY,HERE/'PROTOCOLO.md',HERE/'red.py',HERE/'ajustar.py',
                                HERE/'evaluar.py',HERE/'control_alternativo.py',HERE/'inferir.py',OUT/'seleccion.json',OUT/'particiones.json',DATA/'train.bin']})
    sealpath=OUT/'cierre_preexamen.json'
    if sealpath.exists():
        assert read(sealpath)==seal
    else:
        write(sealpath,seal)
    data=Images()
    assert data.split_hash==read(OUT/'particiones.json')
    x,y=load('test')
    assert y.bincount(minlength=100).tolist()==[100]*100
    x=data.normalize(x)
    result={}
    arrays={'labels':y.cpu().numpy().astype('uint8')}
    for role,records in listing.items():
        result[role]=[]
        for r in records:
            net,info=cargar(HERE/r['weights'],'cuda')
            assert torch.equal(info['mu'],data.mu.cpu().flatten()) and torch.equal(info['sigma'],data.sigma.cpu().flatten())
            single,tta=predictions(net,x)
            modes={'simple':single,'espejo':tta}
            if r['variant']!='identidad':
                old=net.dsl
                net.dsl=None
                _,counter=predictions(net,x)
                modes['sustituido_por_identidad']=counter
                net.dsl=old
                net.enabled=False
                _,off=predictions(net,x)
                modes['rama_apagada']=off
            row={'seed':r['seed'],'correct':{},'percentage':{}}
            for mode,pred in modes.items():
                correct=int((pred==y).sum())
                row['correct'][mode]=correct
                row['percentage'][mode]=correct/100
                arrays[f"{role}_{r['seed']}_{mode}"]=pred.cpu().numpy().astype('uint8')
            result[role].append(row)
    summaries={}
    for role,rs in result.items():
        summaries[role]={key:stats([r['percentage'][key] for r in rs]) for key in rs[0]['correct']}
    diffs={}
    for mode in ['simple','espejo']:
        diffs['winner_minus_identity_'+mode]=stats([r['percentage'][mode]-s['percentage'][mode] for r,s in zip(result['winner'],result['identity'])])
    diffs['alternative_minus_identity_espejo']=stats([r['percentage']['espejo']-s['percentage']['espejo'] for r,s in zip(result['alternative'],result['alternative_identity'])])
    diffs['winner_minus_sustituido']=stats([r['percentage']['espejo']-r['percentage']['sustituido_por_identidad'] for r in result['winner']])
    diffs['winner_minus_alternative_first3']=stats([r['percentage']['espejo']-s['percentage']['espejo'] for r,s in zip(result['winner'],result['alternative'])])
    np.savez_compressed(OUT/'predicciones.npz',**arrays)
    historic=read(PHASE/'cifar100_bloques/resultados/examen.json')
    assert historic['test_sha256']==sha(DATA/'test.bin')
    write(OUT/'examen.json',dict(n=len(y),test_sha256=sha(DATA/'test.bin'),seal_sha256=sha(sealpath),
            predictions_sha256=sha(OUT/'predicciones.npz'),results=result,summaries=summaries,differences=diffs,
            deployment_seed=chosen['seed']))
    print('Clasificación y controles', {k:round(v['espejo']['mean'],3) for k,v in summaries.items()},flush=True)


if __name__=='__main__':
    main()
