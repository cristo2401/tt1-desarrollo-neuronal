import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from modelos import DATA, HERE, OUT, PHASE, SEEDS, REFERENCE, Images, init, load, model, predict, sha, write


def read(path):
    return json.loads(path.read_text())


def interval(differences):
    x=np.array(differences, dtype=float)
    assert len(x)==5
    mean=float(x.mean())
    half=2.7764451051977987*float(x.std(ddof=1))/math.sqrt(len(x))
    return dict(mean=mean,lo=mean-half,hi=mean+half,individual=x.tolist())


def main():
    init()
    specs=read(OUT/'seleccion.json')
    menus=read(OUT/'menus.json')['roots']
    assert len(specs)==9 and len(menus)==8
    specs['adapter_tasa']=dict(row=None)
    def base_for(kind, seed):
        return (OUT/'control_tasa' if kind=='adapter_tasa' else OUT)/'pesos'/str(seed)
    seal={'architecture':sha(OUT/'seleccion.json'),'weights':{},'files':{}}
    for path in (HERE/'PROTOCOLO.md',HERE/'modelos.py',HERE/'descubrir.py',HERE/'seleccionar.py',
                 HERE/'entrenar.py',HERE/'control_tasa.py',HERE/'evaluar.py',OUT/'particiones.json',OUT/'menus.json',
                 OUT/'biblioteca_cifar.json',PHASE/'artifacts/learned/library.json',DATA/'train.bin'):
        seal['files'][str(path.relative_to(HERE) if path.is_relative_to(HERE) else path)]=sha(path)
    meta={}
    for seed in SEEDS:
        for kind in specs:
            base=base_for(kind,seed)
            info=read(base/(kind+'.json'))
            key=f'{kind}_{seed}'
            assert info['selection_sha256']==seal['architecture']
            assert (info['steps'], len(info['history']))==(3150,18)
            assert sha(base/(kind+'.pt'))==info['weights_sha256']
            meta[key]=info
            seal['weights'][key]=info['weights_sha256']
    seal_path=OUT/'cierre_previo_al_examen.json'
    if seal_path.exists():
        assert read(seal_path)==seal
    else:
        write(seal_path,seal)
    data=Images()
    assert data.split_hash==read(OUT/'particiones.json')
    x,y=load('test')
    x=data.normalize(x)
    assert y.bincount(minlength=100).tolist()==[100]*100
    arrays={'labels':y.cpu().numpy().astype('uint8')}
    results={}
    for kind,spec in specs.items():
        records=[]
        for seed in SEEDS:
            key=f'{kind}_{seed}'
            net=model(kind,spec['row'],seed)
            payload=torch.load(base_for(kind,seed)/(kind+'.pt'),weights_only=True)
            net.load_state_dict(payload['weights'])
            yhat=predict(net,x)
            matches=yhat==y
            correct=int(matches.sum())
            row=dict(seed=seed,correct=correct,accuracy=correct/100,
                     per_class=torch.bincount(y[matches],minlength=100).tolist(),
                     training_seconds=meta[key]['seconds'],parameters=meta[key]['parameters'])
            arrays[key]=yhat.cpu().numpy().astype('uint8')
            if spec['row'] is not None:
                row['gate']=float(torch.tanh(net.gate).detach())
                net.enabled=False
                off=predict(net,x)
                arrays[key+'_off']=off.cpu().numpy().astype('uint8')
                row['off_accuracy']=int((off==y).sum())/100
                row['changed_predictions']=int((off!=yhat).sum())
            records.append(row)
        results[kind]=records
        print(kind, [r['accuracy'] for r in records], flush=True)
    pairs={}
    for kind in ('historica','visual'):
        for other in ('mlp','mlp_compacta','cnn','adapter','adapter_tasa','raw',kind+'_barajada'):
            pairs[kind+'-'+other]=interval([r['accuracy']-s['accuracy'] for r,s in zip(results[kind],results[other])])
        pairs[kind+'-apagada']=interval([r['accuracy']-r['off_accuracy'] for r in results[kind]])
    pairs['visual-historica']=interval([r['accuracy']-s['accuracy'] for r,s in zip(results['visual'],results['historica'])])
    test_sha=sha(DATA/'test.bin')
    npz=OUT/'predicciones.npz'
    np.savez_compressed(npz,**arrays)
    restored=np.load(npz)
    for kind,rs in results.items():
        for r in rs:
            yp=restored[f"{kind}_{r['seed']}"]
            yi=restored['labels']
            assert int((yp==yi).sum())==r['correct']
            assert np.bincount(yi[yp==yi],minlength=100).tolist()==r['per_class']
    write(OUT/'examen.json',dict(n=10000,test_sha256=test_sha,seal_sha256=sha(seal_path),
                                 predictions_sha256=sha(npz),arms=results,contrasts=pairs))


if __name__=='__main__':
    main()
