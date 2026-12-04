import math
import numpy as np
import torch
from red_pura import HERE,PHASE,LIB
from entrenar_puro import OUT,SEEDS
from inferir_puro import cargar,clasificar
from ajustar import save,read,predictions
from modelos import init,DATA,load,Images,write,sha
from PIL import Image


def paired(x):
    a=np.array(x)
    lo={3:4.30265273,5:2.77644511}[len(a)]*a.std(ddof=1)/math.sqrt(len(a))
    return dict(media=float(a.mean()),inferior=float(a.mean()-lo),superior=float(a.mean()+lo),individuos=a.tolist())


def main():
    init()
    arms={}
    for architecture in ('local','compartida'):
        base=OUT if architecture=='local' else OUT/'compartida'
        sel=read(base/'seleccion.json')
        for role,spec in sel.items():
            rs=[]
            for seed in SEEDS[:3 if role=='control' else 5]:
                sub=base/'final'/f"{spec['variant']}_{seed}_{spec['lr']}"
                r=read(sub/'resultado.json')
                assert r['steps']==17500 and r['epochs']==100 and sha(HERE/r['weights'])==r['sha256']
                rs.append({k:v for k,v in r.items() if k!='history'})
            arms[architecture+'_'+role]=rs
    roles=('local_principal','compartida_principal')
    best_role=max(roles,key=lambda k:np.mean([r['correct'] for r in arms[k]]))
    chosen=max(arms[best_role],key=lambda r:r['correct'])
    classes=(DATA/'fine_label_names.txt').read_text().strip().splitlines()
    file=HERE/'solo_diccionario_600k.pt'
    cp=torch.load(HERE/chosen['weights'],weights_only=True,map_location='cpu')
    if not file.exists():save(file,{**cp,'classes':classes,'source_sha256':chosen['sha256'],'wiring_seed':731009,
                                    'parameters':{'bloques':518400,'salida':81600}})
    net,p=cargar(file,'cuda')
    assert p['source_sha256']==chosen['sha256'] and p['classes']==classes and all(torch.equal(v,p['state'][k]) for k,v in cp['state'].items())
    seal=dict(chosen=chosen,best_role=best_role,arms=arms,deploy_sha256=sha(file),hashes={f.name:sha(f) for f in
              (HERE/'PROTOCOLO.md',HERE/'red_pura.py',HERE/'verificar.py',HERE/'inferir_puro.py',HERE/'entrenar_puro.py',
               HERE/'evaluar_puro.py',HERE/'entrenar_compartido.py',HERE/'auditar_red.py',OUT/'equivalencia_redes.json',LIB,OUT/'equivalencia.json',OUT/'programas.json',OUT/'seleccion.json',OUT/'split.json',DATA/'train.bin',
               PHASE/'cifar100_bloques_600k/ajustar.py',PHASE/'cifar100_bloques/modelos.py')})
    seal['seleccion_compartida_sha256']=sha(OUT/'compartida/seleccion.json')
    sealpath=OUT/'cierre_preexamen.json'
    if sealpath.exists():assert read(sealpath)==seal
    else:write(sealpath,seal)
    data=Images()
    assert data.split_hash==read(OUT/'split.json')
    x,y=load('test')
    xx=data.normalize(x)
    pred={'labels':y.cpu().numpy().astype('uint8')}
    results={}
    for role,rows in arms.items():
        results[role]=[]
        for r in rows:
            model,desc=cargar(HERE/r['weights'],'cuda')
            assert sum(w.numel() for w in model.parameters())==600000
            assert torch.equal(desc['mu'],data.mu.flatten().cpu()) and torch.equal(desc['sigma'],data.sigma.flatten().cpu())
            one,flip=predictions(model,xx)
            vals={}
            outputs={'una_vista':one,'espejo':flip}
            if r['variant']=='memoria':
                model.leer_estado=False
                _,without=predictions(model,xx)
                outputs['espejo_estado_cero']=without
            for mode,hat in outputs.items():
                key=f"{role}_{r['seed']}_{mode}"
                pred[key]=hat.cpu().numpy().astype('uint8')
                vals[mode]=int((hat==y).sum())/100
            results[role].append(dict(seed=r['seed'],**vals))
    np.savez_compressed(OUT/'predicciones.npz',**pred)
    checks=[]
    reference=pred[f"{best_role}_{chosen['seed']}_espejo"]
    for i in (0,131,396,850,1185,2492,4029,5555,6100,7128,8178,9943):
        img=Image.fromarray(x[i].permute(1,2,0).cpu().numpy())
        guess=clasificar(img,net,p)[0]['clase']
        checks.append(guess==classes[int(reference[i])])
    assert sum(checks)>=11,(sum(checks),len(checks))
    raw=np.memmap(DATA/'test.bin',mode='r',dtype=np.uint8).reshape(-1,3074)
    restored=np.load(OUT/'predicciones.npz')
    assert np.array_equal(raw[:,1],restored['labels']) and np.all(np.bincount(raw[:,1])==100)
    for role,rs in results.items():
        for r in rs:
            for key in r.keys()-{'seed'}:
                assert (restored[f"{role}_{r['seed']}_{key}"]==raw[:,1]).sum()/100==r[key]
    summaries={k:{mode:paired([r[mode] for r in rs]) for mode in ('una_vista','espejo')} for k,rs in results.items()}
    diffs={arch:{mode:paired([a[mode]-b[mode] for a,b in zip(results[arch+'_principal'],results[arch+'_control'])]) for mode in ('una_vista','espejo')} for arch in ('local','compartida')}
    state_effect={role:paired([r['espejo']-r['espejo_estado_cero'] for r in rows]) for role,rows in results.items() if 'espejo_estado_cero' in rows[0]}
    write(OUT/'examen.json',dict(efecto_del_estado=state_effect,n=len(y),test_sha256=sha(DATA/'test.bin'),seal_sha256=sha(sealpath),
        resultados=results,resumen=summaries,diferencia_con_control=diffs,entregada=chosen['seed'],ganador=best_role,
        predicciones_sha256=sha(OUT/'predicciones.npz'),inferencia_individual_verificada=sum(checks)))
    print(summaries,diffs,flush=True)


if __name__=='__main__':
    main()
