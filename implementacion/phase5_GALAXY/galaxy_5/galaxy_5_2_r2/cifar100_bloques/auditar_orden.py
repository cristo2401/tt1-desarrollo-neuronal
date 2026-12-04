"""Diagnóstico estructural de los menús en imágenes de selección, sin consultar el test."""
import json
import torch
from modelos import Images, OUT, init, model, write


@torch.inference_mode()
def main():
    init()
    images=Images()
    roots=json.loads((OUT/'menus.json').read_text())['roots']
    specs=json.loads((OUT/'seleccion.json').read_text())
    x=images.x[images.select[:256]]
    pairs={}
    for label in ('historica','visual'):
        rows=[]
        for idx, entry in enumerate(roots):
            one=model(label,entry['programs'][label],184903).eval()
            key=label+'_barajada'
            other=model(key,entry['programs'][key],184903).eval()
            a=one(x)
            b=other(x)
            rows.append(dict(root=idx,max_abs_logit=float((a-b).abs().max()),
                             exact_same_logits=bool(torch.equal(a,b)),classes_changed=int((a.argmax(1)!=b.argmax(1)).sum())))
        pairs[label]=rows
    write(OUT/'auditoria_orden.json',dict(seed=184903,validation_images=256,root_pairs=pairs,
          winners={k:specs[k]['root_index'] for k in ('historica','historica_barajada','visual','visual_barajada')}))

if __name__=='__main__':
    main()
