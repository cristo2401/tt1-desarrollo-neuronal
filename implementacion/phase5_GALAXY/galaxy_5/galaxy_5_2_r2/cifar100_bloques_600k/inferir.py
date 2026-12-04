"""Predicción del modelo elegido en validación. Admite CPU y CUDA."""
import argparse
import contextlib
import json
import os
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from PIL import Image
from red import Diccionario600k, HERE

DEFAULT=HERE/'modelo_600k.pt'


def cargar(path=DEFAULT,device=None):
    device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    payload=torch.load(path,map_location='cpu',weights_only=True)
    net=Diccionario600k(payload['architecture'],payload['variant'],payload['seed'],payload['library_program'])
    net.load_state_dict(payload['weights'],strict=True)
    net=net.to(device).eval()
    return net,payload


@torch.inference_mode()
def clasificar(imagen,net,info):
    device=next(net.parameters()).device
    rgb=imagen.convert('RGB').resize((32,32),Image.Resampling.BILINEAR)
    x=torch.from_numpy(np.array(rgb)).permute(2,0,1).unsqueeze(0).to(device).float()
    mu=info['mu'].reshape(1,3,1,1).to(device)
    sigma=info['sigma'].reshape(1,3,1,1).to(device)
    x=((x-mu)/sigma).contiguous(memory_format=torch.channels_last)
    precision=torch.autocast('cuda',dtype=torch.bfloat16) if device.type=='cuda' else contextlib.nullcontext()
    with precision:
        logits=(net(x).float()+net(x.flip(-1)).float())/2
    values,inds=logits.softmax(1)[0].topk(5)
    return [dict(clase=info['classes'][int(i)],probabilidad=float(v)) for i,v in zip(inds,values)]


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('imagen',type=Path)
    ap.add_argument('--pesos',type=Path,default=DEFAULT)
    ap.add_argument('--dispositivo',choices=['cpu','cuda'])
    args=ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    net,info=cargar(args.pesos,args.dispositivo)
    with Image.open(args.imagen) as img:
        print(json.dumps(clasificar(img,net,info),ensure_ascii=False,indent=2))
