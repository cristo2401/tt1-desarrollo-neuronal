import argparse
import contextlib
import json
import numpy as np
from PIL import Image
import torch
from red_pura import HERE,build


def cargar(path=None,device=None):
    p=torch.load(path or HERE/'solo_diccionario_600k.pt',map_location='cpu',weights_only=True)
    net=build(p.get('architecture','local'),p['variant'],p['seed'])
    net.load_state_dict(p['state'])
    return net.to(device or ('cuda' if torch.cuda.is_available() else 'cpu')).eval(),p


@torch.inference_mode()
def logits_dos_vistas(net, images):
    precision = torch.autocast('cuda', dtype=torch.bfloat16) if images.is_cuda else contextlib.nullcontext()
    with precision:
        native = net(images).float()
        mirror = net(images.flip(-1)).float()
    return native, (native + mirror) / 2


@torch.inference_mode()
def clasificar(img,net,p):
    device=next(net.parameters()).device
    arr=np.asarray(img.convert('RGB').resize((32,32),Image.Resampling.BILINEAR)).copy()
    x=torch.from_numpy(arr).permute(2,0,1).to(device).float()
    x=((x-p['mu'].to(device)[:,None,None])/p['sigma'].to(device)[:,None,None])[None]
    _, scores = logits_dos_vistas(net, x)
    val,idx=scores.softmax(1)[0].topk(5)
    return [{'clase':p['classes'][int(i)],'probabilidad':float(v)} for i,v in zip(idx,val)]


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('imagen')
    ap.add_argument('--pesos')
    ap.add_argument('--dispositivo',choices=('cuda','cpu'))
    args=ap.parse_args()
    net,p=cargar(args.pesos,args.dispositivo)
    with Image.open(args.imagen) as img:print(json.dumps(clasificar(img,net,p),ensure_ascii=False,indent=2))
