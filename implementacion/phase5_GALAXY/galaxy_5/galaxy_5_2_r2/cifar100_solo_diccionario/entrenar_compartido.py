from red_pura import PLANS,build
from entrenar_puro import OUT,SEEDS,fit
from modelos import Images,init,write
import torch


if __name__=='__main__':
    init()
    for v in PLANS:
        net=build('compartida',v,731)
        loss=net(torch.randn(8,3,32,32)).square().mean()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    data=Images()
    opts=[fit(data,v,601011,rate,12,'seleccion','compartida') for v in PLANS for rate in (.001,.0025)]
    selected={}
    for iscontrol in (False,True):
        row=max([r for r in opts if (r['variant']=='control_lineal')==iscontrol],key=lambda r:r['correct'])
        selected['control' if iscontrol else 'principal']={k:v for k,v in row.items() if k!='history'}
    write(OUT/'compartida'/'seleccion.json',selected)
    for i,seed in enumerate(SEEDS):
        for role,r in selected.items():
            if role=='principal' or i<3:
                fit(data,r['variant'],seed,r['lr'],100,'final','compartida')
