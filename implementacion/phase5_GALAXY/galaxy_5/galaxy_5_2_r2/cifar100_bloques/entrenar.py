import argparse
import json
import math
import time

import torch
from modelos import BATCH, EPOCHS, OUT, SEEDS, Images, init, model, sha, train_epoch, write


def checkpoint(path, payload):
    tmp = path.with_suffix('.part')
    torch.save(payload, tmp)
    tmp.replace(path)


def run(images, kind, spec, seed, selection_hash):
    folder = OUT/'pesos'/str(seed)
    folder.mkdir(exist_ok=True, parents=True)
    saved, record = folder/(kind+'.pt'), folder/(kind+'.json')
    if record.exists():
        meta = json.loads(record.read_text())
        assert meta['selection_sha256']==selection_hash and meta['weights_sha256']==sha(saved)
        return
    net = model(kind, spec['row'], seed)
    rate = spec['score']['lr']
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=.0005, fused=True)
    history = []
    if saved.exists():
        state = torch.load(saved, weights_only=True)
        assert (state['selection'],state['seed'],state['kind'])==(selection_hash,seed,kind)
        net.load_state_dict(state['weights'])
        opt.load_state_dict(state['optimizer'])
        history = state['history']
    for ep in range(len(history), EPOCHS):
        lr = rate*(.1+.9*(1+math.cos(math.pi*ep/(EPOCHS-1)))/2)
        for group in opt.param_groups:
            group['lr'] = lr
        torch.cuda.synchronize()
        start = time.monotonic()
        loss = train_epoch(net,opt,images,images.final,seed,ep)
        torch.cuda.synchronize()
        history.append(dict(epoch=ep+1,loss=loss,lr=lr,seconds=time.monotonic()-start))
        checkpoint(saved,dict(weights=net.state_dict(),optimizer=opt.state_dict(),history=history,
                              kind=kind,seed=seed,selection=selection_hash))
    result = dict(kind=kind,seed=seed,weights_sha256=sha(saved),selection_sha256=selection_hash,
                  steps=EPOCHS*(len(images.final)//BATCH),parameters=sum(p.numel() for p in net.parameters()),
                  seconds=sum(h['seconds'] for h in history),history=history)
    write(record,result)
    print('Entrenado',seed,kind,round(result['seconds'],2),'s',flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds',nargs='*',type=int,default=SEEDS,choices=SEEDS)
    args = parser.parse_args()
    init()
    spec_path=OUT/'seleccion.json'
    selection_hash=sha(spec_path)
    specs=json.loads(spec_path.read_text())
    data=Images()
    for seed in args.seeds:
        for kind,spec in specs.items():
            run(data,kind,spec,seed,selection_hash)


if __name__=='__main__':
    main()
