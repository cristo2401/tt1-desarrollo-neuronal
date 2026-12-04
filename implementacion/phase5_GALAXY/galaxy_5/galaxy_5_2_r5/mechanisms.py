from collections import defaultdict

import torch

from arena import OUT, ROOT, episodes
from experiment import files, get_group, groups, verify
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from stats import interval


STORE=ROOT/"mechanism_artifacts"


def predict(model,x,ablate_write,ablate_hold):
    branch=model.branch
    state=x.new_zeros(len(x),48)
    try:
        branch.use_writer.fill_(not ablate_write)
        _,state=model.step(x[:,0],state)
        branch.use_writer.fill_(True)
        branch.use_gate.fill_(not ablate_hold)
        _,state=model.step(x[:,1],state)
        branch.use_gate.fill_(True)
        tokens,_=model.step(x[:,2],state)
        return model.head((tokens+model.body(tokens)).mean(1))
    finally:
        branch.use_writer.fill_(True)
        branch.use_gate.fill_(True)


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with worker_lock(STORE/".lock"):
        verify(load_json(OUT/"complete.json")["files"])
        protocol=files([OUT/"complete.json",ROOT/"MECHANISMS.md",ROOT/"mechanisms.py"])
        freeze=STORE/"seal.json"
        if not freeze.exists():
            save_json(freeze,dict(files=protocol))
        assert load_json(freeze)["files"]==protocol
        if (STORE/"complete.json").exists():
            verify(load_json(STORE/"complete.json")["files"])
            return
        device=load_json(OUT/"protocol.json")["device"]
        lib=load_json(OUT/"library.json")["candidates"]
        rows=[]
        for g in range(len(groups("eval"))):
            ids,_,_,models,_=get_group(g,lib)
            for i,rid in enumerate(ids):
                model=models[4*i+3].to(device).eval()
                r=dict(id=rid)
                rows.append(r)
                weights=4*model.branch.position.tanh()
                weights=weights-weights.mean()
                r["spatial_weights"]=weights.tolist()
                for d in ("geometry","joint"):
                    x,y=episodes(rid,"mechanism",d,2,512)
                    x,y=x.to(device),y.to(device)
                    native=model(x)[0]
                    same=predict(model,x,False,False)
                    assert torch.equal(native,same)
                    def accuracy(z):
                        return float((z.argmax(1)==y).double().mean())
                    values={"native":accuracy(native)}
                    for k,a,b in (("without_writer",True,False),("without_gate",False,True),("without_both",True,True)):
                        values[k]=accuracy(predict(model,x,a,b))
                    for t,name in ((0,"update_at_write"),(1,"update_at_distractor")):
                        values[name]=float((x[:,t].mean(1)@model.branch.gate_weight+model.branch.bias).sigmoid().mean())
                    if d=="joint":
                        perm=torch.arange(48,device=device)
                        perm[:7],perm[40:47]=perm[40:47].clone(),perm[:7].clone()
                        values["map_to_known"]=accuracy(model(x[...,perm])[0])
                        shuffle=torch.arange(48,device=device)
                        shuffle[40:47]=shuffle[40:47].roll(1)
                        values["rotate_reserved"]=accuracy(model(x[...,shuffle])[0])
                    r[d]=values
        summary={}
        for d in ("geometry","joint"):
            values=[r[d] for r in rows]
            summary[d]={k:interval([v[k] for v in values]) for k in values[0]}
            for k in ("without_writer","without_gate","without_both","map_to_known","rotate_reserved"):
                if k in values[0]:
                    summary[d][k+"_minus_native"]=interval([v[k]-v["native"] for v in values])
        save_json(STORE/"results.json",dict(rows=rows,summary=summary))
        verify(protocol)
        save_json(STORE/"complete.json",dict(files=files([freeze,STORE/"results.json"])))


if __name__=="__main__":
    run()
