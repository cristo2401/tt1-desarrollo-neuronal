import math

import torch

from channels import OUT, RESERVED, ROOT, episodes, seed
from experiment import files,verify
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from run_r6 import family, restored, source
from stats import interval


STORE=ROOT/"sensor_artifacts"


def competing(x,channels,rid):
    reserved=torch.tensor(RESERVED)
    indices=(channels[::2,None]==reserved).long().argmax(1)
    gen=torch.Generator().manual_seed(seed("decoy",rid))
    shift=torch.randint(1,len(reserved),(len(indices),),generator=gen)
    nuisance=reserved[(indices+shift)%len(reserved)].repeat_interleave(2)
    signs=(2*torch.randint(2,(len(indices),),generator=gen)-1).repeat_interleave(2)
    z=x.clone()
    z[torch.arange(len(z)),0,:,nuisance]+=1.5*math.sqrt(6/8)*signs[:,None]
    assert torch.all(nuisance!=channels)
    return z,nuisance


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with worker_lock(STORE/".lock"):
        verify(load_json(OUT/"complete.json")["files"])
        seal=STORE/"protocol.json"
        expected=files([ROOT/"MECHANISM.md",ROOT/"sensor_check.py",OUT/"complete.json"])
        if not seal.exists():
            save_json(seal,dict(files=expected))
        assert load_json(seal)["files"]==expected
        if (STORE/"complete.json").exists():
            verify(load_json(STORE/"complete.json")["files"])
            return
        device=load_json(OUT/"protocol.json")["device"]
        lib,sel=source()
        rows=[]
        for g in range(6):
            ids,_,_,base=family("fresh",g,lib,sel,device)
            models=restored(ids,base,"fresh",g,"shared")
            for rid,m in zip(ids,models):
                m.to(device)
                x,y,channels=episodes(rid,"decoy","joint",2,512)
                xx,decoy=competing(x,channels,rid)
                y=y.to(device)
                assert torch.equal(x[:,1:],xx[:,1:])
                rec=dict(id=rid)
                for cond,panel in (("clean",x),("competing",xx)):
                    panel=panel.to(device)
                    enc=m.encode(panel)
                    logits=m.core(enc)[0]
                    assert torch.equal(logits,m(panel)[0])
                    # Match the ordinary encoder's lift, replacing only its weights at the write.
                    forced=enc.clone()
                    avg=panel[:,0,:,:47].mean(-1,keepdim=True).expand(-1,-1,4)
                    forced[:,0,:,:47]=m.lift(avg)
                    control=m.core(forced)[0]
                    w=m.weights(panel[:,0,:,:47].transpose(-1,-2)).mean(-1)
                    rec[cond]=dict(native=float((logits.argmax(1)==y).double().mean()),
                        uniform_write=float((control.argmax(1)==y).double().mean()),
                        target_weight=float(w.gather(1,channels.to(device)[:,None]).mean()),
                        distractor_weight=float(w.gather(1,decoy.to(device)[:,None]).mean()))
                rows.append(rec)
        summary={s:{k:interval([r[s][k] for r in rows]) for k in rows[0][s]} for s in ("clean","competing")}
        summary["decoy_minus_clean"]=interval([r["competing"]["native"]-r["clean"]["native"] for r in rows])
        summary["uniform_minus_learned_clean"]=interval([r["clean"]["uniform_write"]-r["clean"]["native"] for r in rows])
        save_json(STORE/"results.json",dict(rows=rows,summary=summary))
        save_json(STORE/"complete.json",dict(files=files([seal,STORE/"results.json"])))


if __name__=="__main__":
    run()
