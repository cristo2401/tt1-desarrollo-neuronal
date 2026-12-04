"""Repeat the primary readout without vmap and intervene on individual sensor weights."""
import torch

from experiment import files, verify
from neurodev_galaxy2.durability import load_json, save_json
from run_r7 import ancestry, create, parents, restore
from scenes import ARMS, OUT, ROOT, measures, scenes
from stats import interval

ANALYSIS=ROOT/"analysis"


def batches(model,x):
    return torch.cat([model(part)[0].argmax(-1) for part in x.split(128)])


def intervened(model,x,one,two):
    outputs=[]
    for xs,a,b in zip(x.split(128),one.split(128),two.split(128),strict=True):
        sensors=xs[:,0,:,:47].transpose(1,2)
        weights=model.weights(sensors,xs[:,0,:,48])
        j=torch.arange(len(xs),device=xs.device)
        modified=weights.clone()
        modified[j,a]=weights[j,b]
        modified[j,b]=weights[j,a]
        mix=sensors.transpose(1,2)@modified
        first=torch.cat((model.base.lift(mix),xs[:,0,:,47:48]),-1)
        later=model.base.encode(xs[:,1:,:,:48])
        outputs.append(model.base.core(torch.cat((first[:,None],later),1))[0].argmax(-1))
    return torch.cat(outputs)


def mechanism(model,rid,device):
    x,y,other,t,c=[v.to(device) for v in scenes(rid,"mechanism","joint",2,256)]
    a=torch.full_like(t,36)
    b=torch.full_like(t,37)
    assert ((t!=a)&(c!=b)&(t!=b)&(c!=a)).all()
    row={}
    for name,z in (("native",batches(model,x)),("swap",intervened(model,x,t,c)),("sham",intervened(model,x,a,b))):
        conflict=y!=other
        counts=measures(z,y)
        row[name]=dict(correct=counts["correct"]/counts["n"],paired=counts["both_correct"]/counts["conflicting_pairs"],
            follows_other=float((z[conflict]==other[conflict]).double().mean()))
    return row


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device=load_json(OUT/"protocol.json")["device"]
    for name in ("protocol","fit_seal","complete"):
        verify(load_json(OUT/f"{name}.json")["files"])
    assert (OUT/"protocol.json").stat().st_mtime_ns <= (OUT/"fit_seal.json").stat().st_mtime_ns <= min(p.stat().st_mtime_ns for p in (OUT/"test").glob("*.json"))
    _,(lib,selected)=ancestry()
    rows={}
    for name in ("fresh","inherited"):
        rows[name]=[]
        for g in range(6):
            ids,_,_,base=parents(name,g,lib,selected,device)
            saved=load_json(OUT/"test"/f"{name}_{g}.json")["rows"]
            assert [r["id"] for r in saved]==ids
            res=[dict(id=r,checks={},energy_max_diff=0.) for r in ids]
            for arm in ARMS:
                models=restore(create(base,ids,arm),ids,name,g,arm)
                for i,(rid,m) in enumerate(zip(ids,models,strict=True)):
                    x,y,_,t,c=[v.to(device) for v in scenes(rid,"test","joint",2,256)]
                    j=torch.arange(len(y),device=device)
                    val=x[:,0,:,:47].transpose(1,2)
                    if arm=="blind":
                        res[i]["energy_max_diff"]=float((val[j,t].square().sum(-1)-val[j,c].square().sum(-1)).abs().max())
                    m.to(device)
                    pred=batches(m,x)
                    observed=measures(pred,y)
                    expected=saved[i]["arms"][arm]
                    # A single argmax close to a tie can vary slightly across GPU batching.
                    # Preserve the full difference in every count and stop on multiple discrepant net decisions.
                    diffs={k:val-expected["cells"]["joint_2"][k] for k,val in observed.items() if val!=expected["cells"]["joint_2"][k]}
                    res[i]["checks"][arm]=dict(native_differences=diffs)
                    assert all(abs(d)<=1 for d in diffs.values()),(rid,arm,diffs)
                    alternate=x.clone()
                    alternate[:,0,:,48]=x[j^1,0,:,48]
                    swapped=batches(m,alternate)
                    assert torch.equal(swapped,pred[j^1]),(rid,arm)
                    actual=measures(swapped,y)
                    diff={k:v-expected["controls"]["cue_swap"][k] for k,v in actual.items() if v!=expected["controls"]["cue_swap"][k]}
                    res[i]["checks"][arm]["cue_vs_state_swap_differences"]=diff
                    assert all(abs(d)<=1 for d in diff.values()),(rid,arm,diff)
                    res[i]["checks"][arm]["trainable_params"]=sum(p.numel() for p in m.parameters() if p.requires_grad)
                    res[i]["checks"][arm]["total_params"]=sum(p.numel() for p in m.parameters())
                    if arm=="learned":
                        res[i]["mechanism"]=mechanism(m,rid,device)
            rows[name].extend(res)
    cohorts={}
    for name,group in rows.items():
        arm={cond:{key:interval([r["mechanism"][cond][key] for r in group]) for key in ("correct","paired","follows_other")} for cond in ("native","swap","sham")}
        delta={k:interval([r["mechanism"][k]["follows_other"]-r["mechanism"]["native"]["follows_other"] for r in group]) for k in ("swap","sham")}
        cohorts[name]=dict(conditions=arm,delta_follows_other=delta)
    checks=[chk for group in rows.values() for r in group for chk in r["checks"].values()]
    summary=dict(rows=rows,cohorts=cohorts,comparisons=2*len(checks),
        exact_comparisons=sum(not c[k] for c in checks for k in ("native_differences","cue_vs_state_swap_differences")),
        energy_max_diff=max(r["energy_max_diff"] for group in rows.values() for r in group))
    save_json(ANALYSIS/"verification.json",summary)
    save_json(ANALYSIS/"verification_seal.json",dict(files=files([ANALYSIS/"verification.json",ROOT/"MECHANISM.md",ROOT/"verify_r7.py",OUT/"complete.json"])))
    print("Comparaciones idénticas",summary["exact_comparisons"],"/",summary["comparisons"])


if __name__=="__main__":
    main()
