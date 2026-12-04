"""Re-encode every public and judge example from raw corpus tensors and the saved reader weights."""
import torch

from base61 import OUT, PANELS
from neurodev_galaxy2.durability import load_json, load_checkpoint, save_json
from readers61 import pointer, splits
from refine_data61 import IDS, partition
from sensors53 import dataset, DOMAINS, NATIVE, summaries
from sensor_entry53 import ReproducibleReader
from train_r12 import configure


def main():
    device = torch.device(configure())
    n = load_json(OUT/"choice.json")["n"]
    result = {"readers":0, "vectors":0, "max_abs":0., "device":str(device)}
    hashes = set()
    for k,domain in enumerate(DOMAINS):
        x,y,historical = dataset(k)
        for lives,groups in ((range(n),splits(k,y,historical)),(IDS,partition(k,y,historical))):
            for p in PANELS:
                roles = {r:groups[r+"_"+p] for r in ("experience","recovery","judge")}
                data = {r:x[ix].to(device) for r,ix in roles.items()}
                for i in lives:
                    w = pointer("weights",p,i,k)
                    digest = load_json(w)["sha256"]
                    assert digest not in hashes
                    hashes.add(digest)
                    model = ReproducibleReader(domain,len(NATIVE[k])).to(device).eval()
                    source = load_checkpoint(w,device=device)
                    assert (source["domain"],source["life"],source["panel"]) == (domain,i,p)
                    model.load_state_dict(source["state"])
                    for r,ix in roles.items():
                        old = load_checkpoint(pointer(r,p,i,k),device=torch.device("cpu"))
                        assert torch.equal(old["ids"],torch.as_tensor(ix)) and torch.equal(old["y"],torch.as_tensor(y[ix]))
                        prob = summaries(model,data[r])
                        error = (prob-old["prob"]).abs().max().item()
                        result["max_abs"] = max(result["max_abs"],error)
                        torch.testing.assert_close(prob,old["prob"],rtol=2e-5,atol=2e-6)
                        result["vectors"] += len(ix)
                    result["readers"] += 1
    result["unique_weight_hashes"] = len(hashes)
    path = OUT/"reader_audit.json"
    if path.exists():
        previous = load_json(path)
        assert previous["readers"]==result["readers"] and previous["vectors"]==result["vectors"]
    else:
        save_json(path,result)
    print("Auditoría de lectores", result,flush=True)


if __name__=="__main__":
    main()
