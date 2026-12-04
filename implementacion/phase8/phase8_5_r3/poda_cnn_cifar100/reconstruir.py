"""Reconstruye los brazos original y cnn del piloto mixed y preserva su estado final."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/"phase5_5/vision_transfer/cnn_controller"))
from mixed import (DIR, MIXED, ORIGINAL, TARGET_SEEDS, WARM, Life, ResidualLife, image_tensors,
                   install, install_cnn, partition, read_images, read_records, stream, write_json)
from experiment import BASE

SEEDS=tuple(TARGET_SEEDS)
ARMS=("original","cnn")
def hashfile(path):
    return sha256(path.read_bytes()).hexdigest()

def initialize(arm,seed,pixels,tokens,y,flow,bank):
    if arm=="cnn":
        return Life("cifar100","cnn",seed,pixels,y,100,flow,bank)
    return ResidualLife("cifar100","joint",seed,pixels,tokens,y,100,flow,bank)

def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark=False
    images,labels=read_images("cifar100")
    parts=partition(labels,100)
    pixels,tokens,stats=image_tensors(images,parts[0],return_stats=True)
    y=torch.from_numpy(labels).cuda()
    bank=read_records(ORIGINAL/"discovery/evo.jsonl")
    output=HERE/"pesos"
    output.mkdir(exist_ok=True)
    for seed in SEEDS:
        flow=stream(labels,100,seed,mixed=True,steps=256,parts=parts)
        for arm in ARMS:
            stem=output/f"{seed}_{arm}"
            if stem.with_suffix(".pt").exists() and stem.with_suffix(".json").exists():
                continue
            life=initialize(arm,seed,pixels,tokens,y,flow,bank)
            donor=DIR/f"fashion_{seed}.pt" if arm=="original" else WARM/f"fashion_{seed}_cnn.pt"
            saved=torch.load(donor,map_location="cpu",weights_only=True)
            if arm=="original":
                install(life,saved)
            else:
                install_cnn(life.model,{"state_dict":saved["weights"]})
            row=life.execute(labels,mixed=True)
            history=json.loads((MIXED/f"cifar100_{seed}_{arm}.json").read_text())
            assert all(row[k]==history[k] for k in ("n","stream_hash","exam_hash","seed"))
            assert hashfile(donor)==history["donor_sha256"]
            payload=dict(weights=life.model.state_dict(),seed=seed,arm=arm,mean=stats[0].cpu(),sd=stats[1].cpu(),
                         source_hash=hashfile(donor),arch=[k.value for k in life.model.kinds] if arm=="original" else [])
            if arm=="original":
                payload.update(counts=life.counts,genome=life.genome,previous=life.previous,
                               running=life.running,descriptors=life.descriptors,selector_hash=hashfile(BASE))
            tmp=stem.with_suffix(".partial")
            torch.save(payload,tmp)
            tmp.replace(stem.with_suffix(".pt"))
            row.update(arm=arm,historical_hits=history["correct"],historical_params=history["params"],
                       historical_events=history["events"],weights_sha256=hashfile(stem.with_suffix(".pt")))
            write_json(stem.with_suffix(".json"),row)
            print(seed,arm,row["top1"],history["top1"],row["params"],history["params"],flush=True)
if __name__=="__main__":
    main()
