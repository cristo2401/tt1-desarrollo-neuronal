"""Recrea las vidas conjuntas y evalúa las mismas imágenes con cada ruta congelada."""
from pathlib import Path
import json
import numpy as np
import torch
from data import DATASETS, SEEDS, image_tensors, partition, read_images, stream, signature
from run import Life, ORIGINAL, OUT, read_records


def main():
    target = OUT.parent / "route_diagnostics"
    target.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    bank = read_records(ORIGINAL / "discovery/evo.jsonl")
    for name in DATASETS:
        images, labels = read_images(name)
        classes = int(labels.max()) + 1
        _, tokens = image_tensors(images, partition(labels, classes)[0])
        y = torch.from_numpy(labels).cuda()
        for seed in SEEDS:
            source = json.loads((OUT / f"{name}_{seed}_joint.json").read_text())
            flow = stream(labels, classes, seed)
            life = Life(name, "joint", seed, tokens, y, classes, flow, bank)
            replay = life.execute(labels)
            assert replay["stream_hash"] == source["stream_hash"] and replay["exam_hash"] == source["exam_hash"]
            assert [r["choice"] for r in replay["events"]] == [r["choice"] for r in source["events"]]
            chosen = {}
            frozen = {kind.value: 0 for kind in life.model.kinds}
            trained = []
            blind_by_block = []
            with torch.inference_mode():
                for j, chunk in enumerate(np.array_split(life.exam, (len(life.exam) + 255) // 256)):
                    route = life.route(chunk, 1., 20000+j)[0]
                    kind = life.model.kinds[route].value
                    chosen[kind] = chosen.get(kind, 0) + len(chunk)
                    for r, k in enumerate(life.model.kinds):
                        frozen[k.value] += int((life.predict(chunk,r).argmax(-1)==y[chunk]).sum())
                for j, g in enumerate(life.groups):
                    group = life.exam[np.isin(labels[life.exam],g)]
                    blind_by_block.append(int(life.evaluate(group,1.,20000+j).sum()))
                    hits = sum(int((life.predict(chunk,life.routes[j]).argmax(-1)==y[chunk]).sum()) for chunk in np.array_split(group,5))
                    trained.append(hits)
            row = dict(dataset=name,seed=seed,original=source["top1"],rerun=replay["top1"],
                       frozen_route_counts=chosen,fixed_route_accuracy={k:v/len(life.exam) for k,v in frozen.items()},
                       original_training_route_oracle=sum(trained)/len(life.exam), grouped_unlabelled=sum(blind_by_block)/len(life.exam),events=replay["events"])
            (target/f"{name}_{seed}.json").write_text(json.dumps(row,indent=2)+"\n")

if __name__ == "__main__":
    main()
