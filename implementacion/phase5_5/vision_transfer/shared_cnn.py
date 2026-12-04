"""Exploratorio: mismo extractor espacial entrenable, distintas políticas de crecimiento."""
import json
import torch
from torch import nn

from data import DATASETS, image_tensors, partition, read_images, stream
from run import Life, ORIGINAL, OUT, read_records


def spatial_extractor(channels):
    return nn.Sequential(
        nn.Conv2d(channels,24,3,padding=1), nn.GroupNorm(4,24), nn.GELU(), nn.MaxPool2d(2),
        nn.Conv2d(24,48,3,padding=1), nn.GroupNorm(6,48), nn.GELU(), nn.MaxPool2d(2),
        nn.Conv2d(48,48,3,padding=1), nn.GroupNorm(6,48), nn.GELU()
    )


class VisualLife(Life):
    def __init__(self, dataset, policy, seed, pixels, tokens, y, classes, flow, bank):
        # The original organism now receives 48-channel visual tokens.
        super().__init__(dataset, policy, seed, tokens, y, classes, flow, bank, model_input_dimension=48)
        self.x = pixels
        self.route_inputs = tokens
        torch.manual_seed(seed + 40000)
        self.spatial = spatial_extractor(pixels.shape[1]).cuda().to(memory_format=torch.channels_last)
        self.model.add_module("spatial_features", self.spatial)
        self.opt.add_param_group({"params":self.spatial.parameters()})

    def predict(self, idx, route):
        features = self.spatial(self.x[idx]).flatten(2).transpose(1,2)
        return self.model(features,mode="hard",forced_index=route)[0]


def main():
    output = OUT.parent/"results_shared_cnn"
    output.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    bank=read_records(ORIGINAL/"discovery/evo.jsonl")
    for name in DATASETS:
        images,labels=read_images(name)
        classes=int(labels.max())+1
        pixels,tokens=image_tensors(images,partition(labels,classes)[0])
        y=torch.from_numpy(labels).cuda()
        for seed in range(911,916):
            flow=stream(labels,classes,seed)
            for policy in ("joint","phenotype","fixed","fixed_conv1d","random_branch"):
                out=output/f"{name}_{seed}_{policy}.json"
                if out.exists():
                    continue
                life=VisualLife(name,policy,seed,pixels,tokens,y,classes,flow,bank)
                record=life.execute(labels)
                record.update(curriculum="shared_cnn",steps_per_block=64)
                tmp=out.with_suffix(".partial")
                tmp.write_text(json.dumps(record,indent=2)+"\n")
                tmp.replace(out)
                print(name,seed,policy,record["top1"],flush=True)
                del life

if __name__=="__main__":
    main()
