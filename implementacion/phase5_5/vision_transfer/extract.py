"""Frozen DINOv2 embeddings. Run once before fitting the DINO linear heads."""
import argparse
import hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import Dinov2Model
from data import CACHE, DATASETS, read_images

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=CACHE / "dinov2-small")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--cache", type=Path, default=CACHE / "features")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.cache.mkdir(parents=True, exist_ok=True)
    weights = Path(args.model) / "model.safetensors"
    with weights.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1":
        raise ValueError("El archivo de DINOv2 no corresponde a los pesos del piloto")
    model = Dinov2Model.from_pretrained(args.model, local_files_only=True).cuda().eval()
    print("DINO backbone", sum(p.numel() for p in model.parameters()), flush=True)
    mean = torch.tensor([.485, .456, .406], device="cuda").view(1, 3, 1, 1)
    sd = torch.tensor([.229, .224, .225], device="cuda").view(1, 3, 1, 1)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for name in args.datasets:
            images, labels = read_images(name)
            output = []
            for batch in torch.from_numpy(images).split(256):
                x = batch.cuda().float().div_(255).expand(-1, 3, -1, -1)
                x = F.interpolate(x, (98, 98), mode="bicubic", align_corners=False, antialias=True).clamp_(0, 1)
                features = model((x - mean) / sd).last_hidden_state[:, 0]
                output.append(features.cpu().to(torch.float16))
            target = args.cache / (name + ".pt")
            tmp = target.with_suffix(".partial")
            torch.save(dict(features=torch.cat(output), labels_hash=hashlib.sha256(labels.tobytes()).hexdigest(),
                            backbone=sum(p.numel() for p in model.parameters())), tmp)
            tmp.replace(target)
            print(name, len(labels), flush=True)

if __name__ == "__main__":
    main()
