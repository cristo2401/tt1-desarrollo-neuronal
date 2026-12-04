"""Load a trained organism and predict class indices from uint8 images (no labels)."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from experiment import FILE, ORIGINAL, load_controller, read_records
from neurodev_phase55.curriculum import CampaignCondition, _select_existing_for_batch
from neurodev_phase55.modules import ExpertKind, JointModularOrganism
from residual import CONTROL, ResidualBody
from shared_cnn import spatial_extractor


class Predictor:
    def __init__(self, path, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.saved = torch.load(path, map_location="cpu", weights_only=True)
        s = self.saved
        self.residual = s.get("architecture") == "residual"
        policy = CONTROL if self.residual else FILE
        assert s["controller_sha256"] == hashlib.sha256(policy.read_bytes()).hexdigest()
        self.controller = load_controller(policy, torch.device("cpu"))
        self.bank = read_records(ORIGINAL / "discovery/evo.jsonl")
        if self.residual:
            self.model = ResidualBody(s["channels"], s["classes"])
            for kind in s["kinds"][1:]:
                self.model.add_expert(ExpertKind(kind))
        else:
            self.model = JointModularOrganism(
                input_dimension=48,
                classes=s["classes"],
                kinds=tuple(ExpertKind(k) for k in s["kinds"]),
            )
            self.model.add_module("spatial_features", spatial_extractor(s["channels"]))
        self.model.load_state_dict(s["weights"], strict=True)
        self.model.to(self.device).eval()
        conv = self.model.features if self.residual else self.model.spatial_features
        conv.to(memory_format=torch.channels_last)
        self.mean = s["mean"].view(1, -1, 1, 1).to(self.device)
        self.sd = s["sd"].view(1, -1, 1, 1).to(self.device)

    @torch.inference_mode()
    def predict(self, images):
        images = np.asarray(images)
        channels = self.saved["channels"]
        if (
            images.dtype != np.uint8
            or images.ndim != 4
            or images.shape[1] != channels
            or len(images) == 0
        ):
            raise ValueError(f"Expected uint8 array [N,{channels},H,W] with at least one image")
        if channels == 1 and images.shape[-2:] == (28, 28):
            images = np.pad(images, ((0, 0), (0, 0), (2, 2), (2, 2)))
        if images.shape[-2:] != (32, 32):
            raise ValueError("Images must match the training format (32x32, or 28x28 for digits)")
        chunks = np.array_split(images, max(1, (len(images) + 255) // 256))
        labels = []
        s = self.saved
        for chunk in chunks:
            x = torch.from_numpy(np.ascontiguousarray(chunk)).to(self.device).float().div_(255)
            x.sub_(self.mean).div_(self.sd)
            x = x.contiguous(memory_format=torch.channels_last)
            tokens = (
                x.reshape(len(x), channels, 8, 4, 8, 4)
                .permute(0, 2, 4, 1, 3, 5)
                .reshape(len(x), 64, -1)
                .contiguous()
            )
            # The descriptor contains a sample standard deviation across images.
            observations = tokens if len(tokens) > 1 else tokens.repeat(2, 1, 1)
            index, _, _, _ = _select_existing_for_batch(
                observations=observations,
                model=self.model,
                condition=CampaignCondition.JOINT_RL,
                controller=self.controller,
                reference_records=self.bank,
                counts=tuple(s["counts"]),
                genome=tuple(s["genome"]),
                step_fraction=1.0,
                previous_reward=s["previous"],
                running_reward=s["running"],
                previous_descriptors=s["descriptors"],
                seed=s["seed"] + 20000,
                update_controller_memory=False,
                sample_controller_action=False,
            )
            if self.residual:
                logits = self.model(x, index)
            else:
                features = self.model.spatial_features(x).flatten(2).transpose(1, 2)
                logits = self.model(features, mode="hard", forced_index=index)[0]
            labels.extend(logits.argmax(-1).cpu().tolist())
        return labels


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument(
        "images", type=Path, help="Image, or uint8 NCHW .npy batch in the original dataset format"
    )
    args = cli.parse_args()
    torch.set_float32_matmul_precision("high")
    model = Predictor(args.checkpoint)
    if args.images.suffix == ".npy":
        inputs = np.load(args.images, allow_pickle=False)
    else:
        c = model.saved["channels"]
        with Image.open(args.images) as image:
            pixels = np.array(image.convert("L" if c == 1 else "RGB"))
        inputs = pixels[None, None] if c == 1 else pixels.transpose(2, 0, 1)[None]
    print(json.dumps(model.predict(inputs)))
