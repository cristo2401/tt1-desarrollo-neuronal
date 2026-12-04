"""Paired small heads on identical frozen image features, widening with the project engine."""
import hashlib
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from compare import DATASETS, HERE, SEEDS, WARM, image_tensors, install_cnn, partitions, read_images, signature, stream, weights_hash, write_json
from data import ROOT
from run import SpatialCNN

for phase in ("phase1", "phase2", "phase3", "phase3_5"):
    sys.path.insert(0, str(ROOT / phase / "src"))

from neurodev_phase35.experiments.runner import (
    ArchitectureSpec, CapacityController, CapacityControllerConfig, OrganismState,
    StructuralEngine, StructuralSafetyKernel, VRAMContract, _execute_growth,
    _representation_participation, build_model, initial_snapshot, model_spec, training_macs,
)

WIDTHS = {"fixed8": 8, "schedule": 8, "diagnostic": 8, "fixed30": 30, "fixed64": 64}
TARGET = {"mnist": .99, "cifar10": .75, "cifar100": .45}
SCHEDULE = {320: 16, 640: 32, 960: 64}


def make_engine(seed, input_features, width, classes):
    torch.manual_seed(seed)
    model = build_model(ArchitectureSpec(input_features, width, classes)).cuda()
    initial = weights_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0008, weight_decay=.0001)
    engine = StructuralEngine(
        OrganismState(model, optimizer, initial_snapshot(model, ("hidden",))),
        safety=StructuralSafetyKernel(hard_parameter_cap=8_000_000, float32_tolerance=2e-4,
                                      float32_relative_tolerance=2e-5, max_loss_shock=1e-6),
    )
    contract = VRAMContract(8., 16., 22., 24., 8.)
    return engine, contract, initial


def run_arm(name, arm, seed, features, y, classes, batches, valid, exam, *, initial_width=None):
    width = WIDTHS[arm] if initial_width is None else initial_width
    engine, contract, initial = make_engine(seed, features.size(1), width, classes)
    controller = CapacityController(CapacityControllerConfig(
        warmup_steps=128, cooldown_steps=128, persistence_windows=2, plateau_window=4,
        plateau_relative_improvement=.004, underfit_target_accuracy=TARGET[name],
        maximum_generalization_gap=.20, minimum_rank_fraction=.12, growth_pressure_threshold=.58,
        minimum_post_growth_relative_gain=.002, width_ladder=(8,16,32,64),
        maximum_residual_blocks=0, hard_parameter_cap=8_000_000))
    observations, targets = features[valid], y[valid]
    events, trace = [], []
    macs = 0
    ema_loss = ema_accuracy = None
    first_boundary = None
    for step, batch in enumerate(batches.unbind(), start=1):
        model, optimizer = engine.state.model, engine.state.optimizer
        spec = model_spec(model)
        macs += training_macs(spec, len(batch))
        optimizer.zero_grad(set_to_none=True)
        label = y[batch]
        logits = model(features[batch])
        loss = F.cross_entropy(logits, label)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.)
        optimizer.step()
        if step == 320:
            first_boundary = weights_hash(model)
        target = SCHEDULE.get(step) if arm == "schedule" else None
        if arm == "diagnostic":
            with torch.no_grad():
                accuracy = (logits.detach().argmax(1) == label).float().mean()
                if ema_loss is None:
                    ema_loss, ema_accuracy = loss.detach(), accuracy
                else:
                    ema_loss = .95*ema_loss + .05*loss.detach()
                    ema_accuracy = .95*ema_accuracy + .05*accuracy
            if step % 32 == 0 and step < len(batches):
                with torch.no_grad():
                    pred = model(observations)
                    dev_loss = F.cross_entropy(pred, targets).item()
                    dev_acc = (pred.argmax(1) == targets).float().mean().item()
                rank, frac = _representation_participation(model, observations)
                decision = controller.diagnose_and_decide(
                    step=step, train_loss_ema=ema_loss.item(), train_accuracy_ema=ema_accuracy.item(),
                    development_loss=dev_loss, development_accuracy=dev_acc,
                    representation_rank=rank, rank_fraction=frac, current_spec=spec)
                trace.append(decision.to_dict())
                if decision.target_spec:
                    target = decision.target_spec.width
        if target:
            outcome = _execute_growth(engine, "WIDEN", ArchitectureSpec(features.size(1), target, classes),
                                      step, observations[:64], targets[:64], contract, f"{name}-{seed}-{arm}")
            events.append(dict(step=step, width=target, **outcome))
            if outcome["committed"] and arm == "diagnostic":
                controller.record_growth(step, dev_loss)
            if not outcome["committed"]:
                if arm == "schedule":
                    raise RuntimeError(str(outcome))
                controller.record_rejection(step)
    model = engine.state.model
    with torch.no_grad():
        correct = int((model(features[exam]).argmax(1) == y[exam]).sum().item())
    return dict(arm=arm, dataset=name, seed=seed, top1=correct / len(exam), correct=correct,
                initial_sha256=initial, first_boundary_sha256=first_boundary, final_width=model.hidden_width,
                train_macs=macs, events=events, diagnostics=trace, updates=len(batches))


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    for name in DATASETS:
        images, labels = read_images(name)
        classes = int(labels.max()) + 1
        parts = partitions(name, labels)
        pixels, tokens = image_tensors(images, parts[0])
        del tokens
        y = torch.from_numpy(labels).cuda()
        for i, seed in enumerate(SEEDS):
            flow = stream(labels, classes, seed, mixed=True, steps=256, parts=parts)
            array = np.concatenate([np.concatenate([cur, replay],axis=1) if len(replay) else cur
                                    for cur, replay, _ in flow[1]])
            assert array.shape == (1280,192)
            batches = torch.as_tensor(array, device="cuda")
            donor = WARM / f"fashion_{941+i}_cnn.pt"
            cnn = SpatialCNN(pixels.size(1), classes).cuda().to(memory_format=torch.channels_last)
            install_cnn(cnn, {"state_dict": torch.load(donor, map_location="cpu", weights_only=True)["weights"]})
            feature_model = nn.Sequential(*list(cnn.children())[:-1]).eval()
            with torch.no_grad():
                features = torch.cat([feature_model(chunk) for chunk in pixels.split(384)])
            assert features.shape == (len(y),1024)
            for arm in WIDTHS:
                out = HERE / "capacity" / f"{name}_{seed}_{arm}.json"
                if out.exists():
                    continue
                result = run_arm(name, arm, seed, features, y, classes, batches, parts[1], parts[2])
                result.update(stream_hash=signature(array), test_hash=signature(parts[2]), feature_donor=hashlib.sha256(donor.read_bytes()).hexdigest())
                write_json(out, result)
                print(name, seed, arm, round(100*result["top1"],2),result["final_width"],flush=True)
            del features, batches
        del pixels, y


if __name__ == "__main__":
    main()
