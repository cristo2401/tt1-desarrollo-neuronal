"""Select a widening by short paired counterfactual practice, using validation only."""
from copy import deepcopy
import hashlib
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from capacity import (ArchitectureSpec, SpatialCNN, _execute_growth, make_engine, model_spec,
                      run_arm, training_macs)
from compare import (DATASETS, HERE, WARM, image_tensors, install_cnn, partitions, read_images,
                     signature, stream, write_json)


def new_partition(name, labels, classes):
    old_train, old_valid, old_exam = partitions(name, labels)
    rng = np.random.default_rng(784201)
    train, valid, exam = [], [], []
    for k in range(classes):
        group = rng.permutation(old_train[labels[old_train] == k])
        e, v = 5000 // classes, 1000 // classes
        exam.extend(group[:e])
        valid.extend(group[e:e+v])
        train.extend(group[e+v:])
    result = tuple(rng.permutation(a) for a in (train, valid, exam))
    combined = np.concatenate((*result, old_valid, old_exam))
    assert len(np.unique(combined)) == len(combined)
    return result


def advance(engine, batches, features, y):
    model, optimizer = engine.state.model, engine.state.optimizer
    for batch in batches.unbind():
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(features[batch]), y[batch])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.)
        optimizer.step()
    return len(batches) * training_macs(model_spec(model), batches.size(1))


@torch.no_grad()
def evaluate(model, x, y):
    logits = model(x)
    return F.cross_entropy(logits,y).item(), int((logits.argmax(1)==y).sum().item())


def trial(name, seed, features, y, classes, batches, valid, exam):
    engine, contract, initial = make_engine(seed, features.size(1), 8, classes)
    val_x, val_y = features[valid], y[valid]
    step = costs = extra = discarded_steps = 0
    decisions = []
    for boundary in (160,384,672,960,1280):
        costs += advance(engine,batches[step:boundary],features,y)
        step = boundary
        width = engine.state.model.hidden_width
        if step == len(batches) or width >= 64:
            continue
        candidate = deepcopy(engine)
        outcome = _execute_growth(candidate, "WIDEN", ArchitectureSpec(features.size(1),2*width,classes),
                                  step, val_x[:64],val_y[:64],contract,f"fork-{name}-{seed}")
        if not outcome["committed"]:
            raise RuntimeError(str(outcome))
        lookahead = batches[step:step+48]
        current_macs = advance(engine,lookahead,features,y)
        expanded_macs = advance(candidate,lookahead,features,y)
        current_loss,current_hits = evaluate(engine.state.model,val_x,val_y)
        expanded_loss,expanded_hits = evaluate(candidate.state.model,val_x,val_y)
        take = (expanded_loss <= .995*current_loss and expanded_hits >= current_hits - len(valid)*.01)
        decisions.append(dict(step=step, attempted_width=width*2, accepted=take, current_loss=current_loss,
                              expanded_loss=expanded_loss, current_valid_hits=current_hits, expanded_valid_hits=expanded_hits,
                              shadow_max_logit_delta=outcome["shadow_max_logit_delta"]))
        if take:
            engine = candidate
        costs += current_macs + expanded_macs
        extra += current_macs if take else expanded_macs
        discarded_steps += len(lookahead)
        step += len(lookahead)
    _, correct = evaluate(engine.state.model, features[exam], y[exam])
    return dict(arm="trial", dataset=name, seed=seed, top1=correct/len(exam), correct=correct,
                initial_sha256=initial, final_width=engine.state.model.hidden_width, train_macs=costs,
                discarded_macs=extra, discarded_steps=discarded_steps, events=decisions, updates=step)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    for name in DATASETS:
        images,labels = read_images(name)
        classes = int(labels.max())+1
        parts = new_partition(name,labels,classes)
        pixels,tokens = image_tensors(images,parts[0])
        del tokens
        y=torch.as_tensor(labels,device="cuda")
        for i,seed in enumerate(range(986,991)):
            flow=stream(labels,classes,seed,mixed=True,steps=256,parts=parts)
            indices=np.concatenate([np.concatenate([cur,rep],axis=1) if len(rep) else cur for cur,rep,_ in flow[1]])
            assert indices.shape==(1280,192)
            batches=torch.as_tensor(indices,device="cuda")
            donor=WARM/f"fashion_{941+i}_cnn.pt"
            cnn=SpatialCNN(pixels.size(1),classes).cuda().to(memory_format=torch.channels_last)
            install_cnn(cnn,{"state_dict":torch.load(donor,map_location="cpu",weights_only=True)["weights"]})
            encoder=nn.Sequential(*list(cnn.children())[:-1]).eval()
            with torch.no_grad():
                features=torch.cat([encoder(x) for x in pixels.split(384)])
            for arm in ("fixed8","diagnostic","trial","fixed64","matched"):
                path=HERE/"forks"/f"{name}_{seed}_{arm}.json"
                if path.exists():
                    continue
                if arm=="trial":
                    row=trial(name,seed,features,y,classes,batches,parts[1],parts[2])
                elif arm=="matched":
                    paired=json.loads((HERE/"forks"/f"{name}_{seed}_trial.json").read_text())
                    one_unit=len(batches)*training_macs(ArchitectureSpec(features.size(1),1,classes),batches.size(1))
                    width=round(paired["train_macs"]/one_unit)
                    row=run_arm(name,arm,seed,features,y,classes,batches,parts[1],parts[2],initial_width=width)
                    assert abs(row["train_macs"]-paired["train_macs"])<=one_unit/2
                else:
                    row=run_arm(name,arm,seed,features,y,classes,batches,parts[1],parts[2])
                row.update(stream_hash=signature(indices),test_hash=signature(parts[2]),
                           validation_hash=signature(parts[1]),train_hash=signature(parts[0]),
                           feature_donor=hashlib.sha256(donor.read_bytes()).hexdigest())
                write_json(path,row)
                print(name,seed,arm,round(row["top1"]*100,2),row["final_width"],flush=True)
            del features,batches
        del pixels,y


if __name__=="__main__":
    main()
