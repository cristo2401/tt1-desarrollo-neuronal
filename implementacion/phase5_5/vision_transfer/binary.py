"""Native 5.5 lifetime, swapping only the data task and the requested fixed comparators."""
from dataclasses import dataclass
import argparse
import hashlib
from pathlib import Path
import json
import tempfile
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from data import CACHE, DATASETS, image_tensors, partition, read_images, signature
from run import ORIGINAL, OUT, SEAL, SpatialCNN, read_records
from neurodev_phase55 import curriculum as native
from neurodev_phase55.modules import ExpertKind
from neurodev_phase5.experiments.learned_suite import LearnedStructuralBatch, SuitePartition


@dataclass(frozen=True)
class Pair:
    analysis_need: str
    negative: int
    positive: int
    variant: int
    intensity: float = 1.

    def as_variant(self):
        return self


def make_pairs(classes, seed):
    rng = np.random.default_rng(seed)
    neg, pos = np.split(rng.permutation(classes), 2)
    pairs = [(int(a), int(b)) for a in neg for b in pos]
    order = rng.permutation(len(pairs))[:12]
    return tuple(Pair(f"{pairs[k][0]} vs {pairs[k][1]}", *pairs[k], i) for i,k in enumerate(order))


class ImageSuite:
    def __init__(self,x,labels,parts,seed):
        self.x, self.seed = x,seed
        self.pools = [{k:idx[labels[idx]==k] for k in np.unique(labels)} for idx in parts]
        self.stream_hash = hashlib.sha256()
    def sample(self, variant, batch_size, *, partition, step, device):
        final = step==990000 and partition==SuitePartition.TEST
        validation = partition==SuitePartition.TEST or 700000<=step<710000
        pools = self.pools[2 if final else (1 if validation else 0)]
        rng = np.random.default_rng([self.seed,variant.variant,step,batch_size])
        classes = [pools[variant.negative],pools[variant.positive]]
        chunks = classes if final else [rng.choice(idx,batch_size//2,replace=len(idx)<batch_size//2) for idx in classes]
        ids = np.concatenate(chunks)
        labs = np.repeat([0,1],list(map(len,chunks)))
        perm = rng.permutation(len(ids))
        idx=ids[perm]
        self.stream_hash.update(idx.tobytes())
        return LearnedStructuralBatch(self.x[idx],torch.as_tensor(labs[perm],device=device),variant.analysis_need)


class FixedVision(nn.Module):
    def __init__(self, policy, channels, **kwargs):
        super().__init__()
        model=SpatialCNN(channels,2) if policy=="cnn" else nn.Linear(384,2)
        self.experts=nn.ModuleList([model])
        self.kinds=[ExpertKind.MLP]
        self.policy=policy
        self.channels=channels
        self.maximum_branches=6

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, x, **kwargs):
        if self.policy=="cnn":
            x=x.reshape(len(x),8,8,self.channels,4,4).permute(0,3,1,4,2,5).reshape(len(x),self.channels,32,32)
        else:
            x=x.reshape(len(x),384)
        return self.experts[0](x), None


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--features',type=Path,default=CACHE / 'features')
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    bank=read_records(ORIGINAL/'discovery/evo.jsonl')
    root=OUT.parent/'results_binary'
    root.mkdir(exist_ok=True)
    policies={'joint':'JOINT_RL','phenotype':'PHENOTYPE_ONLY_RL','fixed':'STATIC_MLP','random_branch':'RANDOM_SAFE','cnn':'STATIC_MLP','dino':'STATIC_MLP'}
    original_model=native.JointModularOrganism
    with tempfile.TemporaryDirectory() as tmp:
        for ds in DATASETS:
            images,y=read_images(ds)
            classes=int(y.max())+1
            parts=partition(y,classes)
            pixels,tokens=image_tensors(images,parts[0])
            payload=torch.load(args.features/(ds+'.pt'),weights_only=True,map_location='cpu')
            assert payload['labels_hash']==signature(y)
            features=payload['features'].cuda().float().reshape(len(y),8,48)
            for seed in (921,922,923):
                pairs=make_pairs(classes,seed)
                for policy,mode in policies.items():
                    target=root/f'{ds}_{seed}_{policy}.json'
                    if target.exists():continue
                    x=features if policy=='dino' else tokens
                    suite=ImageSuite(x,y,parts,seed)
                    config=native.CurriculumConfig(sequence_length=x.shape[1],input_dimension=x.shape[2],evaluation_size=160,recovery_evaluation_size=1000)
                    ctor=original_model
                    if policy in ('cnn','dino'):
                        def ctor(**kwargs):
                            return FixedVision(policy,images.shape[1],**kwargs)
                    model_path=ORIGINAL.parent/SEAL['selected'][mode]['path'] if policy in ('joint','phenotype') else None
                    with patch.object(native,'LearnedStructuralNeedSuite',return_value=suite), patch.object(native,'make_curriculum',return_value=pairs), patch.object(native,'JointModularOrganism',ctor):
                        result=native.run_lifetime(condition=native.CampaignCondition(mode),seed=seed,history='imagen',controller_path=model_path,
                            reference_records=bank,config=config,device=torch.device('cuda'),output_path=Path(tmp)/'life.json')
                    assert result['inference_weights_unchanged'] and result['controller_updates_during_lifetime']==0
                    record=dict(dataset=ds,seed=seed,policy=policy,accuracy=float(np.mean([v['accuracy'] for v in result['pass_2_frozen_inference']])),
                           additions=sum(v['added'] for v in result['pass_1_acquisition']),events=result['pass_1_acquisition'],
                           cases=result['pass_2_frozen_inference'],curriculum=result['curriculum'],exam_hash=signature(parts[2]),
                           stream_hash=suite.stream_hash.hexdigest(),weights_frozen=True,steps=672)
                    target.write_text(json.dumps(record,indent=2)+'\n')
                    print(ds,seed,policy,record['accuracy'],flush=True)

if __name__=='__main__':
    main()
