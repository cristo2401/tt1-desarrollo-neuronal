import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from galaxy4r1.programs import verified
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter

HERE = Path(__file__).resolve().parent
PHASE = HERE.parent
ROOT = next(p for p in HERE.parents if (p/'phase1/data/cifar100').is_dir())
DATA = ROOT/'phase1/data/cifar100/extracted/cifar-100-binary'
OUT = HERE/'resultados'
BATCH = 256
EPOCHS = 18
SEEDS = list(range(184911,184916))
REFERENCE = ('adapter', 'mlp', 'mlp_compacta', 'cnn')


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def sha(path):
    return hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()


def init():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    assert torch.cuda.is_available()


def load(split):
    arr = np.fromfile(DATA/(split+'.bin'), dtype=np.uint8).reshape(-1,3074)
    assert len(arr) == (50000 if split=='train' else 10000)
    return (torch.from_numpy(arr[:,2:].copy()).reshape(-1,3,32,32).cuda(),
            torch.from_numpy(arr[:,1].astype('int64')).cuda())


class Images:
    def __init__(self):
        self.x, self.y = load('train')
        rng = np.random.default_rng(184901)
        parts = [[], [], []]
        labels = self.y.cpu().numpy()
        for k in range(100):
            ids = rng.permutation(np.flatnonzero(labels==k))
            assert len(ids)==500
            for dst, seq in zip(parts,(ids[:400], ids[400:450], ids[450:])):
                dst.extend(seq)
        self.fit, self.discover, self.select = [torch.tensor(rng.permutation(x),device='cuda') for x in parts]
        self.final = torch.cat((self.fit,self.discover))
        assert len(torch.cat((self.final,self.select)).unique())==50000
        sample = self.x[self.fit].float()
        self.mu = sample.mean((0,2,3), keepdim=True)
        self.sigma = sample.std((0,2,3), keepdim=True)
        del sample
        self.x = self.normalize(self.x)
        self.pad = F.pad(self.x,(4,4,4,4),mode='reflect')
        self.split_hash = {k:hashlib.sha256(getattr(self,k).cpu().numpy().tobytes()).hexdigest()
                           for k in ('fit','discover','select','final')}

    def normalize(self, x):
        return (x.float()-self.mu)/self.sigma

    def batch(self, ids, aug):
        i,j = int(aug[0]), int(aug[1])
        # Crop is shared within batch; flip choice is individual.
        x=self.pad[ids,:,i:i+32,j:j+32]
        return torch.where(aug[2],x.flip(-1),x), self.y[ids]


class PatchNet(nn.Module):
    def __init__(self,row,seed):
        super().__init__()
        self.proj=nn.Linear(192,48)
        self.norm=nn.LayerNorm(48)
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(768,256),nn.LayerNorm(256),nn.GELU(),nn.Linear(256,100))
        self.program=BatchedCheckInterpreter(verified(row),initialization_seed=seed+757) if row else None
        if row:
            self.gate=nn.Parameter(torch.tensor(0.1))
        self.enabled=True

    def forward(self, x):
        # N,3,4,8,4,8 -> N,4,4,3,8,8 then two ordered strips of 2x4 tokens.
        p=x.reshape(-1,3,4,8,4,8).permute(0,2,4,1,3,5).reshape(-1,16,192)
        z=self.norm(self.proj(p))
        if self.program is not None and self.enabled:
            top=self.program(z[:,:8],{},require_finite=False)
            bottom=self.program(z[:,8:],top.next_state,require_finite=False)
            # Exact block semantics; a bounded readout stabilizes the added branch.
            z=z+torch.tanh(self.gate)*torch.cat((top.output,bottom.output),dim=1).tanh()
        return self.head(z)


def model(kind,row,seed):
    torch.manual_seed(seed)
    if kind in ('mlp','mlp_compacta'):
        h,k=(512,256) if kind=='mlp' else (72,128)
        net=nn.Sequential(nn.Flatten(),nn.Linear(3072,h),nn.LayerNorm(h),nn.GELU(),
                          nn.Linear(h,k),nn.LayerNorm(k),nn.GELU(),nn.Linear(k,100))
    elif kind=='cnn':
        layers=[]; inp=3
        for width in (32,64,96):
            for _ in range(2):
                layers.extend([nn.Conv2d(inp,width,3,padding=1,bias=False),nn.BatchNorm2d(width),nn.ReLU()])
                inp=width
            layers.append(nn.MaxPool2d(2))
        net=nn.Sequential(*layers,nn.AvgPool2d(2),nn.Flatten(),nn.Linear(384,100)).to(memory_format=torch.channels_last)
    else:
        net=PatchNet(row,seed)
    return net.cuda()


@torch.inference_mode()
def predict(net,x):
    net.eval()
    out=[]
    for batch in x.split(384):
        logits=net(batch)
        if not torch.isfinite(logits).all(): raise FloatingPointError('nonfinite evaluation')
        out.append(logits.argmax(1))
    return torch.cat(out)


def recipe(seed, epoch, n, steps=None):
    rng = np.random.default_rng(seed*107+epoch)
    if steps is None:
        ids=rng.permutation(n)[:n//BATCH*BATCH].reshape(-1,BATCH)
    else:
        ids=rng.integers(n,size=(steps,BATCH))
    crops=rng.integers(0,9,size=(len(ids),2))
    flips=torch.from_numpy(rng.random((len(ids),BATCH,1,1,1))<.5).cuda()
    return torch.from_numpy(ids).cuda(),crops,flips


def train_epoch(net, opt, images, pool, seed, ep, steps=None):
    net.train()
    ids, crops, flips=recipe(seed,ep,len(pool),steps)
    losses=[]
    for step in range(len(ids)):
        x,y=images.batch(pool[ids[step]],(*crops[step],flips[step]))
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(net(x),y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5,foreach=True)
        opt.step()
        losses.append(loss.detach())
    value=torch.stack(losses).mean().item()
    if not np.isfinite(value): raise FloatingPointError('nonfinite training')
    return value


def short(images,kind,row,seed,lr,steps,part,path):
    if path.exists(): return json.loads(path.read_text())
    net=model(kind,row,seed)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.0005,fused=True)
    start=time.monotonic()
    loss=train_epoch(net,opt,images,images.fit,seed,0,steps=steps)
    ids=getattr(images,part)
    pred=predict(net,images.x[ids])
    correct=int((pred==images.y[ids]).sum())
    value=dict(kind=kind,program=row['program_sha256'] if row else None,seed=seed,lr=lr,steps=steps,
               correct=correct,n=len(ids),loss=loss,parameters=sum(p.numel() for p in net.parameters()),
               seconds=time.monotonic()-start)
    write(path,value)
    return value
