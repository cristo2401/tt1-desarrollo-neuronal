from itertools import combinations
from pathlib import Path

import torch

from galaxy52r2.data import local
from neurodev_galaxy2.durability import derived_seed


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
ARMS = ("original", "writer", "gate", "both")
DOMAINS = ("known", "geometry", "channel", "joint")


def seed(*args):
    return derived_seed("GALAXY_52_R5_NATIVE_V1", *args)


def recipients(stage):
    size = {"dev": 6, "eval": 24}[stage]
    return [f"R5_{stage}_{i:02d}" for i in range(size)]


def geometry():
    def orbit(cells):
        return tuple(sorted({tuple(sorted((p+t)%7+1 for p in cells)) for t in range(7)}))
    orbits = sorted({orbit(v) for v in combinations(range(7),3)})
    legacy = {(1,2,3),(1,4,5)}
    orbits.sort(key=lambda group: (not bool(set(group)&legacy),group))
    def patterns(groups):
        return [[1 if j==0 or j in positives else -1 for j in range(8)]
                for group in groups for positives in group]
    return patterns(orbits[:3]), patterns(orbits[3:])


KNOWN, NOVEL = geometry()


def episodes(rid, role, domain, delay, pairs):
    rng = torch.Generator().manual_seed(seed("episodes", rid, role, domain, delay))
    x = .30 * torch.randn(pairs,delay+1,8,48,generator=rng)
    x[:,:,:,47] = 0
    x[:,0,:,47] = 1
    x[:,-1,:,47] = -1
    if domain=="SET":
        signal = torch.ones(pairs,8)
        channel = torch.full((pairs,),38,dtype=torch.long)
    else:
        if domain not in DOMAINS:
            raise ValueError(domain)
        patterns = torch.tensor(NOVEL if domain in ("geometry","joint") else KNOWN)
        signal = patterns[torch.randint(len(patterns),(pairs,),generator=rng)]
        low,high = (40,47) if domain in ("channel","joint") else (0,32)
        channel = torch.randint(low,high,(pairs,),generator=rng)
    x = x.repeat_interleave(2,0)
    labels = torch.arange(2*pairs)%2
    x[torch.arange(2*pairs),0,:,channel.repeat_interleave(2)] += 1.5*(2*labels[:,None]-1)*signal.repeat_interleave(2,0)
    return x,labels


def anchor(rid, role):
    p = local(dict(id=rid,layout="GRID"),"A",role)
    return p.x, p.y[:,-1]


def oracle(x):
    write = x[:,0,:,:47]
    channel = write.square().mean(1).argmax(1)
    return write[torch.arange(len(x),device=x.device),0,channel]>0
