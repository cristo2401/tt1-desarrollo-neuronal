"""Deterministic CUDA gradient for the original adaptive mean pooling intervals."""
import sys
import torch
from torch import nn
import sensors53
from campaign_r8 import seal
from common53 import ART,ROOT


class MeanBins(nn.Module):
    def __init__(self,dims,size):
        super().__init__()
        self.dims,self.size=dims,size

    def forward(self,x):
        n=self.size
        def bounds(i,s):
            return slice(i*s//n,((i+1)*s+n-1)//n)
        if self.dims==1:
            return torch.stack([x[...,bounds(i,x.shape[-1])].mean(-1) for i in range(n)],-1)
        return torch.stack([torch.stack([x[...,bounds(i,x.shape[-2]),bounds(j,x.shape[-1])].mean((-2,-1))
                                         for j in range(n)],-1) for i in range(n)],-2)


Original=sensors53.Reader


class ReproducibleReader(Original):
    def __init__(self,domain,nclass):
        super().__init__(domain,nclass)
        for i,layer in enumerate(self.net):
            if isinstance(layer,(nn.AdaptiveAvgPool1d,nn.AdaptiveAvgPool2d)):
                self.net[i]=MeanBins(1 if isinstance(layer,nn.AdaptiveAvgPool1d) else 2,layer.output_size)


def enable():
    for shape,n in (((2,3,32),4),((2,3,7,7),3),((2,3,8,8),3)):
        x=torch.arange(torch.tensor(shape).prod()).reshape(shape).double().requires_grad_()
        reference=(nn.AdaptiveAvgPool1d(n) if len(shape)==3 else nn.AdaptiveAvgPool2d(n))(x)
        val=MeanBins(len(shape)-2,n)(x)
        torch.testing.assert_close(val,reference)
        torch.testing.assert_close(torch.autograd.grad(val.sum(),x)[0],torch.autograd.grad(reference.sum(),x)[0])
    sensors53.Reader=ReproducibleReader
    seal(ART/"sensors"/"kernel.json",[ART/"sensors"/"design.json",ROOT/"sensor_entry53.py"])


if __name__=="__main__":
    enable();sensors53.encode_all(private="--judges" in sys.argv)
