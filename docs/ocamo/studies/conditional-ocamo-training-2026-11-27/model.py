"""Three predictors and the differentiable capped-simplex projection."""
from dataclasses import dataclass
import torch
from torch import nn


def reduce(x,counts,kind='sum'):
    return torch.segment_reduce(x,kind,lengths=counts)


def expand(x,index):
    return x[index]


class BoundedWeight(torch.autograd.Function):
    @staticmethod
    def forward(ctx,score,counts,index):
        x=score.double()
        lo=reduce(x,counts,'min')-4.
        hi=reduce(x,counts,'max')
        target=counts.to(torch.float64)
        nu=reduce(x,counts)/target-1
        for _ in range(64):
            value=x-expand(nu,index)
            w=value.clamp(0.,4.)
            err=reduce(w,counts)-target
            done=err.abs()<=1e-11*target
            if bool(done.all()):
                break
            low=err>0
            lo=torch.where(low,nu,lo)
            hi=torch.where(low,hi,nu)
            free=reduce(((value>0)&(value<4)).double(),counts)
            candidate=nu+err/free.clamp_min(1)
            proposal=torch.where((free>0)&(candidate>lo)&(candidate<hi),candidate,(lo+hi)/2)
            nu=torch.where(done,nu,proposal)
        else:
            raise RuntimeError('Projection failed bounded numerical sum check')
        active=(w>0)&(w<4)
        ctx.save_for_backward(active,counts,index)
        return w

    @staticmethod
    def backward(ctx,gradient):
        active,counts,index=ctx.saved_tensors
        valid=torch.where(active,gradient,0.)
        count=reduce(active.double(),counts).clamp_min(1)
        avg=reduce(valid,counts)/count
        return torch.where(active,valid-expand(avg,index),0.),None,None


def project(score,counts,index=None):
    if index is None:
        index=torch.repeat_interleave(torch.arange(len(counts),device=counts.device),counts,output_size=len(score))
    return BoundedWeight.apply(score,counts,index)


class Predictor(nn.Module):
    def __init__(self,arch,n):
        super().__init__()
        self.arch=arch
        if arch=='M0':
            self.decoder=nn.Linear(n,1,bias=False)
        elif arch=='M1':
            self.decoder=nn.Sequential(nn.Linear(n,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
        elif arch=='M2':
            self.encoder=nn.Sequential(nn.Linear(n,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU())
            self.decoder=nn.Sequential(nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
        else:
            raise ValueError(arch)

    def forward(self,z,counts,index=None):
        if index is None:
            index=torch.repeat_interleave(torch.arange(len(counts),device=counts.device),counts,output_size=len(z))
        if self.arch=='M2':
            e=self.encoder(z)
            mean=reduce(e,counts)/counts[:,None]
            z=torch.cat((e,mean[index]),dim=1)
        return project(self.decoder(z).squeeze(-1),counts,index)


def components(odd,curv,sa,sc):
    import math
    minimum=curv.amin(dim=(-1,-2),keepdim=True)
    budget=math.radians(.01)*minimum.clamp_min(0)
    bias=((odd.abs()-budget).clamp_min(0)/sa[:,None]).square().mean(dim=(-1,-2))
    negative=((-curv).clamp_min(0)/sc[:,None]).square().mean(dim=(-1,-2))
    x=(curv/sc[:,None]).flatten(-2)
    restoring=.1*(torch.logsumexp(-x/.1,dim=-1)-math.log(x.shape[-1]))
    return torch.stack((bias,negative,restoring),dim=-1)


def geometry(w,ac,counts):
    weighted=reduce(ac.double()*w[:,None],counts)
    frame=weighted/counts[:,None]
    ids=torch.tensor([4,9,19,39],device=w.device)
    cumulative=weighted.cumsum(0)[ids]/counts.cumsum(0)[ids,None]
    return frame,cumulative


def terms(w,teacher,ac,counts,normalization):
    frame,cum=geometry(w,ac,counts)
    weight=(reduce((w-teacher).square(),counts)/counts).mean()
    def parts(x):
        v=x.reshape(-1,6,13)
        return components(v[:,:3],v[:,3:],*normalization).mean(0)
    return weight,parts(frame),parts(cum)
