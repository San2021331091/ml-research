import torch
from torch import nn
from torch.nn import functional as F

class Head(nn.Module):
    def __init__(self,width,hetero,positive=True):
        super().__init__()
        self.mean=nn.Linear(width,1)
        self.positive=positive
        self.var=nn.Linear(width,1) if hetero else None
        if not hetero:
            self.constant=nn.Parameter(torch.zeros(1))

    def forward(self,x):
        raw=self.mean(x)
        mu=F.softplus(raw) if self.positive else raw
        logvar=self.var(x) if self.var is not None else self.constant.expand_as(mu)
        return mu,logvar.clamp(-12,8)
