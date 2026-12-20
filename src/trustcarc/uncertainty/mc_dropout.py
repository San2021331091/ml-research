import numpy as np
import torch
from torch import nn

@torch.no_grad()
def draws(model,x,c,passes,seed):
    model.eval()
    for module in model.modules():
        if isinstance(module,nn.Dropout):
            module.train(passes>1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        pairs=[model(x,c) for _ in range(passes)]
    model.eval()
    return np.stack([m.numpy() for m,_ in pairs]),np.stack([v.exp().numpy() for _,v in pairs])
