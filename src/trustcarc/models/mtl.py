import torch
from torch import nn
from .heads import Head

class Trust(nn.Module):
    def __init__(self,n,sizes,scales,cfg):
        super().__init__()
        w=cfg["width"]
        self.emb=nn.ModuleList(nn.Embedding(k,4) for k in sizes)
        self.transformer=cfg["encoder"]=="transformer"
        if self.transformer:
            self.token=nn.Linear(1,w)
            self.positions=nn.Parameter(torch.randn(n+len(sizes),w)*.02)
            self.project=nn.Linear(4,w)
            layer=nn.TransformerEncoderLayer(w,4,2*w,cfg["dropout"],batch_first=True,activation="gelu")
            self.encoder=nn.TransformerEncoder(layer,2)
        else:
            layers=[]
            for inputs in [n+4*len(sizes),w,w]:
                layers.extend([nn.Linear(inputs,w),nn.GELU(),nn.LayerNorm(w),nn.Dropout(cfg["dropout"])])
            self.encoder=nn.Sequential(*layers)
        self.heads=nn.ModuleList(Head(w,cfg["heteroscedastic"],cfg["lambda_nonnegative"]>0) for _ in scales)
        self.register_buffer("scales",torch.as_tensor(scales,dtype=torch.float32))
        self.task_weights=nn.Parameter(torch.zeros(len(scales)),requires_grad=cfg["task_weighting"])

    def forward(self,x,c):
        cats=[e(c[:,i]) for i,e in enumerate(self.emb)]
        if self.transformer:
            tokens=torch.cat([self.token(x.unsqueeze(-1)),self.project(torch.stack(cats,1))],1)
            h=self.encoder(tokens+self.positions).mean(1)
        else:
            h=self.encoder(torch.cat([x,*cats],1))
        out=[head(h) for head in self.heads]
        return torch.cat([m for m,_ in out],1)*self.scales,torch.cat([v for _,v in out],1)+2*self.scales.log()
