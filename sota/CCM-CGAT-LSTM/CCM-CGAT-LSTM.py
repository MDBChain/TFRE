"""CCM-CGAT-LSTM：onestep no321 核心算法。

核心：CCM 因果图、图注意力与 LSTM。输入 x=[B,24,21]，A=[B,13,13]；
单步 no321 使用 Model(pred=1, future=0)，forward(x, None, A)。
adj 接收单个历史窗口的 13 个节点通道（天气与功率）。
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn

TIME_DIM, NODE_DIM = 8, 13


def ccm(x,y,E=3):
    x=np.asarray(x,float);y=np.asarray(y,float)
    if len(x)<E+8 or np.std(x)<1e-9 or np.std(y)<1e-9:return 0.
    z=np.column_stack([x[E-1-k:len(x)-k] for k in range(E)]);yy=y[E-1:];vals=[]
    for frac in (.5,.75,1.):
        m=max(E+4,min(len(z),int(len(z)*frac))); zz=z[:m];yt=yy[:m];dist=((zz[:,None]-zz[None])**2).sum(2)**.5;np.fill_diagonal(dist,np.inf);k=min(5,m-1);idx=np.argpartition(dist,k-1,axis=1)[:,:k];dd=np.take_along_axis(dist,idx,1);ww=np.exp(-dd/np.maximum(dd[:,:1],1e-8));ww/=ww.sum(1,keepdims=True);pr=(ww*yt[idx]).sum(1)
        if np.std(pr)>1e-9:vals.append(max(0.,float(np.corrcoef(pr,yt)[0,1])))
    return max(vals,default=0.)


def adj(h):
    A=np.eye(NODE_DIM,dtype="float32")
    for t in range(NODE_DIM):
        for s in range(NODE_DIM):
            if t!=s:A[t,s]=ccm(h[:,s],h[:,t])
    return (A/np.maximum(A.sum(1,keepdims=True),1e-6)).astype("float32")


class GB(nn.Module):
    def __init__(self,d,h,drop):
        super().__init__();assert d%h==0;self.h=h;self.dk=d//h;self.q=nn.Linear(d,d);self.k=nn.Linear(d,d);self.v=nn.Linear(d,d);self.o=nn.Linear(d,d);self.n=nn.LayerNorm(d);self.ff=nn.Sequential(nn.Linear(d,4*d),nn.GELU(),nn.Dropout(drop),nn.Linear(4*d,d),nn.Dropout(drop));self.n2=nn.LayerNorm(d)
    def forward(self,z,A):
        b,l,c,d=z.shape;q=self.q(z).view(b,l,c,self.h,self.dk).permute(0,1,3,2,4);k=self.k(z).view(b,l,c,self.h,self.dk).permute(0,1,3,2,4);v=self.v(z).view(b,l,c,self.h,self.dk).permute(0,1,3,2,4);s=torch.einsum("blhid,blhjd->blhij",q,k)/math.sqrt(self.dk)+torch.log(A.clamp_min(1e-5))[:,None,None];u=torch.softmax(s,-1);q=torch.einsum("blhij,blhjd->blhid",u,v).permute(0,1,3,2,4).reshape(b,l,c,d);q=self.n(z+self.o(q));return self.n2(q+self.ff(q))


class Model(nn.Module):
    def __init__(self,pred,future,d=128,heads=4,layers=1,drop=.1):
        super().__init__();self.fe=nn.Sequential(nn.Linear(future,d),nn.GELU(),nn.Linear(d,d)) if future else None;self.e=nn.Linear(1,d);self.bs=nn.ModuleList([GB(d,heads,drop) for _ in range(layers)]);self.lstm=nn.LSTM(d+TIME_DIM,d,2,batch_first=True,dropout=drop);self.h=nn.Parameter(torch.randn(1,pred,d)*.02);self.out=nn.Linear(d*(2 if future else 1),1)
    def forward(self,x,f,A):
        z=self.e(x[:,:,:NODE_DIM,None]);
        for b in self.bs:z=b(z,A)
        _,st=self.lstm(torch.cat([z.mean(2),x[:,:,NODE_DIM:]],-1));o=st[0][-1,:,None,:]+self.h
        if self.fe is not None:o=torch.cat([o,self.fe(f)],-1)
        return self.out(o)
