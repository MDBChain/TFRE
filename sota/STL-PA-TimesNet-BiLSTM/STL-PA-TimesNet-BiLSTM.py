"""STL-PA-TimesNet-BiLSTM：onestep no321 核心算法。

核心：历史窗口 STL 分解、并行 TimesNet/BiLSTM 与融合预测。
单步 no321 设置 future_dim=0、pred_len=1；输入 [B,24,hist_dim]，输出 [B,1,1]。
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
import numpy as np
from statsmodels.tsa.seasonal import STL
import torch
from torch import nn


class Inception2D(nn.Module):
    def __init__(self, cin, cout, kernels):
        super().__init__()
        self.convs=nn.ModuleList([nn.Conv2d(cin,cout,2*i+1,padding=i) for i in range(kernels)])
    def forward(self,x):
        return torch.stack([conv(x) for conv in self.convs],-1).mean(-1)


class TimesBlock(nn.Module):
    def __init__(self,d_model,d_ff,top_k,num_kernels):
        super().__init__(); self.top_k=top_k
        self.conv=nn.Sequential(Inception2D(d_model,d_ff,num_kernels),nn.GELU(),
                                Inception2D(d_ff,d_model,num_kernels))
        self.norm=nn.LayerNorm(d_model)
    def forward(self,x):
        # Periods selected PER SAMPLE: independent prediction cannot depend on batch peers.
        B,L,D=x.shape
        amplitudes=torch.fft.rfft(x,dim=1).abs().mean(-1)
        k=min(self.top_k,amplitudes.shape[1]-1)
        indices=amplitudes[:,1:].topk(k,dim=1).indices+1
        weights=torch.softmax(amplitudes.gather(1,indices),dim=1)
        periods=torch.div(L,indices,rounding_mode='floor').clamp_min(1)
        result=torch.zeros_like(x)
        for period in periods.unique().tolist():
            selected=(periods==period)
            ids=torch.where(selected.any(1))[0]
            values=x[ids]; padded=((L+period-1)//period)*period
            values=torch.nn.functional.pad(values,(0,0,0,padded-L))
            values=values.reshape(len(ids),padded//period,period,D).permute(0,3,1,2)
            values=self.conv(values).permute(0,2,3,1).reshape(len(ids),padded,D)[:,:L]
            w=(weights*selected).sum(1)[ids,None,None]
            result=result.index_add(0,ids,values*w)
        return self.norm(x+result)


class STLParallel(nn.Module):
    """Historical-window STL + parallel TimesNet/BiLSTM; project late-fusion 321.
    No whole-series decomposition. No future PV, teacher forcing or cross-attention.
    Per-sample FFT top-k and flattened branch readout are explicit implementation choices.
    """
    def __init__(self,hist_dim,future_dim,power_index,pred_len,hist_len,
                 d_model=32,d_ff=8,layers=2,top_k=3,num_kernels=3,
                 lstm_hidden=32,lstm_layers=3,dropout=.1188,future_hidden=64,
                 stl_period=24,stl_seasonal=7,stl_robust=False,stl_cache=4096):
        super().__init__()
        if min(hist_dim,pred_len,hist_len,d_model,d_ff,layers,top_k,num_kernels,lstm_hidden,lstm_layers,future_hidden)<1:
            raise ValueError('模型维度必须为正整数')
        if hist_len<4 or stl_period<2 or stl_seasonal<3 or stl_seasonal%2!=1 or stl_cache<0:
            raise ValueError('STL period>=2，seasonal为>=3奇数，hist_len>=4，cache>=0')
        if not 0<=power_index<hist_dim or not 0<=dropout<1: raise ValueError('模型参数无效')
        self.hist_dim,self.future_dim,self.power_index=hist_dim,future_dim,power_index
        self.hist_len,self.pred_len=hist_len,pred_len
        self.stl_period,self.stl_seasonal,self.stl_robust=stl_period,stl_seasonal,stl_robust
        self.cache_limit=stl_cache; self._cache=OrderedDict()
        self.embedding=nn.Linear(hist_dim+3,d_model)
        position=torch.arange(hist_len).float()[:,None]
        angle=position*torch.exp(torch.arange(0,d_model,2).float()*(-np.log(10000.)/d_model))
        pe=torch.zeros(hist_len,d_model);pe[:,0::2]=angle.sin();pe[:,1::2]=angle[:,:d_model//2].cos()
        self.register_buffer('position',pe)
        self.drop=nn.Dropout(dropout)
        self.blocks=nn.ModuleList([TimesBlock(d_model,d_ff,top_k,num_kernels) for _ in range(layers)])
        self.bilstm=nn.LSTM(hist_dim+3,lstm_hidden,lstm_layers,batch_first=True,
                           bidirectional=True,dropout=dropout if lstm_layers>1 else 0.)
        self.history_head=nn.Linear(hist_len*(d_model+2*lstm_hidden),pred_len)
        if future_dim:
            self.future_embedding=nn.Sequential(nn.Linear(future_dim,future_hidden),nn.GELU(),nn.Dropout(dropout))
            self.output_head=nn.Linear(1+future_hidden,1)
        else:self.output_head=nn.Linear(1,1)

    def historical_features(self,hist,hist_mask=None):
        if tuple(hist.shape[1:])!=(self.hist_len,self.hist_dim):raise ValueError('hist形状错误')
        mask=torch.ones(hist.shape[:2],device=hist.device,dtype=torch.bool) if hist_mask is None else hist_mask
        if mask.shape!=hist.shape[:2] or mask.dtype!=torch.bool or not mask.any(1).all():raise ValueError('历史掩码无效')
        # Existing project histories are left-padded; pack valid values to the right-padded format for LSTM.
        rows=[]; lengths=[]
        for i in range(len(hist)):
            row=hist[i,mask[i]]
            if not torch.isfinite(row).all():raise ValueError('历史有效位置非有限')
            if len(row)<4:raise ValueError('STL至少需要4个有效历史观测')
            values=np.ascontiguousarray(row[:,self.power_index].detach().cpu().numpy(),dtype=np.float64)
            key=hashlib.sha256(values.tobytes()).digest()
            if key in self._cache:
                components=self._cache.pop(key);self._cache[key]=components
            else:
                fit=STL(values,period=self.stl_period,seasonal=self.stl_seasonal,robust=self.stl_robust).fit()
                components=np.stack([fit.trend,fit.seasonal,fit.resid],-1).astype('float32')
                if not np.isfinite(components).all():raise ValueError('STL非有限')
                if self.cache_limit:
                    self._cache[key]=components
                    if len(self._cache)>self.cache_limit:self._cache.popitem(last=False)
            comp=torch.as_tensor(components,device=hist.device,dtype=hist.dtype)
            rows.append(torch.cat([row,comp],-1));lengths.append(len(row))
        x=torch.nn.utils.rnn.pad_sequence(rows,batch_first=True)
        x=torch.nn.functional.pad(x,(0,0,0,self.hist_len-x.shape[1]))
        lengths=torch.tensor(lengths,device=hist.device)
        valid=torch.arange(self.hist_len,device=hist.device)[None,:]<lengths[:,None]
        return x,lengths,valid

    def forward(self,hist,future=None,hist_mask=None):
        if self.future_dim:
            if future is None or tuple(future.shape)!=(len(hist),self.pred_len,self.future_dim):raise ValueError('321未来特征形状错误')
        elif future is not None and tuple(future.shape)!=(len(hist),self.pred_len,0):raise ValueError('none321禁止未来特征')
        x,lengths,valid=self.historical_features(hist,hist_mask)
        a=self.drop(self.embedding(x)+self.position).masked_fill(~valid[...,None],0)
        for block in self.blocks:a=block(a).masked_fill(~valid[...,None],0)
        packed=torch.nn.utils.rnn.pack_padded_sequence(x,lengths.cpu(),batch_first=True,enforce_sorted=False)
        b,_=self.bilstm(packed)
        b,_=torch.nn.utils.rnn.pad_packed_sequence(b,batch_first=True,total_length=self.hist_len)
        z=self.history_head(self.drop(torch.cat([a,b],-1)).flatten(1)).unsqueeze(-1)
        if self.future_dim:z=torch.cat([z,self.future_embedding(future)],-1)
        return self.output_head(z)
