"""Small closed-set controllers. The LIBERO counterpart of the SO-101 history control.
These are controls for understanding distribution shift, not a free-language VLA.
"""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from hardware.video_probe import draws, model_id, normalize, signature, SEEDS
from microvla.data import ROOT
from microvla.indexed import Index
from microvla.train import masked_l1
from scripts.frozen import sequence
from scripts.libero_cache import digest, load_cache, STRIDE

MODES=('blind','blind_q','theia','theia_q')
PLAN=ROOT/'references/history-plan.md'
OUT=ROOT/'runs/history'
LAGS=(4,8,12)
D=1536


def checked_plan():
    h=digest(PLAN)
    if h!=PLAN.with_suffix('.sha256').read_text().split()[0]:
        raise ValueError('Unexpected comparison plan')
    return h


def changes(index,frames):
    ids=index.episode[frames]
    begin=np.array([e['start'] for e in index.episodes])[ids]
    back=np.maximum(frames[:,None]-np.array(LAGS),begin[:,None])
    assert (index.episode[back]==ids[:,None]).all() and (back<=frames[:,None]).all()
    return (index.state[frames,None]-index.state[back]).reshape(len(ids),24)


def online(hist):
    """Returns the same feature from actual observations gathered through time t."""
    if not len(hist):
        raise ValueError('An initial observation is required')
    return np.concatenate([hist[-1]-hist[max(0,len(hist)-1-lag)] for lag in LAGS])


class Small(nn.Module):
    def __init__(self):
        super().__init__()
        self.main=nn.Linear(D+8+40,256)
        self.path=nn.Linear(24,256,bias=False)
        nn.init.zeros_(self.path.weight)
        self.hidden=nn.Linear(256,256)
        self.readout=nn.Linear(256,112)

    def forward(self,z,state,labels,change):
        x=torch.cat((z,state,F.one_hot(labels,40).to(state)),1)
        h=F.gelu(self.main(x)+self.path(change))
        return self.readout(F.gelu(self.hidden(h))).reshape(-1,16,7)


class Data:
    def __init__(self,verify=False):
        ix=Index()
        self.labels=ix.labels
        assert len(ix.labels)==40 and len(ix.episodes)==1693
        frames,_,pool,card=load_cache(ix,verify=verify)
        self.provenance=card['sha256']
        self.frames=frames
        self.ep,self.raw,self.mask=sequence(ix,frames)
        train=torch.tensor([e['split']=='train' for e in ix.episodes])[self.ep]
        self.training=torch.where(train)[0]
        self.test=torch.where(~train)[0]
        assert len(frames)==68991 and self.ep[self.test].unique().numel()==120
        self.tasks=torch.tensor(ix.label_ids)[self.ep]
        self.stats={}
        for k,x in [('feature',torch.from_numpy(pool.copy())),('state',torch.from_numpy(ix.state[frames])),
                    ('diff',torch.from_numpy(changes(ix,frames)))]:
            normalized,mu,sd=normalize(x,train)
            setattr(self,k,normalized)
            self.stats[k]=(mu,sd)
        record=ix.summary['by_split']['train']
        mu,sd=torch.tensor(record['mean']),torch.tensor(record['std']).clamp_min(1.e-6)
        assert len(mu)==len(sd)==7
        self.stats['action']=(mu,sd)
        self.actions=(self.raw-mu)/sd
        assert self.actions.dtype==torch.float32
        self.key=signature(torch.cat([self.ep[:,None],self.tasks[:,None],self.mask.long()],1))
        self.zero=torch.zeros(1,D).expand(len(self.ep),-1)
        self.nodiff=torch.zeros(1,24).expand(len(self.ep),-1)

    def inputs(self,mode):
        return (self.feature if mode.startswith('theia') else self.zero,
                self.state,self.tasks,self.diff if mode.endswith('_q') else self.nodiff)


def saved(folder,config):
    if not (folder/'summary.json').exists():
        return False
    record=json.loads((folder/'summary.json').read_text())
    if record['config']!=config or any(digest(folder/f)!=sha for f,sha in record['files'].items()):
        raise ValueError(f'Conflicting history run at {folder}')
    return True


def run(d,mode,seed,out,threads,steps=12000):
    folder=out/f's{seed}'/mode
    folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    head=Small()
    take=draws(d.training,seed,steps,32)
    cfg=dict(mode=mode,seed=seed,init=model_id(head),draws=signature(take),plan=checked_plan(),
             cache=d.provenance,threads=threads,lr=.001,lr_end=.0001,wd=.01,clip=1.,batch=32,steps=steps,
             source=digest(Path(__file__)),torch=str(torch.__version__),anchors=d.key,stride=STRIDE)
    if saved(folder,cfg):
        print('Checked',seed,mode,flush=True)
        return
    print('Training',seed,mode,len(d.training),'validation',len(d.test),flush=True)
    optimizer=torch.optim.AdamW(head.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'])
    z,s,t,h=d.inputs(mode)
    start=time.monotonic()
    logs=[]
    for i,b in enumerate(take):
        lr=.0001+.00045*(1+math.cos(math.pi*i/(steps-1)))
        optimizer.param_groups[0]['lr']=lr
        optimizer.zero_grad(set_to_none=True)
        y=head(z[b],s[b],t[b],h[b])
        loss=masked_l1(y,d.actions[b],d.mask[b])
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if i==0 or (i+1)%1000==0 or i+1==steps:
            logs.append(dict(step=i+1,lr=lr,training_l1=float(loss.detach()),seconds=time.monotonic()-start))
    head.eval()
    tmp=folder/'model.tmp'
    torch.save(dict(head=head.state_dict(),stats=d.stats,mode=mode,labels=d.labels,
                    seed=seed,steps=steps),tmp)
    tmp.replace(folder/'model.pt')
    check=torch.load(folder/'model.pt',weights_only=True,map_location='cpu')
    verify=Small().eval()
    verify.load_state_dict(check['head'],strict=True)
    idx=d.test
    with torch.inference_mode():
        preds=torch.cat([verify(z[b],s[b],t[b],h[b]) for b in idx.split(256)])
        val=float(masked_l1(preds,d.actions[idx],d.mask[idx]))
        assert torch.isfinite(preds).all()
    np.savez(folder/'valid.npz',predicted_z=preds.numpy(),frames=d.frames[idx.numpy()],ids=d.ep[idx].numpy())
    result=dict(config=cfg,train_anchors=len(d.training),heldout_anchors=len(idx),steps=int(d.mask[idx].sum()),
                parameters=sum(t.numel() for t in head.parameters()),logs=logs,validation_z_mae=val,
                files={name:digest(folder/name) for name in ('model.pt','valid.npz')})
    tmp=folder/'summary.tmp'
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    tmp.replace(folder/'summary.json')
    print(seed,mode,round(val,6),round(logs[-1]['seconds'],2),'s',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS,choices=SEEDS)
    p.add_argument('--modes',nargs='+',default=MODES,choices=MODES)
    p.add_argument('--steps',type=int,default=12000)
    a=p.parse_args()
    if a.threads<1 or a.steps<2 or (a.steps!=12000 and a.out.resolve()==OUT):
        p.error('Use a distinct folder for shortened tests')
    torch.set_num_threads(a.threads)
    data=Data(a.verify)
    for seed in a.seeds:
        for mode in a.modes:
            run(data,mode,seed,a.out,a.threads,a.steps)
