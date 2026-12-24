"""Small, supervised-policy extensions inspired by JEPA. No V-JEPA weights.

Targets are 2x2 spatial pools of frozen Theia patch tokens for both cameras.
Only the action policy survives inference. Cross-example negatives are used
only in the separate InfoNCE baseline.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .train import projection,info_nce

MODES=('bc','temporal','jepa','jepa_ac','static','shuffled','jepa_res','jepa_ac_res')
ACTION_CONDITIONED=('jepa_ac','jepa_ac_res')
RESIDUAL=('jepa_res','jepa_ac_res')
POOL_DIM=2*4*192


def spatial_target(tokens):
    """[N,2,197,192] -> [N,1536], per-camera quadrants, excluding CLS."""
    if tokens.ndim!=4 or tuple(tokens.shape[1:])!=(2,197,192):
        raise ValueError('Expected two sets of 14x14 patches plus CLS')
    grid=tokens.detach()[:,:,1:].float().reshape(len(tokens),2,2,7,2,7,192)
    return grid.mean((3,5)).reshape(len(tokens),POOL_DIM)


def prepare_targets(features,train_mask):
    """Compute centering/scaling on training observations only."""
    raw=torch.cat([spatial_target(x) for x in features.split(32)])
    train=raw[train_mask]
    mean=train.mean(0)
    std=train.std(0,unbiased=False).clamp_min(1e-4)
    return (raw-mean)/std,mean,std


def future_indices(ix,episode,shift):
    """Return a safe ID and a mask. Invalid tail pairs never enter an auxiliary loss."""
    if shift<1:
        raise ValueError('Need a strictly positive temporal shift.')
    future=ix+shift
    safe=future.clamp_max(len(episode)-1)
    valid=(future<len(episode)) & (episode[ix]==episode[safe])
    return torch.where(valid,safe,ix),valid


class Auxiliary(nn.Module):
    def __init__(self,mode,action_dim=6,gap=8,cond_dim=1600):
        super().__init__()
        self.mode,self.gap=mode,gap
        self.width=action_dim*gap
        if mode not in MODES:
            raise ValueError(mode)
        if mode=='temporal':
            self.net=projection(cond_dim)
        elif mode!='bc':
            self.net=nn.Sequential(nn.Linear(cond_dim+self.width,512),nn.GELU(),nn.Linear(512,POOL_DIM))

    def predict(self,cond,actions):
        if self.mode in ('temporal','bc'):
            raise ValueError('Current mode has no latent predictor')
        controls=actions[:,:self.gap].detach().flatten(1)
        if controls.size(-1)!=self.width:
            raise ValueError('The prefix length must equal the forecast interval')
        if self.mode not in ACTION_CONDITIONED:
            controls=torch.zeros_like(controls)
        return self.net(torch.cat([cond,controls],dim=-1))

    def forward(self,cond,actions,target=None,second=None):
        if self.mode=='bc' or not len(cond):
            return cond.sum()*0
        if self.mode=='temporal':
            if len(cond)<2:
                return cond.sum()*0
            return info_nce(self.net(cond),self.net(second),temperature=.1)
        if self.mode=='shuffled':
            target=torch.roll(target,1,dims=0)
        return F.l1_loss(self.predict(cond,actions),target.detach())
