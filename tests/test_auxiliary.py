"""Exercises on time alignment, gradient paths, and initialization."""
import numpy as np
import pytest
import torch
from microvla.predictive import (Auxiliary,spatial_target,prepare_targets,future_indices,MODES,
                                 ACTION_CONDITIONED,POOL_DIM)
from microvla.vision import TheiaViT
from microvla.data import resize,transform
from microvla.edge import preprocess


def test_futures_never_cross_episode_or_end():
    episodes=torch.tensor([3,3,3,3,4,4,4])
    ids=torch.arange(len(episodes))
    safe,ok=future_indices(ids,episodes,2)
    assert safe.tolist()==[2,3,2,3,6,5,6]
    assert ok.tolist()==[True,True,False,False,True,False,False]
    assert torch.equal(episodes,episodes[safe])
    with pytest.raises(ValueError):
        future_indices(ids,episodes,0)


def test_target_quadrants_and_split_statistics():
    tok=torch.zeros(3,2,197,192,requires_grad=True)
    with torch.no_grad():
        tok[:,:,0]=1000
        tok[0,0,1:].view(14,14,192)[:7,7:]=7
        tok[0,1,1:].view(14,14,192)[7:,:7]=4
        tok[1,:,1:]=2
        tok[2,:,1:]=100
    v=spatial_target(tok)
    assert not v.requires_grad and v.shape==(3,POOL_DIM)
    assert v[0].reshape(8,192)[:,0].tolist()==[0.,7.,0.,0.,0.,0.,4.,0.]
    z,mu,sigma=prepare_targets(tok,torch.tensor([True,True,False]))
    assert torch.equal(mu,v[:2].mean(0))
    assert z[2,0].item()==99 and sigma[0].item()==1


@pytest.mark.parametrize('mode',[k for k in MODES if k not in ('bc','temporal')])
def test_action_prefix_and_no_grads_to_labels(mode):
    torch.manual_seed(2)
    aux=Auxiliary(mode,cond_dim=8)
    cond=torch.randn(4,8,requires_grad=True)
    actions=torch.randn(4,16,6,requires_grad=True)
    latent=torch.randn(4,POOL_DIM,requires_grad=True)
    alt=actions.detach().clone()
    alt[:,8:]+=100
    assert torch.equal(aux.predict(cond,actions),aux.predict(cond,alt))
    alt[:,0]+=100
    assert torch.equal(aux.predict(cond,actions),aux.predict(cond,alt))==(mode not in ACTION_CONDITIONED)
    aux(cond,actions,latent).backward()
    assert actions.grad is None and latent.grad is None
    assert cond.grad.abs().sum()>0


def test_checkpointed_blocks_match_gradients():
    torch.manual_seed(0)
    vit=TheiaViT(width=64).train()
    x=torch.randn(2,3,224,224)
    def backward(n):
        vit.checkpoint_blocks=n
        vit.zero_grad(set_to_none=True)
        out=vit(x)
        out[:,0,0].sum().backward()
        return out.detach(),torch.cat([p.grad.flatten() for p in vit.parameters()])
    y,grad=backward(0)
    y2,grad2=backward(4)
    torch.testing.assert_close(y,y2)
    torch.testing.assert_close(grad,grad2)


def test_portable_pixels_match_torch():
    rgb=np.random.default_rng(17).integers(0,256,(2,256,256,3),dtype=np.uint8)
    x=np.stack([resize(rgb[0],.9,interp='pil'),resize(rgb[1],interp='pil')])
    expected=transform(x[None]).numpy()[0]
    a,w,s=preprocess(rgb,np.ones(8))
    np.testing.assert_array_equal(np.concatenate([a,w]),expected)
    assert s.shape==(1,8)
    with pytest.raises(ValueError):
        preprocess(rgb,np.ones(6))
