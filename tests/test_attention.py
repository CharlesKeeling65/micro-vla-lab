"""Numerical properties of the query and patch lesson."""
import numpy as np
import pytest
import torch
from scripts.attention import grid_mask,indices,effects,read_weights
from microvla.model import MicroVLA,static_recipe
from microvla.data import ROOT


def test_mask_tessellation_and_raster_order():
    grid=grid_mask(torch.arange(196))
    assert grid.shape==(196,1,224,224)
    assert (grid.sum(0)==1).all()
    assert (grid.sum((1,2,3))==256).all()
    assert grid[0,0,:16,:16].all()
    assert grid[14,0,16:32,:16].all()
    assert grid[195,0,-16:,-16:].all()


def test_top_ten_and_ranks_handle_ties():
    a=np.repeat(np.arange(20),2)
    rho,k=indices(a,a)
    assert rho==pytest.approx(1) and k==10
    rho,k=indices(a,-a)
    assert rho==pytest.approx(-1) and k==0
    with pytest.raises(ValueError):
        indices(a,[0.]*4)


def test_closing_flips_use_denormalized_values():
    x=dict(z=np.zeros((16,7)),masked=np.zeros((2,2,196,16,7)),
           sd=np.ones(7),mean=np.zeros(7))
    x['mean'][-1]=.25
    x['masked'][0,1,42,0,6]=-.5
    x['masked'][1,0,3,0,6]=-.1
    mae,flips=effects(x)
    assert flips.sum()==flips[0,1,42]==1
    assert mae[0,1,42]==pytest.approx(.5/112)


@pytest.mark.skipif(not (ROOT/'weights/potion/model.safetensors').exists(),reason='Optional fixed text table')
@torch.inference_mode()
def test_manual_query_readout_and_hook_removal():
    torch.manual_seed(4)
    m=MicroVLA(static_recipe()).eval()
    tok=torch.randn(1,2,197,192)
    emb=torch.randn(1,64)
    state=torch.randn(1,8)
    w,p,d,extra=read_weights(m,tok,emb,state)
    assert w.shape==(2,8,2,197) and w.min()>0
    assert not m.fusion.attn.refine_blocks[0]._forward_pre_hooks
    assert not m.fusion.attn.refine_blocks[-1].cross_attn._forward_hooks
    assert extra['cond'].shape==(1600,)
    assert d.max()<2e-5
    torch.testing.assert_close(m.head(m.features(tok,emb,state),m.recipe),p)
