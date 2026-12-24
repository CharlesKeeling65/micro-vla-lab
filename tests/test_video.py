"""Limit tests to synthetic tensors. The real 1.6 GB encoder is covered by its own audit."""
import torch
import numpy as np
import pytest
from hardware.video_encoder import history, make_input, forward
from hardware.video_probe import (create, model_id, theia_views, normalize, draws, validation_images, D,
                                  STUDENTS, MODES, source_mode)
from scripts.fruit_report import estimate


def test_histories_are_causal_and_left_padded():
    ix=torch.arange(5)
    h=history(ix,'clip224')
    assert h.tolist()==[[0,0,0,0],[0,0,0,1],[0,0,1,2],[0,1,2,3],[1,2,3,4]]
    assert torch.equal(h,history(ix,'clip384'))
    assert torch.equal(history(ix,'repeat224'),ix[:,None].expand(-1,4))
    assert torch.equal(history(ix,'image384'),ix[:,None])
    with pytest.raises(ValueError):
        history(ix,'future')


def test_batch_camera_color_time_order():
    b=torch.arange(5*2*3*2*2).reshape(5,2,3,2,2)
    inp=make_input(b,torch.tensor([0,4]),'clip224','cpu')
    assert inp.shape==(4,3,4,2,2)
    for c in range(2):
        for t in range(4):
            assert torch.equal(inp[c,:,t],b[0,c])
            assert torch.equal(inp[2+c,:,t],b[t+1,c])
    def mock(x):
        return torch.stack([v.expand(392,768) for v in torch.arange(x.shape[0]).float()])
    pooled=forward(mock,torch.zeros(4,3,4,224,224))
    assert pooled.shape==(2,2,768) and pooled[:,:,0].tolist()==[[0,1],[2,3]]


def test_theia_same_history_and_no_cls():
    tokens=torch.zeros(5,2,197,192)
    tokens[:,:,0,:]=100000
    for i in range(5):
        for c in range(2):
            tokens[i,c,1:]=i+10*c
    now,past=theia_views(tokens)
    assert past.shape==now.shape==(5,D)
    assert past[0].reshape(2,4,192)[:,:,0].tolist()==[[0]*4,[10]*4]
    assert past[-1].reshape(2,4,192)[:,:,0].tolist()==[[1,2,3,4],[11,12,13,14]]
    assert now[-1].reshape(2,4,192)[:,:,0].tolist()==[[4]*4,[14]*4]


def test_standardization_and_sampling_ignore_heldout():
    x=torch.tensor([[0.,7.],[2.,7.],[2000.,70.]])
    z,mu,sd=normalize(x,torch.tensor([True,True,False]))
    assert mu.tolist()==[1,7] and sd[0]==1 and sd[1]>0
    assert torch.isfinite(z).all() and z[-1,0]==1999
    ids=torch.tensor([1,3,5,7])
    draw=draws(ids,7,100,32)
    assert set(draw.ravel().tolist())==set(ids.tolist())
    assert torch.equal(draw,draws(ids,7,100,32))
    assert not torch.equal(draw,draws(ids,19,100,32))
    assert torch.equal(torch.sort(validation_images(ids)).values,ids)


def test_model_parity_including_distillation_controls():
    heads=[]
    auxiliary=[]
    for mode in MODES:
        head,aux=create(19,mode)
        heads.append(model_id(head))
        assert (aux is not None)==(mode in STUDENTS)
        if aux is not None:
            auxiliary.append(model_id(aux))
            assert source_mode(mode)=='theia'
    assert len(heads)==10 and len(set(heads))==1
    assert len(auxiliary)==2 and len(set(auxiliary))==1
    assert model_id(create(53,'distill')[0])!=heads[0]


def test_episode_weighting():
    a=np.array([[1.,5.,10.]]*3)
    b=np.array([[.5,4.,8.]]*3)
    labels=np.arange(3)
    e=estimate(a,b,np.ones(3),labels,100)
    assert np.allclose(e['bootstrap95'],3.5/3)
    assert e['better_seeds']==3


def test_data_budget_uses_nested_complete_training_episodes():
    from hardware.video_probe import training_ids,BUDGETS
    rows=[]
    for fruit,(n,v) in enumerate([(108,27),(24,6),(28,7)]):
        for j in range(n+v):
            rows.append(dict(episode_index=len(rows),val=j>=n,label=fruit))
    previous=set()
    for n in (16,40,160):
        chosen=training_ids(rows,n)
        assert chosen==training_ids(rows,n) and previous<set(chosen)
        assert all(not rows[k]['val'] for k in chosen)
        assert np.bincount([rows[k]['label'] for k in chosen]).tolist()==list(BUDGETS[n])
        previous=set(chosen)
    with pytest.raises(ValueError):
        training_ids(rows,80)
