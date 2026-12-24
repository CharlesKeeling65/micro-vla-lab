"""Quick maths, preprocessing and mechanistic checks. All tests run on CPU."""
import numpy as np
import torch
import pytest
from pathlib import Path
from microvla.train import info_nce,masked_l1,initialize,projection,backward_cached,batch_loss
from microvla.model import MicroVLA,load_policy,static_recipe,ROOT
from microvla.data import transform,resize,read_shard,shards
from microvla.indexed import Examples,Index,MODES
from microvla.sim import state_vector,command
from torch.utils.data import DataLoader
from scripts.summarize import report,wilson
from collections import Counter
import json

HAS_DATA=(ROOT/'data/index/metadata.json').exists()
HAS_WEIGHTS=(ROOT/'weights/seqgru/model.pt').exists()
HAS_TRACE=(ROOT/'runs/pilot/spatial_00_00.npz').exists()
data_only=pytest.mark.skipif(not HAS_DATA,reason='requires indexed demonstration shards')
model_only=pytest.mark.skipif(not HAS_WEIGHTS,reason='requires seqGRU checkpoint')


def test_mask_padding_has_no_gradient():
    x=torch.full((1,16,7),11.,requires_grad=True)
    with torch.no_grad():
        x[0,:2]=torch.tensor([.2,.6])[:,None]
    y=torch.zeros_like(x)
    mask=torch.arange(16)[None,:]<2
    loss=masked_l1(x,y,mask)
    assert loss.item()==pytest.approx(.4)
    loss.backward()
    assert torch.count_nonzero(x.grad[0,2:])==0
    assert torch.allclose(x.grad[0,:2],torch.full_like(x.grad[0,:2],1/14))


def test_infonce_has_global_negatives():
    x=torch.eye(2)
    assert info_nce(x,x,.5).item()==pytest.approx(np.log(1+np.exp(-2.)))
    assert info_nce(x,torch.flip(x,[0]),.5)>info_nce(x,x,.5)
    with pytest.raises(ValueError):
        info_nce(x[:1],x[:1],.1)


def test_preprocess_units_and_controller():
    im=np.zeros((256,256,3),np.uint8)
    im[0,0,0]=255
    assert not np.any(resize(im,.9))
    assert resize(im,1.,180)[-1,-1,0]>0
    pair=transform(np.full((1,2,224,224,3),255,np.uint8))
    assert pair.shape==(1,2,3,224,224)
    assert pair[0,0,0,0,0].item()==pytest.approx((1-.485)/.229)
    x=state_vector({'robot0_eef_quat':np.array([0,0,1,1])/np.sqrt(2),
                    'robot0_eef_pos':np.arange(3),'robot0_gripper_qpos':[.03,-.03]})
    assert x==pytest.approx([0,1,2,0,0,np.pi/2,.03,-.03])
    assert command(np.array([-2,0,1,2,0,0,-.1]))==[-1,0,1,1,0,0,-1]
    with pytest.raises(ValueError):
        command(np.full(7,np.nan))
    with pytest.raises(ValueError):
        command(np.zeros(6))


@data_only
def test_index_vs_direct_and_boundaries():
    idx=Index()
    assert len(idx.labels)==40 and len(idx.episodes)==1693
    assert len(idx.action)==273465
    assert len(idx.select('val'))==19913
    assert len({ep['uid'] for ep in idx.episodes})==len(idx.episodes)
    assert Counter(ep['language'] for ep in idx.episodes if ep['split']=='val')=={s:3 for s in idx.labels}
    assert not set(idx.episode[idx.select('train')]).intersection(idx.episode[idx.select('val')])
    rng=np.random.default_rng(2)
    for suite in ['spatial','object','goal','ten']:
        direct=next(read_shard(shards(suite)[0]))
        e=next(e for e in idx.episodes if e['uid']==direct.uid)
        for t in [0,30,len(direct.action)-1]:
            i=e['start']+t
            assert all(np.array_equal(x,y) for x,y in zip(idx.frames(i),direct.frames(t)))
            np.testing.assert_array_equal(idx.state[i],direct.state[t])
            np.testing.assert_array_equal(idx.action[i],direct.action[t])
            for _ in range(3):
                j=idx.second(i,rng,8)
                assert i!=j and abs(j-i)<=8 and idx.episode[i]==idx.episode[j]
        target,mask=idx.target(e['start']+e['length']-5)
        np.testing.assert_array_equal(target[:5],direct.action[-5:])
        assert mask.sum()==5 and np.all(target[5:]==0)
        with pytest.raises(IndexError):
            direct.chunk(len(direct.action)-5)


@data_only
def test_paired_anchors_and_resume_consistency():
    idx=Index()
    examples=[Examples(idx,10,m)[4] for m in MODES]
    assert len(set(x['time'][0] for x in examples))==1
    both=dict(zip(MODES,examples))
    assert np.array_equal(*both['same']['images'])
    assert not np.array_equal(*both['simclr']['images'])
    assert both['atc']['time'][1]==both['tcn']['time'][1]
    resumed=Examples(idx,2,'atc',start=4)[0]
    for key,x in resumed.items():
        np.testing.assert_array_equal(x,both['atc'][key])


@model_only
def test_mean_and_gru_differ_on_order():
    phrases=['put the red cup in the blue cup','put the blue cup in the red cup']
    with torch.inference_mode():
        a=MicroVLA(static_recipe())
        assert a.cond_dim==1600
        assert sum(p.numel() for p in a.parameters())==10451952
        assert a.text_adapter.table.numel()==1889792
        x=a.embed(phrases)
        torch.testing.assert_close(x[0],x[1],rtol=1e-5,atol=1e-6)
        b=load_policy()
        assert b.cond_dim==3136
        assert sum(p.numel() for p in b.parameters())==12368496
        x=b.embed(phrases)
        assert (x[0]-x[1]).abs().max()>.01
        torch.testing.assert_close(b.embed([phrases[1]])[0],b.embed(['short',phrases[1]])[1])
        u=torch.randn(3,16,7)
        torch.testing.assert_close(b.denormalize(b.normalize(u)),u)


@model_only
@pytest.mark.skipif(not HAS_TRACE,reason='requires the recorded pilot trace')
def test_cpu_replay_matches_gpu_trace_and_gripper():
    a=np.load(ROOT/'runs/pilot/spatial_00_00.npz')
    rgb=np.stack([np.stack([resize(x,.9,interp='pil'),resize(w,interp='pil')]) for x,w in a['rgb_at_replans']])
    img=transform(rgb)
    with torch.inference_mode():
        net=load_policy()
        z=net(img[:,0],[a['text'].item()]*len(img),img[:,1],torch.tensor(a['states'][::16]))
        action=net.denormalize(z).numpy()
    np.testing.assert_allclose(action,a['predictions'],rtol=1e-4,atol=2e-5)
    np.testing.assert_allclose(np.array([command(y) for y in action.reshape(-1,7)]),a['executed'],rtol=1e-4,atol=2e-5)
    assert (1+np.flatnonzero(np.diff(a['executed'][:,6]))).tolist()==[42]


@data_only
@pytest.mark.skipif(not (ROOT/'weights/theia/model.safetensors').exists(),reason='requires Theia')
def test_cache_gradient_matches_full_batch():
    torch.manual_seed(18)
    idx=Index()
    model=initialize(idx)
    aux=projection(model.cond_dim)
    table=model.embed(idx.labels).detach()
    # Unequal lengths at the end of a trajectory make per-slice mask averaging incorrect.
    b=next(iter(DataLoader(Examples(idx,4,'atc'),batch_size=4)))
    b['mask'][0,2:]=False
    x,y=batch_loss(model,aux,b,table,'cpu')
    (x+.2*y).backward()
    params=list(model.parameters())+list(aux.parameters())
    assert all(p.grad is not None for p in params)
    ref=torch.cat([p.grad.detach().flatten() for p in params])
    model.zero_grad(set_to_none=True)
    aux.zero_grad(set_to_none=True)
    xx,yy=backward_cached(model,aux,b,table,'cpu',.1,.2,1,2)
    torch.testing.assert_close(x,xx,rtol=1e-4,atol=1e-6)
    torch.testing.assert_close(y,yy,rtol=1e-4,atol=1e-6)
    got=torch.cat([p.grad.detach().flatten() for p in params])
    rel=((got-ref).norm()/ref.norm()).item()
    print('global gradient relative L2 difference',rel)
    assert rel<1e-4


def test_summary_consistency(tmp_path):
    row=dict(suite='goal',task=1,episode=2,steps=32,queries=2,success=False,language='x',prompt='x')
    (tmp_path/'protocol.json').write_text(json.dumps(dict(max_steps=32,execute=16,instruction='correct')))
    file=tmp_path/'goal_01_02.json'
    file.write_text(json.dumps(row))
    assert report(tmp_path)['overall']['successes']==0
    row['steps']=31
    file.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        report(tmp_path)
    assert wilson(8,8)[0]<.70

