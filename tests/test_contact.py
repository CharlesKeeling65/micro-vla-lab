"""Contact tests run without a renderer, serial interface or downloaded device runtime."""
import numpy as np
import pytest
import torch
from hardware import contact as sim
from hardware.so101_pick import Pick,palette,register
from scripts.linear_control import ridge,features


def test_palette_is_exact_for_spatial_softmax():
    rng=np.random.default_rng(123)
    rgb=rng.integers(0,256,(4,25,32,3),dtype=np.uint8)
    rgb[:,5:8]=rgb[0,0,0]
    model=Pick()
    with torch.no_grad():
        compressed=model(*palette(rgb))
        u=torch.from_numpy(rgb).float().flatten(1,2)
        raw=model.score(2.*torch.floor(u/16)/15.-1.).transpose(1,2)*4.
        v,h=torch.meshgrid(torch.linspace(-1,1,25),torch.linspace(-1,1,32),indexing='ij')
        point=raw.softmax(-1)@torch.stack((h,v),-1).flatten(0,1)
        dense=model.to_pose(point).reshape(4,2,3,3)
    torch.testing.assert_close(dense,compressed,rtol=1.e-5,atol=1.e-6)
    with pytest.raises(ValueError):
        model.infer(rgb[0],'put something away')


def test_registration_moves_right_without_wrapping():
    gray=np.broadcast_to(np.arange(160,dtype=np.uint8)[None,:,None],(160,160,3))
    corrected=register(gray)
    assert corrected.shape==gray.shape and np.all(corrected[:,:6]==0)
    np.testing.assert_array_equal(corrected[:,6:],gray[:,:-6])


@pytest.mark.skipif(not (sim.DIR/'so101_new_calib.xml').is_file(),
                    reason='Run scripts/bootstrap.sh to prepare SO-101 meshes')
def test_no_scripted_object_lift():
    model=sim.build()
    assert model.nmocap==0 and model.neq==0 and model.nq==20
    data=sim.mj.MjData(model)
    s=np.array([[.216,-.045],[.21,.031]])
    poses=sim.teach(model,s[0])
    ticks=[]
    positive=sim.run(model,data,s,0,poses,record=lambda phase,d:ticks.append((phase,d.time)))
    assert positive['success'] and positive['stages']['transport']['rise_mm']>=40.
    assert len(ticks)==230
    np.testing.assert_allclose(np.diff([t for _,t in ticks]),.04,atol=1.e-9)
    negative=sim.run(model,data,s,0,poses,close=False)
    assert not negative['grasp'] and not negative['lift'] and not negative['success']
    assert negative['stages']['transport']['rise_mm']<1.
    with pytest.raises(ValueError):
        sim.trajectory(model,np.full_like(poses,4.))


def test_ridge_intercept_and_action_shape():
    x=torch.tensor([[-2.],[0.],[2.]])
    y=torch.cat([3*x+100.,5*x-40.],1)
    w,b=ridge(x,y,alpha=1.e-5)
    torch.testing.assert_close(w,torch.tensor([[3.,5.]]),rtol=5.e-6,atol=1.e-6)
    torch.testing.assert_close(b,torch.tensor([100.,-40.]))
    a=torch.arange(3*4*16*7).reshape(3,4,16,7).float()
    assert features(a,'sequence').shape==(3,4,56)
    torch.testing.assert_close(features(a,'xyz_mean'),a[:,:,:8,:3].mean(2))
    torch.testing.assert_close(features(a,'mean'),a[:,:,:8].mean(2))
    with pytest.raises(ValueError):
        features(a[:,:,:5],'mean')

