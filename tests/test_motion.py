"""Trajectory boundaries, identity of the initial model and exact blind inference."""
import pytest
import torch
from hardware.motion_probe import MotionHead, compact, joint_history, half_roll, trimmed
from hardware.video_probe import D, Head


def test_finite_differences_never_cross_episodes_or_see_the_future():
    s=torch.tensor([1.,2.,5.,9.,12.,89.,93.,97.,88.,80.]).unsqueeze(1).repeat(1,6)
    ids=torch.tensor([1,1,1,1,1,4,4,4,4,4])
    hist=joint_history(s,ids)
    assert hist.shape==(10,18)
    assert hist[[0,5]].count_nonzero()==0
    assert hist[1,::6].tolist()==[1.,1.,1.]
    assert hist[4,::6].tolist()==[3.,7.,10.]
    assert hist[6,::6].tolist()==[4.,4.,4.]
    assert hist[-1,::6].tolist()==[-8.,-17.,-13.]
    other=s.clone()
    other[4:]+=800.
    torch.testing.assert_close(joint_history(other,ids)[:4],hist[:4],atol=0,rtol=0)
    with pytest.raises(ValueError):
        joint_history(s,ids.flip(0))


def test_half_roll_is_within_episode_permutation():
    ids=torch.tensor([0,0,0,0,1,1,1,3,3])
    q=half_roll(ids)
    assert torch.equal(ids[q],ids) and torch.equal(q.sort().values,torch.arange(len(q)))
    assert not torch.eq(q,torch.arange(len(q))).any()


@torch.no_grad()
def test_causal_head_has_zero_initial_effect_and_blind_can_be_pruned():
    torch.manual_seed(7)
    a=Head()
    torch.manual_seed(7)
    b=MotionHead()
    n=9
    x=torch.randn(n,D)
    s=torch.randn(n,6)
    t=torch.arange(n)%3
    d=torch.randn(n,18)
    torch.testing.assert_close(a(x,s,t)[0],b(x,s,t,d),rtol=0,atol=0)
    nn=sum(p.numel() for p in b.parameters())
    assert nn==486240+18*256
    b.motion.weight.normal_(std=.03)
    little=compact(b.state_dict())
    assert sum(p.numel() for p in little.values())==nn-256*D
    torch.testing.assert_close(b(x*0,s,t,d),trimmed(little,s,t,d),rtol=1.e-5,atol=1.e-6)
