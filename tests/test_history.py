"""Check the historical controls using small, synthetic, offline examples."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.history_report import pairs
from scripts.history_train import changes, online, MODES, Small, D


def test_online_matches_offline_without_crossing_the_reset():
    episodes=np.repeat([0,1,2],[2,15,7])
    s=(np.arange(len(episodes),dtype=np.float32)**2)[:,None]*np.arange(1,9,dtype=np.float32)
    starts=[0,2,17]
    idx=SimpleNamespace(episode=episodes,episodes=[dict(start=j) for j in starts],state=s)
    frames=np.arange(len(s))
    diff=changes(idx,frames)
    assert diff.shape==(len(s),24)
    np.testing.assert_array_equal(diff[starts],0)
    for k,row in enumerate(diff):
        np.testing.assert_array_equal(online(s[starts[episodes[k]]:k+1]),row)
    np.testing.assert_array_equal(diff[16,::8],16**2-np.array([12,8,4])**2)
    s[14:]+=12345.
    np.testing.assert_array_equal(changes(idx,frames[:14]),diff[:14])
    with pytest.raises(ValueError):
        online([])


def test_zero_history_initialization_still_learns():
    torch.manual_seed(13)
    head=Small()
    assert sum(p.numel() for p in head.parameters())==506480
    z,s,t,h=torch.randn(2,D),torch.randn(2,8),torch.tensor([0,39]),torch.randn(2,24)
    y=head(z,s,t,h)
    assert y.shape==(2,16,7)
    torch.testing.assert_close(y,head(z,s,t,h*0),atol=0,rtol=0)
    y.abs().sum().backward()
    assert head.path.weight.grad.norm().item()>0


def test_only_matching_initial_conditions_contribute_to_restricted_comparison():
    shape=(1,2,2,3)
    flags={m:np.zeros(shape,np.int8) for m in MODES}
    ids={m:np.zeros(shape+(3,),int) for m in MODES}
    flags['theia'][0,0,0,:2]=1
    ids['theia'][0,0,0,1,2]=1
    ids['theia_q'][:]=2
    results=pairs(flags,ids)
    comp=results['theia_minus_blind']
    assert comp['by_id']['n']==12 and comp['by_id']['b_only']==2
    assert comp['matched']['n']==11 and comp['matched']['b_only']==1
    assert results['theia_q_minus_theia']['matched'] is None
