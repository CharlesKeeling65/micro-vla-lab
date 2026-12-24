"""Unit tests use tiny invented arrays, without the external demonstration dataset."""
import pytest
import torch

from hardware.sensor_delay import D, cameras, timeline, restore, intervention


def test_shared_window_intersection():
    # Episode 2 lasts 31 real frames (no fourth target at frame 28).
    # Episode 7 lasts 36 frames. History and clip inputs both have 12-frame lookback.
    ids = torch.tensor([2]*8 + [7]*9)
    remaining = torch.tensor(list(range(31,0,-4)) + list(range(36,0,-4)))
    valid = torch.arange(16)[None,:] < remaining[:,None]
    selected, f = timeline(ids, valid)
    assert selected.tolist() == [6,14,15,16]
    assert f[selected].tolist() == [24,24,28,32]
    for gap in (4,8,12):
        assert torch.equal(ids[selected-gap//4-3], ids[selected])


def test_invalid_mask_and_boundaries():
    valid = torch.ones((9,16),dtype=torch.bool)
    with pytest.raises(ValueError):
        timeline(torch.tensor([0]*3+[1]*3+[2]*3),valid)
    with pytest.raises(ValueError):
        timeline(torch.tensor([1]*8+[0]),valid)
    valid[4,9] = False
    with pytest.raises(ValueError):
        timeline(torch.tensor([4]*9),valid)
    valid[4,9:] = False
    with pytest.raises(ValueError):
        timeline(torch.tensor([4]*9),valid)


def test_camera_identity_and_source_time():
    two = torch.tensor([[10.,20.],[11.,21.]]).repeat_interleave(D//2,dim=1)
    now, before = torch.tensor([1]),torch.tensor([0])
    for mode, answer in [('front',[10.,21.]), ('wrist',[11.,20.]), ('both',[10.,20.]),
                         ('state',[11.,21.]), ('all',[10.,20.]), ('skip',[10.,20.])]:
        actual = cameras(two,now,before,mode)[0,::D//2]
        assert actual.tolist() == answer
    with pytest.raises(ValueError):
        cameras(two,now,before,'unknown')
    with pytest.raises(ValueError):
        cameras(two[:,:100],now,before,'front')


def test_skip_uses_old_anchor_and_last_four_rows():
    x = torch.arange(16).reshape(1,16,1).expand(1,16,6)
    old = torch.full((1,6),10.)
    stale, first = intervention('skip',12)
    assert stale and first == 12
    assert restore(x,old,first)[0,:,0].tolist() == [22.,23.,24.,25.]
    assert restore(x,old,0)[0,:,0].tolist() == [10.,11.,12.,13.]
    for mode in ['front','wrist','both']:
        assert intervention(mode,12) == (False,0)
    for mode in ['state','all']:
        assert intervention(mode,8) == (True,0)
    with pytest.raises(ValueError):
        restore(x,old,16)
    with pytest.raises(ValueError):
        intervention('skip',16)
