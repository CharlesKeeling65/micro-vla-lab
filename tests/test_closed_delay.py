"""Check the clocks and actual row selection independently of any model or simulator."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import closed_delay as check


def test_clocks_and_history_guard():
    for mode in check.KINDS:
        assert check.clocks(mode,0)==(0,0,0,0)
    assert check.clocks('front',12)==(8,12,12,0)
    assert check.clocks('wrist',12)==(12,8,12,0)
    assert check.clocks('both',24)==(20,20,24,0)
    assert check.clocks('state',24)==(24,24,20,0)
    assert check.clocks('skip',24)==(20,20,20,4)
    assert [t for t in range(30) if check.render_at(t)]==[0,8,12,20,24]
    with pytest.raises(ValueError):
        check.select('all',24,('a','b','c'),(8,('d','e','f')))
    with pytest.raises(ValueError):
        check.clocks('fresh',8)


class Dummy:
    def __init__(self):
        self.inputs=[]

    def embed(self, prompts):
        return prompts[0]

    def __call__(self, a, text, w, s):
        assert text=='dummy'
        self.inputs.append((a.item(),w.item(),s.item()))
        out=torch.zeros(1,16,7)
        out[0,:,0]=(torch.arange(16)+1)/20
        return out

    def denormalize(self,x):
        return x


class Counter:
    def __init__(self):
        self.robots=[SimpleNamespace(controller=SimpleNamespace(initial_joint=np.ones(3)))]
        self.sent=[]
        self.rendered=[]

    def step(self, ctrl, pixel=True):
        self.sent.append(ctrl[0])
        if pixel:
            self.rendered.append(len(self.sent))
        return len(self.sent),0,len(self.sent)==26,None


@pytest.mark.parametrize('mode',check.KINDS)
def test_rollout_consumes_exact_time_window(monkeypatch,mode):
    env=Counter()
    policy=Dummy()
    monkeypatch.setattr(check,'reset_task',lambda *args:0)
    monkeypatch.setattr(check,'state_vector',lambda obs:np.array([obs]))
    monkeypatch.setattr(check,'cameras',lambda obs:(np.array([obs]),np.array([obs])))
    monkeypatch.setattr(check,'policy_input',lambda obs,*args:tuple(torch.tensor([obs]) for _ in range(3)))
    monkeypatch.setattr(check,'step_no_pixels',lambda env,cmd,obs:env.step(cmd,False))
    info=check.rollout(policy,env,np.zeros(3),'dummy',mode,100)
    assert info['success'] and info['steps']==26 and info['queries']==3
    assert env.rendered==[8,12,20,24]
    assert policy.inputs==[check.clocks(mode,t)[:3] for t in (0,12,24)]
    assert info['schedule']==[[t,*check.clocks(mode,t)] for t in (0,12,24)]
    begin=5 if mode=='skip' else 1
    expected=list(range(1,13))+list(range(begin,begin+12))+[begin,begin+1]
    np.testing.assert_allclose(env.sent,np.array(expected)/20)

def test_independent_time_audit_catches_future_or_wrong_action():
    from scripts.closed_delay_report import verify_clock
    for mode in check.KINDS:
        for i in range(0,600,12):
            verify_clock([i,*check.clocks(mode,i)],mode)
    with pytest.raises(ValueError):
        verify_clock([12,8,8,8,0],'skip')
    with pytest.raises(ValueError):
        verify_clock([24,20,28,20,4],'skip')
    with pytest.raises(ValueError):
        verify_clock([12,12,8,12,0],'front')
