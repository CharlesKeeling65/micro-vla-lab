"""Collect paired action interventions in independent LIBERO simulations.
No physical command interface. See references/branch-plan.md before using any result.
"""
import argparse
import gc
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from microvla.sim import task_env, reset_task, cameras, state_vector, command, policy_input
from microvla.model import load_policy, ROOT, SEQ_SHA
from scripts.summarize import SUITES
from scripts.libero_cache import digest

LABELS=('original','left','right','no_translation','repeat')
INDICES=(10,20,30,40)
CASES=list(itertools.product(SUITES,range(10),INDICES))
SEED=7


def fingerprint(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        v=np.ascontiguousarray(a)
        h.update(str((v.dtype,v.shape)).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def branches(actions):
    """Rotate simulation XY commands only. Z and the last four axes stay as specified."""
    assert actions.shape==(8,7) and np.isfinite(actions).all() and np.max(abs(actions))<=1
    group=np.repeat(actions[None],len(LABELS),axis=0)
    group[1,:,0]=-actions[:,1]
    group[1,:,1]=actions[:,0]
    group[2,:,0]=actions[:,1]
    group[2,:,1]=-actions[:,0]
    group[3,:,:3]=0
    return group


def observation(env,obs):
    data=env.sim.data
    rgb=np.stack(cameras(obs))
    state=state_vector(obs)
    q=env.get_sim_state().copy()
    extra=fingerprint(data.ctrl, data.qacc_warmstart, data.qfrc_applied, data.xfrc_applied)
    return dict(rgb=rgb,state=state,sim=q,extra=extra,
                controller=fingerprint(env.robots[0].controller.initial_joint))


@torch.inference_mode()
def chunk(model,obs,prompt):
    a,w,s=policy_input(obs,'cpu',.9,'pil')
    x=model.denormalize(model(a,[prompt],w,s))[0].numpy()
    return np.asarray([command(row) for row in x],dtype='float64')


def provenance():
    import mujoco,robosuite
    return dict(seed=SEED,reference=SEQ_SHA,plan=digest(ROOT/'references/branch-plan.md'),
                libero=(ROOT/'sources/libero-commit.txt').read_text().strip(),
                torch=str(torch.__version__),mujoco=mujoco.__version__,robosuite=robosuite.__version__,
                labels=list(LABELS),nominal_crop=.9,settle=10,prefix_length=16,branch_length=8,
                device='cpu',threads=torch.get_num_threads(),source=digest(Path(__file__)))


def collect(model,suite,task,episode):
    starts=[]
    finishes=[]
    before=[]
    early=[]
    after=[]
    for n in range(len(LABELS)):
        # New instance to avoid carrying hidden controller state between branches.
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        env,states,prompt=task_env(suite,task,SEED)
        try:
            obs=reset_task(env,states[episode])
            before.append(fingerprint(states[episode],env.get_sim_state(),state_vector(obs),*cameras(obs)))
            if n==0:
                language=prompt
                prefix=chunk(model,obs,prompt)
            assert language==prompt
            done_at=0
            for t,a in enumerate(prefix):
                obs,_,done,_=env.step(a.tolist())
                if done and not done_at:
                    done_at=t+1
            starts.append(observation(env,obs))
            if n==0:
                actions=branches(chunk(model,obs,prompt)[:8])
            for t,a in enumerate(actions[n]):
                obs,_,done,_=env.step(a.tolist())
                if done and not done_at:
                    done_at=17+t
            early.append(done_at)
            finishes.append(observation(env,obs))
            after.append(fingerprint(finishes[-1]['rgb'],finishes[-1]['state'],finishes[-1]['sim']))
        finally:
            env.close()
            del env
            gc.collect()
    return dict(text=language,suite=suite,task=task,episode=episode,
                before=np.array(before),early=np.array(early),ends=np.array(after),
                prefix=prefix,actions=actions,
                **{k:np.stack([x[k] for x in starts]) for k in starts[0]},
                **{'end_'+k:np.stack([x[k] for x in finishes]) for k in finishes[0]})


def check(z):
    """Report every component separately. Exclude early terminations and unmatched starts."""
    np.testing.assert_array_equal(z['actions'],branches(z['actions'][0]))
    reasons=[]
    for k in ('before','rgb','state','sim','extra','controller'):
        if not np.all(z[k]==z[k][0]):
            reasons.append(k)
    if np.any((z['early']>0)&(z['early']<24)):
        reasons.append('early')
    return reasons,bool(z['ends'][0]==z['ends'][4])


def name(case):
    return f'{case[0]}_{case[1]:02}_{case[2]:02}.npz'


def run(a):
    torch.set_num_threads(a.threads)
    model=load_policy('cpu')
    a.out.mkdir(parents=True,exist_ok=True)
    config=provenance()
    protocol=a.out/'protocol.json'
    if protocol.exists():
        if json.loads(protocol.read_text())!=config:
            raise ValueError('Branch collection protocol changed. Start in a fresh directory.')
    else:
        tmp=a.out/f'protocol.{os.getpid()}.tmp'
        tmp.write_text(json.dumps(config,indent=2)+'\n')
        tmp.replace(protocol)
    cases=CASES[:a.limit or len(CASES)][a.rank::a.workers]
    for i,case in enumerate(cases):
        tic=time.monotonic()
        p=a.out/name(case)
        if not p.exists():
            data=collect(model,*case)
            tmp=p.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,**data)
            tmp.replace(p)
        with np.load(p,allow_pickle=False) as z:
            reasons,repeat=check(z)
            print(i+1,len(cases),case,'excluded',reasons,'same repeat',repeat,
                  'seconds',round(time.monotonic()-tic,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('runs/branches'))
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--rank',type=int,default=0)
    p.add_argument('--workers',type=int,default=1)
    a=p.parse_args()
    if not 0<=a.rank<a.workers or a.threads<1 or not 0<=a.limit<=len(CASES):
        p.error('Ill-defined case range or process count')
    run(a)
