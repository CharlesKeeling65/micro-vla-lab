"""Controlled 200 ms observation shifts in LIBERO, CPU and simulator only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from microvla.data import ROOT, SUITES
from microvla.sim import cameras, command, policy_input, reset_task, state_vector, task_env
from microvla.train import load_trained
from scripts.evaluate import digest, step_no_pixels, write_json

PLAN = ROOT/'references/closed-delay.md'
MODEL = ROOT/'runs/atc_b128/step_025000.pt'
OUT = ROOT/'runs/closed_delay'
KINDS = ('fresh','front','wrist','both','state','all','skip')
LAG = 4
INTERVAL = 12
LIMIT = 600


def token(*arrays):
    h = hashlib.sha256()
    for x in arrays:
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def clocks(mode, t):
    """Times of table, wrist and proprioceptive inputs and first action row (zero based)."""
    if t < 0 or t % INTERVAL or mode not in KINDS:
        raise ValueError((mode,t))
    if t == 0:
        return 0,0,0,0
    old = t - LAG
    a = old if mode in ('front','both','all','skip') else t
    w = old if mode in ('wrist','both','all','skip') else t
    s = old if mode in ('state','all','skip') else t
    return a,w,s,LAG if mode == 'skip' else 0


def select(mode, t, now, past):
    a,w,s,row = clocks(mode,t)
    if t and (past is None or past[0] != t-LAG):
        raise ValueError('Stale input cache was not refreshed within this episode')
    values = tuple(now[j] if when == t else past[1][j] for j,when in enumerate((a,w,s)))
    return values,row


def render_at(t):
    return t % INTERVAL in (0,INTERVAL-LAG)


@torch.inference_mode()
def rollout(model, env, init, prompt, mode, limit=LIMIT):
    obs = reset_task(env, init, 10)
    initial = dict(init_file_state=token(init), nullspace=token(env.robots[0].controller.initial_joint),
                   settled_observation=token(state_vector(obs), *cameras(obs)))
    emb = model.embed([prompt])
    previous = None
    commands, schedule = [], []
    first_chunk = None
    at_second = None
    for t in range(limit):
        k = t % INTERVAL
        if k == INTERVAL-LAG:
            # Materialize a snapshot. Avoid aliasing a simulator's mutable observation buffers.
            previous = t, tuple(x.clone() for x in policy_input(obs,'cpu',.9,'pil'))
        if k == 0:
            if t == INTERVAL:
                at_second = token(state_vector(obs), *cameras(obs))
            now = policy_input(obs,'cpu',.9,'pil')
            (scene,wrist,s),row = select(mode,t,now,previous)
            chunk = model.denormalize(model(scene,emb,wrist,s))[0].numpy()
            if t == 0:
                first_chunk = token(chunk)
            assert chunk.shape == (16,7) and np.isfinite(chunk).all()
            schedule.append([t,*clocks(mode,t)])
            previous = None
        control = command(chunk[row+k])
        commands.append(control)
        if render_at(t+1):
            obs,_,done,_ = env.step(control)
        else:
            obs,_,done,_ = step_no_pixels(env,control,obs)
        if done:
            break
    return dict(success=bool(done), steps=t+1, queries=len(schedule), initial=initial,
                first_chunk=first_chunk, at_second_query=at_second, schedule=schedule,
                controls=token(np.asarray(commands,np.float32)))


def setup(args, mode, sha, threads):
    import mujoco, robosuite
    plan = digest(PLAN)
    if not __debug__ or plan != PLAN.with_suffix('.sha256').read_text().split()[0]:
        raise ValueError('Use Python assertions and the original evaluation plan')
    return dict(seed=7, mode=mode, checkpoint_sha256=sha, training_step=25000, plan=plan,
                script=digest(Path(__file__)), torch=str(torch.__version__), threads=threads,
                mujoco=mujoco.__version__, robosuite=robosuite.__version__, device='cpu', renderer='Mesa EGL',
                libero_commit=(ROOT/'sources/libero-commit.txt').read_text().strip(),
                crop=.9, interp='pil', size=256, gripper='sign', instruction='correct', sparse_render=True,
                max_steps=args.limit, execute=INTERVAL, delay=LAG, hz=20, settle=10,
                reset_order='sequential', pilot=args.pilot)


def evaluate(args):
    if '50_mesa.json' not in os.environ.get('__EGL_VENDOR_LIBRARY_FILENAMES',''):
        raise ValueError('Use Mesa software rendering with scripts/closed_delay.sh')
    torch.set_num_threads(1)
    sha = digest(args.model)
    ck = torch.load(args.model,map_location='cpu',weights_only=True)
    if not (ck['step']==25000 and ck['recipe']['variant']=='paper' and ck['training']['mode']=='atc'):
        raise ValueError('Use the immutable 25000-step ATC inference snapshot')
    del ck
    model = load_trained(args.model)
    jobs = [(s,j) for j in range(10) for s in SUITES]
    random.Random(91).shuffle(jobs)
    if args.pilot:
        jobs = [('spatial',0)]
    for mode in args.modes:
        folder = args.out/mode
        folder.mkdir(parents=True,exist_ok=True)
        file = folder/'protocol.json'
        spec = setup(args,mode,sha,torch.get_num_threads())
        if file.is_file() and json.loads(file.read_text()) != spec:
            raise ValueError(f'Different existing protocol in {folder}')
        write_json(file,spec)
        for suite,index in jobs[args.rank::args.workers]:
            paths = [folder/f'{suite}_{index:02}_{e:02}.json' for e in range(args.episodes)]
            if all(p.is_file() for p in paths):
                continue
            random.seed(7)
            np.random.seed(7)
            torch.manual_seed(7)
            env, states, prompt = task_env(suite,index,7,256)
            try:
                for n,path in enumerate(paths):
                    if path.is_file():
                        env.reset()
                        continue
                    tic = time.monotonic()
                    r = rollout(model, env, states[n], prompt, mode, args.limit)
                    r.update(suite=suite,task=index,episode=n,language=prompt,prompt=prompt,video=None)
                    write_json(path,r)
                    print(mode,path.stem,int(r['success']),r['steps'],round(time.monotonic()-tic,2),flush=True)
            finally:
                env.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--model',type=Path,default=MODEL)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--rank',type=int,default=0)
    p.add_argument('--modes',nargs='+',choices=KINDS,default=KINDS)
    p.add_argument('--episodes',type=int,default=5)
    p.add_argument('--limit',type=int,default=LIMIT)
    p.add_argument('--pilot',action='store_true')
    a=p.parse_args()
    if not 0<=a.rank<a.workers<=40 or not 0<a.episodes<=5 or not 0<a.limit<=LIMIT:
        p.error('Invalid partition or evaluation length')
    if (a.pilot or a.limit!=LIMIT or a.episodes!=5) and a.out.resolve()==OUT:
        p.error('Use a separate pilot output directory')
    evaluate(a)
