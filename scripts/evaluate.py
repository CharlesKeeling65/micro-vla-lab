"""Choose actions from pixels + language + proprioception and step LIBERO.
One task per worker at a time. JSON files are written atomically, one per episode.
"""
from dataclasses import asdict
import argparse
import hashlib
import json
from pathlib import Path
import time
import os
import random
import numpy as np
import torch
from microvla.model import load_policy, SEQ_SHA, ROOT, BIG_SHA, static_recipe, Recipe
from microvla.data import SUITES
from microvla.sim import task_env, reset_task, cameras, state_vector, command, policy_input, CAMERAS


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+'\n')
    tmp.replace(path)


class Portable:
    """Use an exported CPU graph with the identical LIBERO front- and back-end."""
    def __init__(self,path):
        from microvla.edge import Edge
        self.engine=Edge(path,torch.get_num_threads())
        self.recipe=Recipe(**self.engine.card['recipe'])

    def embed(self,texts):
        if len(texts)!=1:
            raise ValueError('Portable policy requires batch one')
        return self.engine.embed(texts[0])

    def __call__(self,scene,text,wrist,state):
        return self.engine.normalized(scene.numpy(),text,wrist.numpy(),state.numpy())

    def denormalize(self,z):
        return torch.from_numpy(z*self.engine.std+self.engine.mean)


def step_no_pixels(env, control, obs):
    """Skip only unused RGB renders, preserving robosuite's observation clocks.

    Used exclusively when the next control is open loop. set_enabled() resets
    timestamps in robosuite 1.4.1 and can leave the next frame empty.
    """
    originals = {}
    try:
        for cam in CAMERAS:
            observable = env.env._observables[cam]
            originals[cam] = observable._sensor
            def previous(_cache, image=obs[cam]):
                return image
            previous.__modality__ = observable.modality
            observable._sensor = previous
        return env.step(control)
    finally:
        for cam, sensor in originals.items():
            env.env._observables[cam]._sensor = sensor


@torch.inference_mode()
def rollout(model, env, state, instruction, a, trace=None):
    start = time.monotonic()
    obs = reset_task(env, state, a.settle)
    def token(*parts):
        h = hashlib.sha256()
        for part in parts:
            h.update(np.ascontiguousarray(part).tobytes())
        return h.hexdigest()
    initial = dict(init_file_state=token(state),
                   nullspace=token(env.robots[0].controller.initial_joint),
                   settled_observation=token(state_vector(obs), *cameras(obs)))
    raw_pred, robot_state, actual, frames, task_inputs = [], [], [], [], []
    emb = model.embed([instruction])
    queries = 0
    done = False
    model_seconds = 0.
    for step in range(a.max_steps):
        if trace:
            frames.append(np.concatenate(cameras(obs), axis=1))
            robot_state.append(state_vector(obs))
        k = step % a.execute
        if k == 0:
            t = time.monotonic()
            scene, wrist, proprio = policy_input(obs, a.device, a.crop, a.interp)
            outputs = model(scene, emb, wrist, proprio)
            chunk = model.denormalize(outputs)[0].cpu().numpy()
            model_seconds += time.monotonic()-t
            queries += 1
            if trace:
                raw_pred.append(chunk)
                task_inputs.append(np.stack(cameras(obs)))
        control = command(chunk[k], a.gripper)
        if trace:
            actual.append(control)
        if a.sparse_render and not trace and k != a.execute-1:
            obs, _, done, _ = step_no_pixels(env, control, obs)
        else:
            obs, _, done, _ = env.step(control)
        if done:
            break
    elapsed = time.monotonic()-start
    if trace:
        import imageio.v2 as iio
        frames.append(np.concatenate(cameras(obs), axis=1))
        np.savez_compressed(trace.with_suffix('.npz'), predictions=raw_pred, states=robot_state,
                            executed=actual, rgb_at_replans=task_inputs, text=instruction)
        with iio.get_writer(trace.with_suffix('.mp4'), fps=20, codec='libx264', quality=8,
                            ffmpeg_log_level='error', output_params=['-threads','2','-movflags','+faststart']) as writer:
            for f in frames:
                writer.append_data(f)
    return dict(success=bool(done), steps=step+1, queries=queries, initial=initial,
                seconds=elapsed, policy_seconds=model_seconds)


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suites',nargs='+', choices=SUITES,default=['spatial'])
    p.add_argument('--tasks',nargs='+',type=int,choices=range(10),default=[0])
    p.add_argument('--episodes',type=int,default=1)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--reset-order',choices=['sequential','local'],
                   help='Advance RNG for skipped resets (default for new runs), or restart at the first requested episode.')
    p.add_argument('--execute',type=int,choices=range(1,17),default=16)
    p.add_argument('--max-steps',type=int,default=600)
    p.add_argument('--settle',type=int,default=10)
    p.add_argument('--seed',type=int,default=7)
    choose = p.add_mutually_exclusive_group()
    choose.add_argument('--checkpoint')
    choose.add_argument('--big', action='store_true',help='Use author 137M capacity control')
    choose.add_argument('--onnx',type=Path,help='Use an exported CPU graph with --device cpu')
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--crop',type=float,default=.9)
    p.add_argument('--interp',default='pil',choices=['linear','area','pil','cubic'])
    p.add_argument('--size',type=int,default=256)
    p.add_argument('--gripper',choices=('sign','raw'),default='sign')
    p.add_argument('--instruction',choices=('correct','next','reverse'),default='correct')
    p.add_argument('--out',type=Path,default=Path('runs/first'))
    p.add_argument('--video',type=int,default=1,help='Record first N episodes per task, 0 to disable.')
    p.add_argument('--sparse-render',action='store_true',help='Only render frames read by the policy (except video).')
    p.add_argument('--rank',type=int,default=0)
    p.add_argument('--workers',type=int,default=1)
    a=p.parse_args()
    if not (1 <= a.episodes <= 50 and 0 <= a.offset <= 50-a.episodes):
        p.error('Use only init states 0-49')
    if not (0 <= a.rank < a.workers and 1 <= a.max_steps <= 900 and 0 <= a.settle < 100):
        p.error('Invalid worker or episode configuration')
    if a.onnx and a.device!='cpu':
        p.error('The portable runtime uses CPU only, add --device cpu')
    return a


def run(a):
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True,exist_ok=True)
    if a.onnx:
        model=Portable(a.onnx)
    elif a.checkpoint:
        from microvla.train import load_trained
        model=load_trained(a.checkpoint,a.device)
    else:
        model=load_policy(a.device, static_recipe("big") if a.big else None)
    params = {k:getattr(a,k) for k in ('seed','max_steps','execute','settle','crop','interp','size',
                                       'gripper','instruction','device','sparse_render')}
    params['checkpoint_sha256'] = digest(a.checkpoint) if a.checkpoint else (BIG_SHA if a.big else SEQ_SHA)
    if a.onnx:
        import onnxruntime
        params.update(checkpoint_sha256=model.engine.card['checkpoint_sha256'],
                      graph_sha256=digest(a.onnx),text_sha256=model.engine.card['text_sha256'],
                      onnxruntime=onnxruntime.__version__,intra_op_threads=torch.get_num_threads())
    params['recipe'] = asdict(model.recipe)
    params['libero_commit'] = (ROOT/'sources/libero-commit.txt').read_text().strip()
    import mujoco, robosuite
    params['mujoco'] = mujoco.__version__
    params['robosuite'] = robosuite.__version__
    params['torch'] = str(torch.__version__)
    path = a.out/'protocol.json'
    if path.exists():
        recorded = json.loads(path.read_text())
        recorded["recipe"].setdefault("variant", "seqgru")
    if a.reset_order is None:
        a.reset_order = recorded.get("reset_order","local") if path.exists() else "sequential"
    if not path.exists() or "reset_order" in recorded or a.reset_order!="local":
        params["reset_order"]=a.reset_order
    if path.exists() and recorded != params:
        raise ValueError('Different evaluation protocol. Select a new --out directory.')
    write_json(path,params)
    # Interleave suites so that the longest tasks are spread across workers.
    jobs=[(s,i) for i in a.tasks for s in a.suites]
    for suite,index in jobs[a.rank::a.workers]:
        records = [(n,a.out/f'{suite}_{index:02}_{n:02}.json') for n in range(a.offset,a.offset+a.episodes)]
        if all(p.is_file() for n,p in records):
            continue
        env, states, instruction = task_env(suite,index,a.seed,a.size)
        try:
            prompt=instruction
            if a.instruction=='next':
                from libero.libero import benchmark
                ss='10' if suite=='ten' else suite
                prompt=benchmark.get_benchmark_dict()['libero_'+ss]().get_task((index+1)%10).language
            if a.instruction=='reverse':
                prompt=' '.join(reversed(instruction.split()))
            print(suite,index,prompt,flush=True)
            # Advance random draws even on resume. Some fixture poses and
            # rendering state live outside the serialized MuJoCo state.
            cursor=0
            for n,p in records:
                if p.is_file():
                    continue
                if a.reset_order=='sequential':
                    while cursor<n:
                        env.reset()
                        cursor+=1
                record = p.with_suffix('') if n-a.offset < a.video else None
                result = rollout(model,env,states[n],prompt,a,record)
                cursor=n+1
                result.update(suite=suite,task=index,episode=n,language=instruction,prompt=prompt,
                              video=record.with_suffix('.mp4').name if record else None)
                write_json(p,result)
                print(time.strftime('%F %T'),p.stem,'success',int(result['success']),
                      'steps',result['steps'],'time',round(result['seconds'],3),flush=True)
        finally:
            env.close()


if __name__=='__main__':
    run(parse_args())

