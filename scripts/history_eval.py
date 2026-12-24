"""Closed-loop LIBERO test of the four matched task-ID controls. No device commands."""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path
import time
import numpy as np
import torch
from hardware.fruit_data import theia
from microvla.data import ROOT, SUITES
from microvla.predictive import spatial_target
from microvla.sim import task_env, reset_task, cameras, state_vector, command, policy_input
from scripts.evaluate import digest, write_json, step_no_pixels
from scripts.history_train import OUT, MODES, SEEDS, Small, checked_plan, online

RESULTS=ROOT/'runs/history_eval'


def fingerprint(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


class Policy:
    def __init__(self,src,mode,seed,pilot=False):
        record=json.loads((src/'summary.json').read_text())
        self.sha=digest(src/'model.pt')
        cfg=record['config']
        assert cfg['plan']==checked_plan() and cfg['mode']==mode and cfg['seed']==seed
        assert record['files']['model.pt']==self.sha and (cfg['steps']==12000 or pilot)
        obj=torch.load(src/'model.pt',weights_only=True,map_location='cpu')
        self.mode=mode
        self.steps=obj['steps']
        self.labels=obj['labels']
        self.stats=obj['stats']
        self.head=Small().eval()
        self.head.load_state_dict(obj['head'],strict=True)
        assert obj['mode']==mode and len(self.labels)==40
        self.visual=theia('cpu') if mode.startswith('theia') else None

    def standardize(self,x,k):
        mu,sd=self.stats[k]
        return (x-mu)/sd

    def __call__(self,obs,task,history):
        s=self.standardize(torch.from_numpy(history[-1][None]),'state')
        h=self.standardize(torch.from_numpy(online(history)[None]),'diff') if self.mode.endswith('_q') else torch.zeros(1,24)
        if self.visual is not None:
            a,w,_=policy_input(obs,'cpu',1.,'pil')
            tokens=self.visual(torch.cat((a,w),0)).half().reshape(1,2,197,192)
            z=self.standardize(spatial_target(tokens),'feature')
        else:
            z=torch.zeros(1,1536)
        pred=self.head(z,s,task,h)
        mean,std=self.stats['action']
        return (pred*std+mean)[0].numpy()


@torch.inference_mode()
def rollout(policy,env,init,prompt,limit=600):
    tic=time.monotonic()
    label=torch.tensor([policy.labels.index(prompt)])
    obs=reset_task(env,init,10)
    initial=dict(init_file_state=fingerprint(init),nullspace=fingerprint(env.robots[0].controller.initial_joint),
                 settled_observation=fingerprint(state_vector(obs),*cameras(obs)))
    hist=[]
    seconds=0.
    queries=0
    for i in range(limit):
        hist.append(state_vector(obs))
        if i%16==0:
            started=time.monotonic()
            chunk=policy(obs,label,hist)
            seconds+=time.monotonic()-started
            queries+=1
        action=command(chunk[i%16])
        if (i+1)%16:
            obs,_,done,_=step_no_pixels(env,action,obs)
        else:
            obs,_,done,_=env.step(action)
        if done:
            break
    return dict(success=bool(done),steps=i+1,queries=queries,initial=initial,
                seconds=time.monotonic()-tic,policy_seconds=seconds)


def evaluate(args):
    import mujoco
    import robosuite
    if '50_mesa.json' not in os.environ.get('__EGL_VENDOR_LIBRARY_FILENAMES',''):
        raise ValueError('Use Mesa software rendering, see scripts/history_eval.sh')
    torch.set_num_threads(1)
    for seed in args.seeds:
        for mode in args.modes:
            folder=args.out/f's{seed}'/mode
            folder.mkdir(parents=True,exist_ok=True)
            p=Policy(args.train/f's{seed}'/mode,mode,seed,args.pilot)
            protocol=dict(seed=7,training_seed=seed,mode=mode,train_steps=p.steps,plan=checked_plan(),
                     evaluator=digest(Path(__file__)),checkpoint_sha256=p.sha,device='cpu',renderer='Mesa EGL',
                     torch=str(torch.__version__),mujoco=mujoco.__version__,robosuite=robosuite.__version__,
                     libero_commit=(ROOT/'sources/libero-commit.txt').read_text().strip(),
                     crop=1.,interp='pil',size=256,gripper='sign',instruction='correct',sparse_render=True,
                     max_steps=args.limit,execute=16,settle=10,reset_order='sequential')
            file=folder/'protocol.json'
            if file.exists():
                if json.loads(file.read_text())!=protocol:
                    raise RuntimeError('Protocol changed at '+str(file))
            else:
                write_json(file,protocol)
            jobs=[(s,j) for j in range(10) for s in SUITES]
            # Fixed permutation spreads long-horizon tasks across ranks.
            random.Random(91).shuffle(jobs)
            if args.pilot:
                jobs=[('spatial',0)]
            for suite,index in jobs[args.rank::args.workers]:
                paths=[folder/f'{suite}_{index:02}_{e:02}.json' for e in range(args.episodes)]
                if all(p.is_file() for p in paths):
                    continue
                random.seed(7)
                np.random.seed(7)
                torch.manual_seed(7)
                env,states,prompt=task_env(suite,index,7,256)
                try:
                    for n,path in enumerate(paths):
                        if path.is_file():
                            env.reset()
                            continue
                        r=rollout(p,env,states[n],prompt,args.limit)
                        r.update(suite=suite,task=index,episode=n,language=prompt,prompt=prompt,video=None)
                        write_json(path,r)
                        print(seed,mode,path.stem,int(r['success']),r['steps'],round(r['seconds'],2),flush=True)
                finally:
                    env.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train',type=Path,default=OUT)
    parser.add_argument('--out',type=Path,default=RESULTS)
    parser.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
    parser.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--rank',type=int,default=0)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--limit',type=int,default=600)
    parser.add_argument('--episodes',type=int,default=5)
    a=parser.parse_args()
    if not 0<=a.rank<a.workers<=40 or not 0<a.episodes<=5 or not 0<a.limit<=600:
        parser.error('Invalid partition or episode length')
    if (a.pilot or a.limit!=600 or a.episodes!=5) and a.out.resolve()==RESULTS:
        parser.error('Use a separate pilot directory')
    evaluate(a)
