"""Reconstruct the causal motion control from a held-out recording. No hardware I/O."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from hardware import fruit_data as fruit
from hardware.motion_probe import BASE, MODES, MotionHead, SHIFTS, trimmed
from hardware.video_replay import preprocess, features
from scripts.prepare_sources import digest


@torch.inference_mode()
def replay(folder,episode,frame,device):
    m=json.loads((folder/'summary.json').read_text())
    mode=m['config']['mode']
    ep=fruit.metadata()[episode]
    if mode not in MODES or episode<0 or not ep['val'] or not 0<=frame<ep['length'] or frame%fruit.STRIDE:
        raise ValueError('Use a held-out trajectory and a valid frame index divisible by 4')
    filename='compact.pt' if mode=='blind' else 'model.pt'
    assert digest(folder/filename)==m['artifacts'][filename]
    pkg=torch.load(folder/filename,weights_only=True,map_location='cpu')
    assert pkg['mode']==mode
    stats=pkg['stats']
    state,control=fruit.demo(ep)
    prior=[max(0,frame-k) for k in SHIFTS]
    changes=torch.from_numpy((state[frame]-state[prior]).reshape(1,18))
    def norm(x,key):
        mu,sd=stats[key]
        return (x-mu)/sd
    motion=norm(changes,'motion')
    s=norm(torch.from_numpy(state[frame][None]),'states')
    t=torch.tensor([ep['label']])
    if mode=='blind':
        used=[]
        params=0
        y=trimmed(pkg['head'],s,t,motion)
    else:
        pixels,used=preprocess(ep,frame//fruit.STRIDE,mode)
        z,params=features(mode,pixels,device)
        head=MotionHead().eval()
        head.load_state_dict(pkg['head'],strict=True)
        y=head(norm(z,mode),s,t,motion)
    delta=(y*stats['delta'][1]+stats['delta'][0])[0].numpy()
    # Evaluation only. No label was supplied to the policy other than the task category.
    with np.load(folder/'heldout.npz',allow_pickle=False) as f:
        pos=np.flatnonzero(f['ids']==episode)[frame//fruit.STRIDE]
        np.testing.assert_allclose(f['motion'][pos],motion.numpy()[0],atol=2.e-6)
        cached=f['correct'][pos]
    scale=stats['delta'][1].numpy()
    max_z=float((np.abs(delta-cached)/scale).max())
    assert max_z<.002
    commands=control[frame:frame+fruit.CHUNK]
    positions=delta+state[frame]
    return dict(mode=mode,episode=episode,frame=frame,task=fruit.TEXT[ep['label']],earlier_states=prior,
                images_used_per_camera=used,params=sum(w.numel() for w in pkg['head'].values()),vision=params,
                checkpoint=filename,valid=len(commands),replay_max_z=max_z,
                z_mae=float((np.abs(positions[:len(commands)]-commands)/scale).mean()),
                recorded=commands[0].tolist(),predicted=positions.tolist(),note='Recorded coordinates only. Never send commands.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=BASE/'b160/s7')
    p.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    p.add_argument('--episode',type=int,default=193)
    p.add_argument('--frame',type=int,default=16)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    p.add_argument('--report',type=Path)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    results={}
    for mode in args.modes:
        v=results[mode]=replay(args.root/mode,args.episode,args.frame,args.device)
        print(mode,v['params'],v['vision'],round(v['z_mae'],6),v['replay_max_z'],v['earlier_states'],flush=True)
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
