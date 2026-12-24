"""Replay one recorded SO-101 observation through frozen video or image features.

No dependent training-only teacher for a distilled student. This script never
publishes the output on a bus. The recorded action is consulted after inference.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from hardware import fruit_data as fruit
from hardware import video_encoder as video
from hardware import video_probe as probes
from microvla.data import transform
from microvla.predictive import spatial_target
from scripts.prepare_sources import digest


def preprocess(ep,anchor,mode):
    if not 0<=anchor*fruit.STRIDE<ep['length']:
        raise ValueError('Requested anchor is not part of this demonstration.')
    if mode=='blind':
        return None,[]
    key=mode if mode in video.MODES else 'clip224' if mode=='history' else 'image224'
    indices=video.history(torch.tensor([anchor]),key)
    live=indices[0].tolist()
    prefix=video.frames(ep,int(key[-3:]),first=anchor+1)
    observation=prefix[live]
    return observation,[fruit.STRIDE*i for i in live]


def features(mode,obs,device):
    if mode=='blind':
        return torch.zeros(1,probes.D),0
    images=transform(obs,device)
    if mode.startswith(('image','clip','repeat')):
        backbone=video.load(device)
        tokens=video.forward(backbone,images.transpose(0,1).transpose(1,2).contiguous())
        result=tokens.reshape(1,probes.D)
    else:
        backbone=fruit.theia(device)
        tok=backbone(images.flatten(0,1)).reshape(-1,2,197,192).half().float()
        if mode=='history':
            result=tok[:,:,1:].mean(2).transpose(0,1).reshape(1,probes.D)
        elif mode=='theia':
            result=spatial_target(tok)
        else:
            raise ValueError(mode)
    return result.cpu(),sum(p.numel() for p in backbone.parameters())


@torch.inference_mode()
def replay(folder,episode,frame,device):
    meta=json.loads((folder/'summary.json').read_text())
    if frame%fruit.STRIDE:
        raise ValueError('Use the original frame number, a multiple of 4.')
    if digest(folder/'model.pt')!=meta['artifacts']['model.pt']:
        raise ValueError('Different head checkpoint')
    package=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
    mode=package['mode']
    assert set(package['stats'])=={mode,'delta','states'}
    assert mode==probes.source_mode(meta['config']['mode'])
    rows=fruit.metadata()
    if not 0<=episode<len(rows) or not rows[episode]['val']:
        raise ValueError('Choose a held-out episode.')
    ep=rows[episode]
    obs,used=preprocess(ep,frame//fruit.STRIDE,mode)
    z,params=features(mode,obs,device)
    state,control=fruit.demo(ep)
    x=torch.from_numpy(state[frame:frame+1])
    code=torch.tensor([ep['label']])
    stats=package['stats']
    def standard(a,k):
        mu,sd=stats[k]
        return (a-mu)/sd
    head=probes.Head().eval()
    head.load_state_dict(package['head'],strict=True)
    pred=head(standard(z,mode),standard(x,'states'),code)[0]
    delta=pred*stats['delta'][1]+stats['delta'][0]
    pos=delta[0].numpy()+state[frame]
    # Evaluation only. The policy never consumed target commands or future images.
    ix=frame//fruit.STRIDE
    with np.load(folder/'heldout.npz',allow_pickle=False) as cache:
        row=np.flatnonzero(cache['ids']==episode)[ix]
        np.testing.assert_array_equal(cache['states'][row],x.numpy()[0])
        saved=cache['correct'][row]
    valid=control[frame:frame+fruit.CHUNK]
    difference=np.abs(saved-delta.numpy()[0])
    std=stats['delta'][1].numpy()
    assert np.isfinite(pos).all()
    return dict(episode=episode,frame=frame,images_used_per_camera=used,task=fruit.TEXT[ep['label']],
                study_name=meta['config']['mode'],inference_encoder=mode,device_encoder=device,
                head_parameters=sum(p.numel() for p in head.parameters()),encoder_parameters=params,
                valid_steps=len(valid),state=state[frame].tolist(),first_recorded_target=valid[0].tolist(),
                positions=pos.tolist(),z_mae=float((np.abs(pos[:len(valid)]-valid)/std).mean()),
                replay_vs_cache_max_z=float((difference/std).max()),
                units='LeRobot demonstration coordinates. Offline inspection only.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=probes.OUT/'s7/distill')
    p.add_argument('--episode',type=int,default=193)
    p.add_argument('--frame',type=int,default=16)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    p.add_argument('--report',type=Path)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    r=replay(a.folder,a.episode,a.frame,a.device)
    if a.report:
        a.report.parent.mkdir(exist_ok=True,parents=True)
        a.report.write_text(json.dumps(r,allow_nan=False,indent=2)+'\n')
    print(r['study_name'],'→',r['inference_encoder'],r['images_used_per_camera'],r['task'])
    print('first position block row',np.round(r['positions'][0],4))
    print('recorded first position',np.round(r['first_recorded_target'],4))
    print('block z-MAE',r['z_mae'],'vs cached inference max z',r['replay_vs_cache_max_z'])
