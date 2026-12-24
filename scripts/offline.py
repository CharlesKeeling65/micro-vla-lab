"""Exhaustive held-out diagnostics over complete episodes, no trajectory sampling.

Each valid action in a target chunk counts once for that anchor. Also reports
first-step scores, across-episode and across-task means, and gripper label accuracy.
No action is sent to a robot or simulator here.
"""
import argparse
import json
import hashlib
from collections import defaultdict
from pathlib import Path
import time
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset
from microvla.indexed import Index
from microvla.train import load_trained
from microvla.data import resize, transform, ROOT


def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


class HeldOut(Dataset):
    def __init__(self, index, stride=1):
        self.index = index
        self.frame_ids = [i for e in index.episodes if e['split']=='val'
                          for i in range(e['start'],e['start']+e['length'],stride)]
    def __len__(self):
        return len(self.frame_ids)
    def __getitem__(self,j):
        i=self.frame_ids[j]
        k=int(self.index.episode[i])
        frames=np.stack([resize(f,interp='pil') for f in self.index.frames(i)])
        target,mask=self.index.target(i)
        return frames, self.index.state[i].copy(), self.index.label_ids[k], target,mask,k


def reduce_rows(x):
    # sums are over the 7 coordinates and the valid times in the target.
    raw=x[2:9]/x[1]
    return dict(frames=int(x[0]),valid_steps=int(x[1]),z_l1=float(raw.mean()),
                z_l1_by_dim=raw.tolist(),first_z_l1=float(x[9]/x[0]),
                sign_acc=float(x[10]/x[1]),constant_z_l1=float(x[11]/x[1]),
                first_sign_acc=float(x[12]/x[0]),majority_open=float(x[13]/x[1]))


@torch.inference_mode()
def evaluate(path, loader, idx, args):
    t=time.monotonic()
    info=torch.load(path, map_location='cpu', mmap=True,weights_only=True)
    training=info['training']
    model=load_trained(path,args.device)
    if training['split']!='train' or training['init'] is not None:
        raise ValueError('Only use checkpoints trained on the training split, without other warm starts.')
    if not np.allclose(model.action_mean.cpu().numpy(),idx.summary['by_split']['train']['mean']):
        raise ValueError('Action statistics do not match the training fold.')
    lang=model.embed(idx.labels)
    data=np.zeros((len(idx.episodes),14),dtype=np.float64)
    for bi,(rgb, state, label, target, mask, episode) in enumerate(loader):
        im=transform(rgb,args.device)
        y=model(im[:,0],lang[label.to(args.device)],im[:,1],state.to(args.device))
        y=y.cpu()
        target_z=(target-model.action_mean.cpu())/model.action_std.cpu()
        errors=(target_z-y).abs()
        grip=(y[:,:,6]*model.action_std[6].cpu()+model.action_mean[6].cpu()>=0)==(target[:,:,6]>=0)
        mat=torch.cat([torch.ones(len(y),1),mask.sum(1)[:,None],(errors*mask[:,:,None]).sum(1),
                       errors[:,0,:].mean(1)[:,None],(grip*mask).sum(1)[:,None],
                       (target_z.abs().mean(-1)*mask).sum(1)[:,None],grip[:,0,None],
                       ((target[:,:,6]<0)*mask).sum(1)[:,None]],dim=1)
        np.add.at(data,episode.numpy(),mat.numpy())
        if bi%100==0:
            print(path,bi,len(loader),f'{time.monotonic()-t:.1f}s',flush=True)
    ep_stats={}
    tasks=defaultdict(lambda:np.zeros(14,dtype=np.float64))
    for ei,ep in enumerate(idx.episodes):
        if ep['split']!='val':
            assert not data[ei].any()
            continue
        assert data[ei,0]==len(range(0,ep['length'],args.stride))
        ep_stats[ep['uid']]=reduce_rows(data[ei])
        tasks[(ep['suite'],ep['language'])]+=data[ei]
    if data.sum(0)[0]!=len(loader.dataset):
        raise RuntimeError('Missing held-out data')
    task_stats=[dict(suite=s,language=l,**reduce_rows(r)) for (s,l),r in sorted(tasks.items())]
    result=dict(checkpoint=path.as_posix(),checkpoint_sha256=sha(path),update=info['step'],
                train=training,device=args.device,stride=args.stride,meta_sha256=sha(ROOT/'data/index/metadata.json'),
                overall=reduce_rows(data.sum(0)),macro_episode_z_l1=float(np.mean([r['z_l1'] for r in ep_stats.values()])),
                macro_task_z_l1=float(np.mean([r['z_l1'] for r in task_stats])),
                episodes=len(ep_stats),per_task=task_stats,per_episode=ep_stats,seconds=time.monotonic()-t)
    print(path,result['overall'],flush=True)
    dest=path.with_suffix('.heldout.json' if args.stride==1 else '.stride'+str(args.stride)+'.json')
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=1)+'\n')
    tmp.replace(dest)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints',nargs='+',type=Path)
    parser.add_argument('--batch',default=24,type=int)
    parser.add_argument('--stride',default=1,type=int)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cpu')
    parser.add_argument('--threads',default=4,type=int)
    parser.add_argument('--workers',default=2,type=int)
    a=parser.parse_args()
    if min(a.batch,a.stride,a.threads)<1 or a.workers<0:
        parser.error('Invalid counts')
    torch.set_num_threads(a.threads)
    idx=Index()
    ds=HeldOut(idx,a.stride)
    loader=DataLoader(ds,batch_size=a.batch,num_workers=a.workers,persistent_workers=a.workers>0)
    for cp in a.checkpoints:
        evaluate(cp,loader,idx,a)
