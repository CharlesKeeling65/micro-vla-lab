"""Read-only continuation audit. Optionally freeze a copy of a stopped ATC run.
All operations run on the CPU and never advance the optimizer or a robot.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import os
import shutil
import tempfile

import numpy as np
import torch

from microvla.data import ROOT
from microvla.indexed import Index, Examples
from microvla.train import load_trained, projection, batch_loss


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def rate(step, cfg):
    warm=cfg['warmup']
    return step/max(1,warm) if step<=warm else .1+.45*(1+math.cos(math.pi*(step-warm)/(cfg['steps']-warm)))


def check_transfer(net, pack, step):
    """Recreate AdamW parameter groups in the exact order used by scripts/train.py."""
    aux=projection(net.cond_dim)
    aux.load_state_dict(pack['aux'],strict=True)
    core=[p for name,p in net.named_parameters() if not name.startswith('vision.') and p.requires_grad]
    core.extend(aux.parameters())
    vis=list(net.vision.parameters())
    cfg=pack['training']
    assert cfg['mode']=='atc' and not cfg['freeze_vision'] and cfg['accum']==1
    opt=torch.optim.AdamW([dict(params=core),dict(params=vis)],weight_decay=.01)
    opt.load_state_dict(pack['optim'])
    assert len(opt.state)==len(core)+len(vis) and len(opt.param_groups)==2
    for group,base in zip(opt.param_groups,(cfg['lr'],cfg['vision_lr'])):
        assert math.isclose(group['lr'],base*rate(step,cfg),rel_tol=1.e-10)
        assert group['weight_decay']==.01
        for p in group['params']:
            assert p in opt.state and torch.isfinite(p).all()
            slot=opt.state[p]
            assert slot['step'].item()==step and (slot['exp_avg_sq']>=0).all()
            for k in ('exp_avg','exp_avg_sq'):
                assert slot[k].shape==p.shape and torch.isfinite(slot[k]).all()
    return aux,dict(states=len(opt.state),sizes=[len(core),len(vis)],update=step,
                    lr=[g['lr'] for g in opt.param_groups])


def next_input(net,aux,pack):
    """Examine the first two examples after the boundary. No optimization."""
    cfg=pack['training']
    ix=Index()
    start=pack['step']*cfg['batch']
    kw=dict(mode=cfg['mode'],split=cfg['split'],seed=cfg['seed'],window=cfg['window'])
    assert cfg['memorize']==0
    part=Examples(ix,2,start=start,**kw)
    whole=Examples(ix,start+2,start=0,**kw)
    rows=[part[j] for j in range(2)]
    for j,row in enumerate(rows):
        other=whole[start+j]
        for k in row:
            np.testing.assert_array_equal(row[k],other[k])
    batch=torch.utils.data.default_collate(rows)
    with torch.inference_mode():
        table=net.embed(ix.labels)
        loss,ssl=batch_loss(net,aux,batch,table,torch.device('cpu'),cfg['temperature'])
        assert torch.isfinite(loss) and torch.isfinite(ssl)
    return dict(first_global_index=start,count=2,images=list(batch['images'].shape),
                before_update=True,finite=True)


def freeze(src, dst, expected):
    """Publish an immutable, hash-checked copy within the run, never overwrite it."""
    if dst.is_symlink():
        raise ValueError('Unexpected symbolic link')
    if not dst.exists():
        with tempfile.NamedTemporaryFile(dir=dst.parent,prefix='resume-copy-') as f:
            with src.open('rb') as original:
                shutil.copyfileobj(original,f)
            f.flush()
            os.fsync(f.fileno())
            assert digest(Path(f.name))==expected
            os.link(f.name,dst)
    if digest(dst)!=expected:
        raise ValueError('A different checkpoint already exists at this step')


def inspect(folder,step,save=False,full=True):
    live=folder/'resume.pt'
    policy=folder/f'step_{step:06}.pt'
    snapshot=folder/f'resume_{step:06}.pt'
    src=snapshot if snapshot.is_file() else live
    assert not src.is_symlink() and src.is_file() and policy.is_file()
    before=digest(src)
    cfg=json.loads((folder/'config.json').read_text())
    pack=torch.load(src,weights_only=True,map_location='cpu')
    inference=torch.load(policy,weights_only=True,map_location='cpu')
    assert pack['step']==inference['step']==step
    assert pack['training']==inference['training']==cfg
    assert 0<step<=cfg['steps']
    assert pack['recipe']['variant']=='paper'
    for k in ('action_mean','action_std','recipe'):
        assert pack[k]==inference[k]
    assert pack['model'].keys()==inference['model'].keys()
    for k,t in pack['model'].items():
        assert torch.equal(t,inference['model'][k]),k
    net=load_trained(src)
    aux,state=check_transfer(net,pack,step)
    first=next_input(net,aux,pack) if full and step<cfg['steps'] else None
    assert digest(src)==before
    data=dict(step=step,planned=cfg['steps'],policy_sha256=digest(policy),resume_sha256=before,
              optimizer=state,parameters=sum(p.numel() for p in net.parameters()),next_examples=first)
    if save:
        if not full:
            raise ValueError('Check the sample stream before saving')
        freeze(src,snapshot,before)
        text=json.dumps(data,indent=2,allow_nan=False)+'\n'
        meta=snapshot.with_suffix('.json')
        if meta.exists():
            assert json.loads(meta.read_text())==data
        else:
            with meta.open('x') as out:
                out.write(text)
    return data


def restore_snapshot(folder, dest, data):
    """Create a fresh working directory from verified immutable files, never update the old run."""
    label=f"{data['step']:06}"
    snapshot=folder/f'resume_{label}.pt'
    policy=folder/f'step_{label}.pt'
    meta=snapshot.with_suffix('.json')
    cfg=folder/'config.json'
    sources=(snapshot,policy,meta,cfg)
    if any(x.is_symlink() or not x.is_file() for x in sources):
        raise ValueError('First save an independent snapshot and its JSON audit')
    if (json.loads(meta.read_text())!=data or digest(snapshot)!=data['resume_sha256']
            or digest(policy)!=data['policy_sha256'] or not data['next_examples']):
        raise ValueError('Snapshot and audit disagree, or next examples are unavailable')
    if dest.exists() or dest.is_symlink():
        raise FileExistsError('Choose a new, empty destination path')
    dest.mkdir(parents=True,mode=0o700,exist_ok=False)
    freeze(cfg,dest/'config.json',digest(cfg))
    freeze(policy,dest/policy.name,data['policy_sha256'])
    freeze(meta,dest/'restored_from.json',digest(meta))
    # Install resume.pt last. The normal launcher refuses to start with only a config.
    freeze(snapshot,dest/'resume.pt',data['resume_sha256'])
    if any((dest/name).samefile(src) for name,src in [('resume.pt',snapshot),(policy.name,policy)]):
        raise RuntimeError('Unexpected shared file')
    if inspect(dest,data['step'])!=data:
        raise ValueError('Recovered run did not pass the independent audit')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=ROOT/'runs/atc_b128')
    p.add_argument('--step',type=int,default=40000)
    p.add_argument('--save',action='store_true',help='Keep an additional verified file at resume_NNNNNN.pt')
    p.add_argument('--no-examples',action='store_true',help='Skip the data check, cannot be combined with --save')
    p.add_argument('--copy-to',type=Path,help='Recover a verified snapshot into a new run, without training.')
    a=p.parse_args()
    if not __debug__:
        p.error('Do not disable assertions')
    torch.set_num_threads(3)
    if a.copy_to and a.no_examples:
        p.error('Recovery requires checking the next two samples')
    data=inspect(a.folder,a.step,a.save,not a.no_examples)
    if a.copy_to:
        restore_snapshot(a.folder,a.copy_to,data)
    print(json.dumps(data,indent=2))
