"""A causal proprioception control for the SO-101 V-JEPA transfer experiment.
Run only on recordings, never on hardware. See references/motion-plan.md.
"""
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from hardware.fruit_data import CHUNK, STRIDE, COMMIT, JOINTS
from hardware.video_probe import (Head, D, SEEDS, create, data, draws, model_id,
                                  normalize, signature, validation_images)
from microvla.data import ROOT
from microvla.train import masked_l1
from scripts.prepare_sources import digest
from scripts.video_budget import SOURCE

PLAN = ROOT/'references/motion-plan.md'
MODES = ('blind','theia','image224','clip224')
SHIFTS = (4,8,12)
BASE = ROOT/'runs/motion'
CASES = ('correct','no_change','wrong_motion','wrong_image','wrong_text')


def joint_history(state, ids):
    """State is already subsampled every four frames. Never cross an episode."""
    if len(state)==0 or state.shape!=(len(ids),6) or ids.ndim!=1:
        raise ValueError('Expected a nonempty [anchors,6] matrix and one ID per row')
    if (ids[1:]<ids[:-1]).any() or not torch.isfinite(state).all():
        raise ValueError('Need sorted IDs and finite states')
    index=torch.arange(len(ids),device=state.device)
    start=torch.where(torch.cat((ids.new_ones(1,dtype=torch.bool),ids[1:]!=ids[:-1])),
                      index,0).cummax(0).values
    old=torch.maximum(index[:,None]-index.new_tensor(SHIFTS)//STRIDE,start[:,None])
    if not torch.equal(ids[old],ids[:,None].expand_as(old)):
        raise ValueError('Episode boundary violated')
    return (state[:,None,:]-state[old]).flatten(1)


def half_roll(ids):
    """Evaluation-only negative control. Never used to fit a policy."""
    out=torch.arange(len(ids))
    for ep in torch.unique(ids):
        ix=torch.where(ids==ep)[0]
        out[ix]=ix.roll(len(ix)//2)
    assert torch.equal(ids[out],ids)
    return out


class MotionHead(Head):
    def __init__(self):
        super().__init__()
        self.motion=nn.Linear(18,256,bias=False)
        nn.init.zeros_(self.motion.weight)

    def forward(self,z,s,t,diff):
        x=torch.cat((z,s,F.one_hot(t,3).to(s)),1)
        first=self.layers[0](x)+self.motion(diff)
        h=self.layers[3](self.layers[2](self.layers[1](first)))
        return self.readout(h).reshape(-1,CHUNK,6)


def compact(state):
    """Remove 1536 permanently zero feature columns of the blind policy."""
    result={k:v.detach().cpu().clone() for k,v in state.items()}
    if result['layers.0.weight'].shape!=(256,D+9):
        raise ValueError('Invalid weight matrix')
    result['layers.0.weight']=result['layers.0.weight'][:,D:].clone()
    return result


def trimmed(state,s,t,diff):
    x=torch.cat((s,F.one_hot(t,3).to(s)),1)
    def affine(x,k):
        return F.linear(x,state[k+'.weight'],state[k+'.bias'])
    h=F.gelu(affine(x,'layers.0')+F.linear(diff,state['motion.weight']))
    return affine(F.gelu(affine(h,'layers.2')),'readout').view(-1,CHUNK,6)


def observations(budget,modes):
    d=data(modes,budget=budget)
    dz,mu,sd=normalize(joint_history(d['states'],d['ep']),d['train'])
    d.update(motion=dz)
    d['stats']['motion']=(mu,sd)
    d['signatures']['motion']=signature(dz)
    return d


def atomic_save(out,package):
    tmp=out.with_suffix('.pt.part')
    torch.save(package,tmp)
    tmp.replace(out)


def run(d,budget,mode,seed,out,threads,device='cpu',steps=3000,batch=32):
    if digest(PLAN)!=PLAN.with_suffix('.sha256').read_text().split()[0]:
        raise RuntimeError('Check motion plan integrity')
    train=torch.where(d['train'])[0]
    val=torch.where(d['val'])[0]
    take=draws(train,seed,steps,batch)
    assert d['train'][take].all() and not d['val'][take].any()
    original,_=create(seed,mode)
    torch.manual_seed(seed)
    head=MotionHead()
    assert all(torch.equal(t,head.state_dict()[k]) for k,t in original.state_dict().items())
    z,s,t,m,target,mask=[d[k] for k in (mode+'_z','states_z','labels','motion','delta_z','mask')]
    with torch.no_grad():
        i=take[0]
        torch.testing.assert_close(original(z[i],s[i],t[i])[0],head(z[i],s[i],t[i],m[i]),rtol=0,atol=0)
    prereq=ROOT/'runs'/SOURCE[budget]/f's{seed}'/mode/'summary.json'
    prev=json.loads(prereq.read_text())['config']
    assert model_id(original)==prev['head']
    if steps==3000:
        assert prev['draws']==signature(take) and prev['batch']==batch
    assert prev['episodes']==d['episodes']
    for k in (mode,'delta','states'):
        assert prev['features'][k]==d['signatures'][k]
    params=dict(seed=seed,mode=mode,budget=budget,episodes=d['episodes'],device=device,steps=steps,
                batch=batch,threads=threads,shifts=list(SHIFTS),stride=STRIDE,joints=JOINTS,source=COMMIT,
                plan=digest(PLAN),implementation=digest(Path(__file__)),prior=digest(prereq),init=model_id(original),
                draws=signature(take),motion=d['signatures']['motion'],lr=.001,final_lr=.0001,decay=.01,clip=1.)
    out.mkdir(exist_ok=True,parents=True)
    if (out/'summary.json').is_file():
        saved=json.loads((out/'summary.json').read_text())
        if saved['config']!=params or any(digest(out/f)!=sha for f,sha in saved['artifacts'].items()):
            raise RuntimeError('Different experiment at '+str(out))
        print('Verified',budget,mode,seed,flush=True)
        return
    print('Training',budget,seed,mode,flush=True)
    head.to(device)
    optimizer=torch.optim.AdamW(head.parameters(),lr=params['lr'],weight_decay=params['decay'])
    inputs=[arr.to(device) for arr in (z,s,t,m,target,mask)]
    take=take.to(device)
    if device=='cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    logs=[]
    for step,b in enumerate(take):
        lr=.0001+.00045*(1+math.cos(math.pi*step/max(steps-1,1)))
        optimizer.param_groups[0]['lr']=lr
        optimizer.zero_grad(set_to_none=True)
        x,u,c,hist,y,valid=(arr[b] for arr in inputs)
        loss=masked_l1(head(x,u,c,hist),y,valid)
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(),params['clip'],error_if_nonfinite=True)
        optimizer.step()
        if step==0 or (step+1)%250==0 or step+1==steps:
            logs.append(dict(step=step+1,loss=float(loss.detach()),lr=lr,seconds=time.monotonic()-start))
    peak=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None
    head.cpu().eval()
    stats={k:d['stats'][k] for k in ('delta','states','motion',mode)}
    atomic_save(out/'model.pt',dict(head=head.state_dict(),stats=stats,mode=mode,steps=steps,seed=seed))
    package=torch.load(out/'model.pt',weights_only=True,map_location='cpu')
    checked=MotionHead().eval()
    checked.load_state_dict(package['head'],strict=True)
    mu,sd=stats['delta']
    ids=d['ep'][val]
    no_change=(-stats['motion'][0]/stats['motion'][1]).expand(len(val),-1)
    regimes=dict(correct=(val,m[val],0),no_change=(val,no_change,0),wrong_motion=(val,m[val][half_roll(ids)],0),
                 wrong_image=(validation_images(val),m[val],0),wrong_text=(val,m[val],1))
    scores={}
    predictions={}
    small=None
    artifacts=['model.pt','heldout.npz']
    with torch.inference_mode():
        for k,(source,motion,shift) in regimes.items():
            pred=checked(z[source],s[val],(t[val]+shift)%3,motion)
            assert torch.isfinite(pred).all()
            scores[k]=float(masked_l1(pred,target[val],mask[val]))
            predictions[k]=(pred*sd+mu).numpy()
        if mode=='blind':
            assert not z.count_nonzero()
            reduced=compact(package['head'])
            atomic_save(out/'compact.pt',dict(head=reduced,mode='blind',stats={k:v for k,v in stats.items() if k!='blind'}))
            artifacts.append('compact.pt')
            saved=torch.load(out/'compact.pt',map_location='cpu',weights_only=True)
            pred=trimmed(saved['head'],s[val],t[val],m[val])*sd+mu
            err=float(np.abs(pred.numpy()-predictions['correct']).max())
            np.testing.assert_allclose(pred.numpy(),predictions['correct'],atol=2.e-4,rtol=1.e-5)
            small=dict(params=sum(t.numel() for t in saved['head'].values()),max_abs=err,
                       bytes=(out/'compact.pt').stat().st_size)
    np.savez(out/'heldout.npz',ids=ids.numpy(),truth=d['delta'][val].numpy(),mask=mask[val].numpy(),
             motion=m[val].numpy(),**predictions)
    record=dict(config=params,training_anchors=len(train),val_anchors=len(val),valid_steps=int(mask[val].sum()),
                params=sum(v.numel() for v in head.parameters()),peak_mib=peak,logs=logs,
                motion_mean=stats['motion'][0].tolist(),motion_std=stats['motion'][1].tolist(),
                scores=scores,compact=small,artifacts={f:digest(out/f) for f in artifacts})
    tmp=out/'summary.tmp'
    tmp.write_text(json.dumps(record,allow_nan=False,indent=2)+'\n')
    tmp.replace(out/'summary.json')
    print('Result',budget,seed,mode,round(scores['correct'],6),'elapsed',round(logs[-1]['seconds'],2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--budgets',type=int,nargs='+',choices=list(SOURCE),default=[160,40,16])
    p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
    p.add_argument('--modes',choices=MODES,nargs='+',default=MODES)
    p.add_argument('--out',type=Path,default=BASE)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--steps',type=int,default=3000)
    a=p.parse_args()
    if a.steps<2 or a.threads<1 or (a.steps!=3000 and a.out.resolve()==BASE):
        p.error('Use a new folder for nonstandard test lengths.')
    torch.set_num_threads(a.threads)
    for n in a.budgets:
        arrays=observations(n,a.modes)
        for seed in a.seeds:
            for mode in a.modes:
                run(arrays,n,mode,seed,a.out/f'b{n}'/f's{seed}'/mode,a.threads,a.device,a.steps)
