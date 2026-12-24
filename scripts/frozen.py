"""Matched frozen-vision experiments on LIBERO. See references/frozen-plan.md.
No access to future frames or expert actions in the deployed policy.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from microvla.data import ROOT
from microvla.indexed import Index
from microvla.predictive import Auxiliary,MODES,future_indices,RESIDUAL,ACTION_CONDITIONED
from microvla.train import initialize,policy_dict,masked_l1,save_atomic
from scripts.libero_cache import load_cache,STRIDE,digest


def fingerprint(obj):
    h=hashlib.sha256()
    for name,v in sorted(obj.items()):
        h.update(name.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def sequence(index,ids,chunk=16):
    """No random frame splits. Future actions past the episode end are never labels."""
    eid=np.array(index.episode[ids],dtype=np.int64)
    ii=ids[:,None]+np.arange(chunk)
    valid=ii<len(index.episode)
    ii=ii.clip(0,len(index.episode)-1)
    valid&=index.episode[ii]==eid[:,None]
    target=index.action[ii].copy()
    target[~valid]=0
    return torch.from_numpy(eid),torch.from_numpy(target),torch.from_numpy(valid)


class Inputs:
    def __init__(self,index,m,gap):
        ids,self.tokens,pooled,card=load_cache(index)
        if gap<=0 or gap%STRIDE or gap>16:
            raise ValueError('Gap must align to stride and fit inside the chunk')
        self.ids=ids
        self.card=card
        self.eid,self.truth,self.mask=sequence(index,ids)
        self.train=torch.tensor([e['split']=='train' for e in index.episodes])[self.eid]
        self.train_ix=torch.where(self.train)[0]
        self.test_ix=torch.where(~self.train)[0]
        self.next,self.good=future_indices(torch.arange(len(ids)),self.eid,gap//STRIDE)
        assert np.all((ids[self.next.numpy()]-ids)[self.good.numpy()]==gap)
        assert torch.equal(self.train,self.train[self.next])
        self.labels=torch.tensor(index.label_ids)[self.eid]
        self.state=torch.from_numpy(index.state[ids])
        self.actions=m.normalize(self.truth)
        latent=torch.from_numpy(pooled.copy())
        stats=latent[self.train_ix]
        self.mean=stats.mean(0)
        self.std=stats.std(0,unbiased=False).clamp_min(1.e-4)
        self.latent=(latent-self.mean)/self.std

    def condition(self,ids,m,table,device):
        x=torch.from_numpy(self.tokens[ids.numpy()]).to(device,dtype=torch.float32)
        return m.features(x,table[self.labels[ids].to(device)],self.state[ids].to(device))

    def loss(self,ids,m,aux,table,device):
        cond=self.condition(ids,m,table,device)
        y=self.actions[ids].to(device)
        action=masked_l1(m.head(cond,m.recipe),y,self.mask[ids].to(device))
        mode=aux.mode
        if mode=='bc':
            return action,action.new_zeros(())
        sel=self.good[ids]
        keep=ids[sel]
        left=cond[sel.to(device)]
        ctrl=y[sel.to(device)]
        future=self.next[keep]
        if mode=='temporal':
            rhs=self.condition(future,m,table,device)
            return action,aux(left,ctrl,second=rhs)
        target=self.latent[keep if mode=='static' else future]
        if mode in RESIDUAL:
            target=target-self.latent[keep]
        return action,aux(left,ctrl,target=target.to(device))


@torch.inference_mode()
def validate(data,m,aux,table,device,batch):
    m.eval()
    aux.eval()
    ix=data.test_ix
    ok=data.good[ix]
    mode=aux.mode
    ids=ix[ok]
    # Shift by half the whole set, not one adjacent frame. No same trajectory.
    perturbed=ids.roll(len(ids)//2)
    assert not (data.eid[ids]==data.eid[perturbed]).any()
    shuffled=torch.arange(len(data.ids))
    shuffled[ids]=perturbed
    outputs=[]
    errors={}
    labels=['expert','policy','other_episode'] if mode in ACTION_CONDITIONED else ['hidden']
    for group in ix.split(batch):
        cond=data.condition(group,m,table,device)
        a=m.head(cond,m.recipe)
        outputs.append(a.cpu())
        if mode not in ('bc','temporal'):
            good=data.good[group]
            sub=group[good]
            if not len(sub):
                continue
            for label in labels:
                if label=='other_episode':
                    ctrl=data.actions[shuffled[sub]].to(device)
                elif label=='policy':
                    ctrl=a[good.to(device)]
                else:
                    ctrl=data.actions[sub].to(device)
                current=data.latent[sub]
                future=data.latent[data.next[sub]]
                pred=aux.predict(cond[good.to(device)],ctrl).cpu()
                if mode in RESIDUAL:
                    pred=pred+current
                errors.setdefault(label,[]).append((pred-future).abs().mean(-1))
            errors.setdefault('copy',[]).append((current-future).abs().mean(-1))
            errors.setdefault('train_mean',[]).append(future.abs().mean(-1))
    pred=torch.cat(outputs)
    shifted=m.denormalize(pred.to(device)).cpu()
    error=(pred-data.actions[ix]).abs().mean(-1)
    mask=data.mask[ix]
    grip=(shifted[:,:,6]>=0)==(data.truth[ix,:,6]>=0)
    result=dict(anchors=len(ix),valid_steps=int(mask.sum()),episodes=int(data.eid[ix].unique().numel()),
                z_mae=float(error[mask].mean()),first_z_mae=float(error[:,0].mean()),
                grip_accuracy=float(grip[mask].float().mean()),
                future_z_mae={k:float(torch.cat(v).mean()) for k,v in errors.items()},pairs=len(ids))
    per={}
    for eid in data.eid[ix].unique():
        take=mask & (data.eid[ix]==eid)[:,None]
        per[str(int(eid))]=float(error[take].mean())
    result.update(episode_z_mae=per,macro_episode_z_mae=float(np.mean(list(per.values()))))
    return result


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    dev=args.device
    index=Index()
    m=initialize(index,'train')
    m.vision.requires_grad_(False)
    data=Inputs(index,m,args.gap)
    aux=Auxiliary(args.mode,action_dim=7,gap=args.gap)
    rng=torch.Generator().manual_seed(args.seed)
    draws=data.train_ix[torch.randint(len(data.train_ix),(args.steps,args.batch),generator=rng)]
    plan=ROOT/'references/frozen-plan.md'
    cfg=dict(mode=args.mode,seed=args.seed,steps=args.steps,lr=.0002,batch=args.batch,warmup=300,init=None,
             split='train',freeze_vision=True,temperature=.1,aux_weight=.2,gap=args.gap,stride=STRIDE,
             device=dev,threads=args.threads,initial=fingerprint(m.state_dict()),plan=digest(plan),
             feature_sha256=data.card['sha256'],draws=hashlib.sha256(draws.numpy().tobytes()).hexdigest())
    config=out/'config.json'
    if config.exists():
        if cfg!=json.loads(config.read_text()):
            raise ValueError('Different run in the destination')
        if (out/'summary.json').exists() and (out/'model.pt').exists():
            if digest(out/'model.pt')!=json.loads((out/'summary.json').read_text())['model_sha256']:
                raise ValueError('Changed model')
            print('Already complete',out)
            return
    else:
        config.write_text(json.dumps(cfg,indent=2)+'\n')
    m=m.to(dev).train()
    aux=aux.to(dev).train()
    with torch.no_grad():
        table=m.embed(index.labels).detach()
    params=[p for p in m.parameters() if p.requires_grad]+list(aux.parameters())
    optim=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=.01)
    resume=out/'resume.pt'
    start=last_time=0
    log=[]
    if resume.exists():
        raw=torch.load(resume,weights_only=True,map_location='cpu')
        if raw['training']!=cfg:
            raise ValueError('Resume metadata changed')
        m.load_state_dict(raw['model'],strict=True)
        aux.load_state_dict(raw['aux'],strict=True)
        optim.load_state_dict(raw['optim'])
        start,last_time,log=raw['step'],raw['elapsed'],raw['log']
        del raw
    print('Start',out,start,'train/test anchors',len(data.train_ix),len(data.test_ix),flush=True)
    if dev=='cuda':
        torch.cuda.reset_peak_memory_stats()
    tic=time.monotonic()
    losses=[]
    limit=min(args.steps,args.stop_at or args.steps)
    if limit<start:
        raise ValueError('Requested stop precedes resume')
    for step in range(start+1,limit+1):
        scale=step/300 if step<=300 else .1+.9*(1+math.cos(math.pi*(step-300)/(args.steps-300)))/2
        optim.param_groups[0]['lr']=cfg['lr']*scale
        optim.zero_grad(set_to_none=True)
        action,extra=data.loss(draws[step-1],m,aux,table,dev)
        (action+cfg['aux_weight']*extra).backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optim.step()
        losses.append(torch.stack([action.detach(),extra.detach()]))
        if step==1 or step%200==0 or step==limit:
            avg=torch.stack(losses).mean(0).tolist()
            losses.clear()
            elapsed=last_time+time.monotonic()-tic
            log.append(dict(step=step,train_z_l1=avg[0],extra=avg[1],elapsed=elapsed))
            print(log[-1],flush=True)
        if step%1000==0 or step==limit:
            save_atomic(resume,dict(training=cfg,step=step,elapsed=elapsed,log=log,model=m.state_dict(),
                                   aux=aux.state_dict(),optim=optim.state_dict()))
    if limit!=args.steps:
        return
    metrics=validate(data,m,aux,table,dev,args.batch)
    save_atomic(out/'model.pt',policy_dict(m,args.steps,cfg))
    record=dict(training=cfg,model_sha256=digest(out/'model.pt'),train_anchors=len(data.train_ix),
                trainable=sum(p.numel() for p in params),auxiliary_parameters=sum(p.numel() for p in aux.parameters()),
                log=log,validation=metrics)
    if dev=='cuda':
        record.update(peak_mib=torch.cuda.max_memory_allocated()/2**20)
    tmp=out/'summary.tmp'
    tmp.write_text(json.dumps(record,indent=2)+'\n')
    tmp.replace(out/'summary.json')
    print(out,'z_mae',metrics['z_mae'],'grip_accuracy',metrics['grip_accuracy'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=MODES,default='bc')
    p.add_argument('--device',choices=['cuda','cpu'],default='cpu')
    p.add_argument('--steps',type=int,default=12000)
    p.add_argument('--stop-at',type=int)
    p.add_argument('--threads',type=int,default=5)
    p.add_argument('--gap',type=int,default=8)
    p.add_argument('--seed',type=int,default=7)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    if args.steps<1 or args.batch<2 or args.threads<1:
        p.error('Invalid training settings')
    run(args)
