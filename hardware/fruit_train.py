"""Offline SO-101 transfer lesson. This file has no robot, motor or serial interface.

Uses the 8-query design with frozen Theia, and learns a separate 6-joint state
projection and 16x6 delta-position head, all in the dataset's native units.
Never treats simulator actions, radians or encoder ticks as LeRobot positions.
"""
import argparse
from collections import Counter
import json
import time
from pathlib import Path
import math
import numpy as np
import torch
from torch import nn
from microvla.data import transform,ROOT
from microvla.model import MicroVLA,MLPHead,static_recipe
from microvla.train import masked_l1,save_atomic
from microvla.predictive import Auxiliary,MODES,prepare_targets,future_indices,ACTION_CONDITIONED,RESIDUAL
from hardware.fruit_data import metadata,decode,canonical,cache_path,theia,COMMIT,TEXT,FRUITS,JOINTS,STRIDE,CHUNK


class RecordedJointPolicy(MicroVLA):
    def __init__(self):
        super().__init__(static_recipe())
        self.vision.requires_grad_(False)
        self.proprio_proj[0]=nn.Linear(6,64)
        self.head=MLPHead(input_size=1600,action_dim=6)
        self.action_mean=torch.zeros(6)
        self.action_std=torch.ones(6)
        self.register_buffer('state_mean',torch.zeros(6))
        self.register_buffer('state_std',torch.ones(6))
        for layer in [self.fusion.film,self.fusion.attn.pool]:
            nn.init.ones_(layer.gamma_proj.bias)
            nn.init.zeros_(layer.beta_proj.bias)

    def cached(self,tok,emb,state):
        cond=self.condition(tok,emb,state)
        return self.head(cond,self.recipe)

    def condition(self,tok,emb,state):
        return self.features(tok,emb,(state-self.state_mean)/self.state_std)

    def forward(self,scene,text,wrist,state):
        return self.cached(self.images(scene,wrist),self.embed(text),state)

    def positions(self,z,state):
        return self.denormalize(z)+state[:,None,:]


class StateOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(6,256),nn.GELU(),nn.Linear(256,256),nn.GELU(),nn.Linear(256,96))
    def forward(self,x):
        return self.net(x).reshape(-1,CHUNK,6)


def arrays(rows):
    n=sum(len(range(0,e['length'],STRIDE)) for e in rows)
    features=torch.empty(n,2,197,192,dtype=torch.float16)
    state=torch.empty(n,6)
    delta=torch.empty(n,CHUNK,6)
    mask=torch.empty(n,CHUNK,dtype=torch.bool)
    val=torch.empty(n,dtype=torch.bool)
    label=torch.empty(n,dtype=torch.long)
    episode=torch.empty(n,dtype=torch.long)
    start=0
    for e in rows:
        with np.load(cache_path(e),allow_pickle=False) as row:
            assert row['commit'].item()==COMMIT and row['stride']==STRIDE
            end=start+len(row['frame_state'])
            for out,key in [(features,'features'),(state,'frame_state'),(delta,'offsets'),(mask,'mask')]:
                out[start:end].copy_(torch.from_numpy(row[key]))
            val[start:end]=e['val']
            label[start:end]=e['label']
            episode[start:end]=e['episode_index']
            start=end
    assert start==n
    return features,state,delta,mask,val,label,episode


def outcome(pred,truth,valid,scale,ep):
    errors=(pred-truth).abs()
    norm=(errors/scale).mean(-1)
    score=norm[valid].mean().item()
    per_ep={str(int(k)):norm[ep==k][valid[ep==k]].mean().item() for k in torch.unique(ep)}
    return dict(z_mae=score,macro_episode_z_mae=float(np.mean(list(per_ep.values()))),
                native_mae_by_joint=errors[valid].mean(0).tolist(),first_z_mae=norm[:,0].mean().item(),
                final_z_mae=norm[:,-1][valid[:,-1]].mean().item(),per_episode=per_ep)


def train(a):
    out=Path(a.out)
    if (out/'model.pt').exists():
        raise FileExistsError('Choose a new --out to keep the previous experiment.')
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng=torch.Generator().manual_seed(a.seed)
    device=a.device
    rows=metadata()
    print('Loading cached vision features',flush=True)
    features,state,delta,mask,val,label,ep=arrays(rows)
    train_ids=torch.where(~val)[0]
    test_ids=torch.where(val)[0]
    model=RecordedJointPolicy()
    model.vision.vit.load_state_dict(theia('cpu').state_dict())
    model.state_mean.copy_(state[~val].mean(0))
    model.state_std.copy_(state[~val].std(0,unbiased=False).clamp_min(1.e-5))
    valid=delta[~val][mask[~val]]
    model.action_mean.copy_(valid.mean(0))
    model.action_std.copy_(valid.std(0,unbiased=False).clamp_min(1.e-5))
    target=model.normalize(delta)
    model=model.to(device)
    with torch.no_grad():
        table=model.embed(TEXT).detach()
    base=StateOnly().to(device)
    if a.gap%STRIDE!=0 or not 1<=a.gap<=CHUNK:
        raise ValueError('The target gap must be a positive multiple of the sample stride, at most the chunk length.')
    aux=Auxiliary(a.mode,gap=a.gap).to(device)
    latent=None
    if a.mode not in ('bc','temporal'):
        latent,lmean,lstd=prepare_targets(features,~val)
    params=[p for p in model.parameters() if p.requires_grad]+list(aux.parameters())
    opts=[torch.optim.AdamW(ps,lr=a.lr,weight_decay=.01) for ps in (params,base.parameters())]
    tic=time.monotonic()
    logs=[]
    if device=='cuda':
        torch.cuda.reset_peak_memory_stats()
    for step in range(1,a.steps+1):
        ix=train_ids[torch.randint(len(train_ids),(a.batch,),generator=rng)]
        obs=state[ix].to(device)
        tok=features[ix].to(device,dtype=torch.float32)
        emb=table[label[ix].to(device)]
        y=target[ix].to(device)
        take=mask[ix].to(device)
        scale=min(1.,step/100)*(.1+.9*(1+math.cos(math.pi*step/a.steps))/2)
        for opt in opts:
            opt.param_groups[0]['lr']=a.lr*scale
            opt.zero_grad(set_to_none=True)
        cond=model.condition(tok,emb,obs)
        pred=model.head(cond,model.recipe)
        simpler=base((obs-model.state_mean)/model.state_std)
        main_loss=masked_l1(pred,y,take)
        state_loss=masked_l1(simpler,y,take)
        if a.mode=='bc':
            extra=main_loss.new_zeros(())
        else:
            nxt,valid_pair=future_indices(ix,ep,a.gap//STRIDE)
            keep=valid_pair.to(device)
            fut=nxt[valid_pair]
            if a.mode=='temporal':
                other=model.condition(features[fut].to(device,dtype=torch.float32),table[label[fut].to(device)],
                                      state[fut].to(device))
                extra=aux(cond[keep],y[keep],second=other)
            else:
                ids=ix[valid_pair] if a.mode=='static' else fut
                z_target=latent[ids]
                if a.mode in RESIDUAL:
                    z_target=z_target-latent[ix[valid_pair]]
                extra=aux(cond[keep],y[keep],target=z_target.to(device))
        (main_loss+state_loss+a.weight*extra).backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_(base.parameters(),1.,error_if_nonfinite=True)
        for opt in opts:
            opt.step()
        if step==1 or step%100==0 or step==a.steps:
            z=dict(step=step,batch_z_l1=main_loss.item(),state_only_batch_z_l1=state_loss.item(),aux=extra.item(),elapsed=time.monotonic()-tic)
            logs.append(z)
            print(z,flush=True)
    model.eval()
    base.eval()
    aux.eval()
    with torch.inference_mode():
        outputs={k:[] for k in ['vla','state_only','wrong_text','wrong_image']}
        # Rotate among the other two fruit names. Shuffle image pairs, keep physical state unchanged.
        permutation=test_ids[torch.randperm(len(test_ids),generator=torch.Generator().manual_seed(41))]
        for ix,jx in zip(test_ids.split(a.batch),permutation.split(a.batch)):
            obs=state[ix].to(device)
            tok=features[ix].to(device,dtype=torch.float32)
            cls=label[ix].to(device)
            proposals=dict(vla=model.cached(tok,table[cls],obs),
                           state_only=base((obs-model.state_mean)/model.state_std),
                           wrong_text=model.cached(tok,table[(cls+1)%3],obs),
                           wrong_image=model.cached(features[jx].to(device,dtype=torch.float32),table[cls],obs))
            for k,v in proposals.items():
                outputs[k].append(model.denormalize(v).cpu())
        truth=delta[val]
        m=mask[val]
        predictions={k:torch.cat(v) for k,v in outputs.items()}
        predictions['hold']=torch.zeros_like(truth)
        std=model.action_std.cpu()
        results={k:outcome(pred,truth,m,std,ep[val]) for k,pred in predictions.items()}
        for k,pred in predictions.items():
            results[k]['by_fruit']={fruit:float(((pred-truth).abs()/std).mean(-1)[m & (label[val]==i)[:,None]].mean())
                                     for i,fruit in enumerate(FRUITS)}
        forecast={}
        if latent is not None:
            fut,ok=future_indices(test_ids,ep,a.gap//STRIDE)
            keep=test_ids[ok]
            truth_future=latent[fut[ok]]
            err={}
            for label_mode in ['expert','policy','permuted'] if a.mode in ACTION_CONDITIONED else ['hidden']:
                estimates=[]
                ctrl=target[keep]
                if label_mode=='permuted':
                    ctrl=ctrl.roll(1,0)
                for ix,actions in zip(keep.split(a.batch),ctrl.split(a.batch)):
                    cond=model.condition(features[ix].to(device,dtype=torch.float32),
                                         table[label[ix].to(device)],state[ix].to(device))
                    u=model.head(cond,model.recipe) if label_mode=='policy' else actions.to(device)
                    estimates.append(aux.predict(cond,u).cpu())
                predicted=torch.cat(estimates)
                if a.mode in RESIDUAL:
                    predicted+=latent[keep]
                err[label_mode]=float((predicted-truth_future).abs().mean())
            forecast=dict(future_eval_pairs=len(keep),predictor_z_mae=err,
                          copy_current_z_mae=float((latent[keep]-truth_future).abs().mean()),
                          train_mean_z_mae=float(truth_future.abs().mean()))
            save_atomic(out/'auxiliary.pt',dict(aux=aux.state_dict(),mean=lmean,std=lstd,mode=a.mode,gap=a.gap))
        record=dict(source=COMMIT,training=vars(a),features='frozen Theia-tiny cdiv, cached fp16, restored fp32',
                    joints=JOINTS,text=TEXT,stride=STRIDE,chunk=CHUNK,train_frames=len(train_ids),eval_frames=len(test_ids),
                    train_episodes=int(sum(not e['val'] for e in rows)),eval_episode_ids=[e['episode_index'] for e in rows if e['val']],
                    train_counts=Counter(FRUITS[e['label']] for e in rows if not e['val']),
                    eval_counts=Counter(FRUITS[e['label']] for e in rows if e['val']),
                    delta_mean=model.action_mean.tolist(),delta_std=std.tolist(),results=results,log=logs,
                    forecast=forecast,auxiliary_parameters=sum(p.numel() for p in aux.parameters()),
                    parameters=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in params))
        if device=='cuda':
            record['peak_mib']=torch.cuda.max_memory_allocated()/2**20
        save_atomic(out/'model.pt',dict(state=model.state_dict(),baseline=base.state_dict(),mean=record['delta_mean'],
                                        std=record['delta_std'],commit=COMMIT,joints=JOINTS,text=TEXT))
        np.savez_compressed(out/'heldout.npz',ids=ep[val].numpy(),mask=m.numpy(),states=state[val].numpy(),
                            truth=truth.numpy(),**{k:v.numpy() for k,v in predictions.items()})
        temp=out/'summary.tmp'
        temp.write_text(json.dumps(record,indent=2)+'\n')
        temp.replace(out/'summary.json')
        print({k:round(v['z_mae'],5) for k,v in results.items()},flush=True)


@torch.inference_mode()
def replay(ckpt,episode):
    raw=torch.load(ckpt,map_location='cpu',weights_only=True)
    if raw['commit']!=COMMIT or raw['joints']!=JOINTS or raw['text']!=TEXT:
        raise ValueError('Checkpoint incompatible with this dataset')
    model=RecordedJointPolicy()
    model.load_state_dict(raw['state'],strict=True)
    model.action_mean.copy_(torch.tensor(raw['mean']))
    model.action_std.copy_(torch.tensor(raw['std']))
    model.eval()
    e=metadata()[episode]
    img,state,action=decode(e,first_only=True)
    x=transform(img)
    s=torch.tensor(state[:1])
    z=model(x[:,0],[TEXT[e['label']]],x[:,1],s)
    pred=model.positions(z,s)[0]
    print('Offline example only, dataset-specific units.',e['tasks'][0])
    print('shape',tuple(pred.shape),'first predicted row',pred[0].numpy().round(3))
    print('logged first row',action[0].round(3))
    return pred


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',default='runs/fruit')
    ap.add_argument('--device',default='cpu',choices=['cuda','cpu'])
    ap.add_argument('--threads',type=int,default=6)
    ap.add_argument('--batch',type=int,default=32)
    ap.add_argument('--seed',type=int,default=9)
    ap.add_argument('--steps',type=int,default=3000)
    ap.add_argument('--mode',choices=MODES,default='bc')
    ap.add_argument('--weight',type=float,default=.2)
    ap.add_argument('--gap',type=int,default=8,help='Future visual target gap, in original 30 Hz frames')
    ap.add_argument('--lr',type=float,default=2e-4)
    ap.add_argument('--replay',type=int,choices=range(200),metavar='EPISODE')
    a=ap.parse_args()
    if min(a.steps,a.threads,a.batch)<1 or a.lr<=0 or a.weight<0:
        ap.error('Training arguments should be positive')
    if a.replay is None:
        train(a)
    else:
        replay(Path(a.out)/'model.pt',a.replay)
