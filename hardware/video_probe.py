"""Frozen V-JEPA 2.1 / Theia transfer probes on real, recorded SO-101 data.

See references/video-plan.md. No actuator, serial link or motor frame conversion.
The optional auxiliary student head is discarded before evaluation.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from hardware.fruit_data import (FRUITS, STRIDE, CHUNK, COMMIT, JOINTS, cache_path,
                                 demo, metadata, offsets)
from hardware.fruit_train import outcome
from hardware.video_encoder import CACHE, MODES as VIDEO, PLAN, history, path, protocol, verify
from microvla.data import ROOT
from microvla.predictive import spatial_target
from microvla.train import masked_l1
from scripts.prepare_sources import digest

STUDENTS=('distill','shuffle')
MODES=('blind','theia','history',*VIDEO,*STUDENTS)
SEEDS=(7,19,53)
D=1536
OUT=ROOT/'runs/video_probe'
BUDGET_PLAN=ROOT/'references/video-budget-plan.md'
BUDGETS={16:(11,2,3),40:(27,6,7),160:(108,24,28)}


def training_ids(rows,budget=160):
    """Return a nested, class-stratified set of entire training episodes."""
    if budget not in BUDGETS:
        raise ValueError('Budget must be 16, 40 or 160 episodes')
    rng=np.random.default_rng(20261224)
    selected=[]
    for label,count in enumerate(BUDGETS[budget]):
        eligible=[e['episode_index'] for e in rows if not e['val'] and e['label']==label]
        assert len(eligible)==BUDGETS[160][label]
        selected.extend(rng.permutation(eligible)[:count].tolist())
    assert len(set(selected))==budget
    return sorted(selected)


def signature(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def model_id(model):
    return hashlib.sha256(''.join(signature(x) for x in model.state_dict().values()).encode()).hexdigest()


def normalize(x,training):
    """Never estimate distributional parameters on a validation episode."""
    selected=x[training]
    if not len(selected) or not torch.isfinite(x).all():
        raise ValueError('Expected nonempty training observations and finite data')
    mu=selected.mean(0)
    sd=selected.std(0,unbiased=False).clamp_min(1.e-5)
    return (x-mu)/sd,mu,sd


def theia_views(tokens):
    """Global per frame for history. Per-camera quadrants for the current frame."""
    current=spatial_target(tokens)
    global_mean=tokens[:,:,1:].float().mean(2)
    indices=history(torch.arange(len(tokens)),'clip224')
    past=global_mean[indices].transpose(1,2).reshape(len(tokens),D)
    return current,past


def source_mode(mode):
    return 'theia' if mode in STUDENTS else mode


def data(modes,root=CACHE,encoder_device='cpu',budget=160):
    rows=metadata()
    required={source_mode(m) for m in modes}
    if set(modes)&set(STUDENTS):
        required.add('clip224')
    clips={}
    for mode in sorted(required&set(VIDEO)):
        spec=protocol(mode,encoder_device)
        log=json.loads((root/mode/'manifest.json').read_text())
        assert log['spec']==json.loads(spec) and len(log['records'])==200 and log['anchors']==9923
        clips[mode]=spec,log['records']
    parts={key:[] for key in ('states','delta','mask','val','labels','ep',*sorted(required))}
    for e in rows:
        i=e['episode_index']
        s,y,mask=offsets(*demo(e))
        item=dict(states=torch.from_numpy(s),delta=torch.from_numpy(y),mask=torch.from_numpy(mask),
                  val=torch.full((len(s),),e['val'],dtype=torch.bool),
                  labels=torch.full((len(s),),e['label'],dtype=torch.long),
                  ep=torch.full((len(s),),i,dtype=torch.long))
        if required&{'theia','history'}:
            with np.load(cache_path(e),allow_pickle=False) as z:
                assert z['commit'].item()==COMMIT and int(z['stride'])==STRIDE
                for k,ref in [('frame_state',s),('offsets',y),('mask',mask)]:
                    np.testing.assert_array_equal(z[k],ref)
                current,past=theia_views(torch.from_numpy(z['features']))
            item.update(theia=current,history=past)
        if 'blind' in required:
            item['blind']=torch.zeros(len(s),D)
        for mode,(spec,records) in clips.items():
            p=path(root,mode,e)
            assert verify(p,e,spec)==records[i]
            with np.load(p,allow_pickle=False) as z:
                item[mode]=torch.from_numpy(z['pooled']).reshape(len(s),D)
        for k,values in parts.items():
            values.append(item[k])
    group={k:torch.cat(v) for k,v in parts.items()}
    v=group['val']
    assert (len(v),int(v.sum()),len(torch.unique(group['ep'][v])))==(9923,2463,40)
    selected=training_ids(rows,budget)
    train=torch.isin(group['ep'],torch.tensor(selected))
    assert not (train & v).any()
    assert int(train.sum())==sum(len(range(0,rows[i]['length'],STRIDE)) for i in selected)
    if budget==160:
        assert torch.equal(train,~v)
    group.update(train=train,episodes=selected)
    stats={}
    signatures={}
    for k in sorted(required|{'states','delta'}):
        x=group[k]
        signatures[k]=signature(x)
        valid=group['mask']&train[:,None] if k=='delta' else train
        group[k+'_z'],mu,sd=normalize(x,valid)
        stats[k]=(mu,sd)
        if k not in ('delta','states'):
            del group[k]
    group.update(stats=stats,signatures=signatures)
    return group


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(D+9,256),nn.GELU(),nn.Linear(256,256),nn.GELU())
        self.readout=nn.Linear(256,96)

    def forward(self,z,s,t):
        code=F.one_hot(t,3).to(s.dtype)
        h=self.layers(torch.cat((z,s,code),dim=1))
        return self.readout(h).reshape(len(h),CHUNK,6),h


def create(seed,mode):
    torch.manual_seed(seed)
    head=Head()
    aux=nn.Linear(256,D) if mode in STUDENTS else None
    return head,aux


def draws(ids,seed,steps,batch):
    gen=torch.Generator().manual_seed(seed)
    return ids[torch.randint(len(ids),(steps,batch),generator=gen)]


def validation_images(test):
    return test[torch.randperm(len(test),generator=torch.Generator().manual_seed(41))]


def run(d,mode,seed,out,threads,steps=3000,batch=32,device='cpu'):
    key=source_mode(mode)
    val=d['val']
    train,test=torch.where(d['train'])[0],torch.where(val)[0]
    head,aux=create(seed,mode)
    take=draws(train,seed,steps,batch)
    assert d['train'][take].all() and not val[take].any()
    kept=['states','delta',key]+(['clip224'] if aux is not None else [])
    config=dict(seed=seed,mode=mode,device=device,threads=threads,batch=batch,steps=steps,
                lr=.001,min_lr=.0001,weight_decay=.01,clip=1.,aux_weight=.2 if aux is not None else 0.,
                head=model_id(head),auxiliary=model_id(aux) if aux is not None else None,draws=signature(take),
                features={k:d['signatures'][k] for k in kept},dataset=COMMIT,joints=JOINTS,stride=STRIDE,
                chunk=CHUNK,plan=digest(PLAN),source=digest(Path(__file__)),torch=str(torch.__version__),
                budget_plan=digest(BUDGET_PLAN),episodes=d['episodes'])
    out.mkdir(exist_ok=True,parents=True)
    if (out/'summary.json').exists():
        saved=json.loads((out/'summary.json').read_text())
        if config!=saved['config'] or any(digest(out/f)!=v for f,v in saved['artifacts'].items()):
            raise RuntimeError(f'Conflicting earlier files at {out}. Choose another output directory.')
        print('Verified earlier output',mode,seed,flush=True)
        return
    print('Training',mode,seed,device,flush=True)
    head=head.to(device)
    params=list(head.parameters())
    if aux is not None:
        params+=list(aux.to(device).parameters())
    opt=torch.optim.AdamW(params,lr=.001,weight_decay=.01)
    z,s,labels,target,mask=[d[k].to(device) for k in [key+'_z','states_z','labels','delta_z','mask']]
    teacher=d['clip224_z'].to(device) if aux is not None else None
    take=take.to(device)
    if device=='cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    tic=time.monotonic()
    logs=[]
    for i,ix in enumerate(take):
        lr=.0001+.00045*(1.+math.cos(math.pi*i/max(steps-1,1)))
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        pred,h=head(z[ix],s[ix],labels[ix])
        primary=masked_l1(pred,target[ix],mask[ix])
        extra=primary.new_zeros(())
        if aux is not None:
            goals=teacher[ix]
            if mode=='shuffle':
                goals=goals.roll(1,0)
            extra=F.l1_loss(aux(h),goals)
        (primary+config['aux_weight']*extra).backward()
        nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        if i==0 or (i+1)%250==0 or i+1==steps:
            logs.append(dict(step=i+1,loss=float(primary.detach()),aux=float(extra.detach()),lr=lr,
                             elapsed=time.monotonic()-tic))
    peak=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None
    config_size=sum(p.numel() for p in head.parameters())
    num_aux=sum(p.numel() for p in aux.parameters()) if aux is not None else 0
    # No training-only features/predictor in the saved inference package.
    head=head.cpu().eval()
    package=dict(head=head.state_dict(),stats={k:d['stats'][k] for k in ('states','delta',key)},
                 mode=key,seed=seed,steps=steps)
    temp=out/'model.pt.tmp'
    torch.save(package,temp)
    temp.replace(out/'model.pt')
    chk=torch.load(out/'model.pt',weights_only=True,map_location='cpu')
    checked=Head().eval()
    checked.load_state_dict(chk['head'],strict=True)
    pred={}
    scores={}
    with torch.inference_mode():
        mu,sd=chk['stats']['delta']
        images=d[key+'_z']
        wrong=validation_images(test)
        choices=dict(correct=(test,0),wrong_text=(test,1),wrong_image=(wrong,0))
        for name,(source,rotate) in choices.items():
            y=checked(images[source],d['states_z'][test],(d['labels'][test]+rotate)%3)[0]*sd+mu
            assert torch.isfinite(y).all()
            pred[name]=y.numpy()
            scores[name]=outcome(y,d['delta'][test],d['mask'][test],sd,d['ep'][test])
    np.savez(out/'heldout.npz',ids=d['ep'][test].numpy(),states=d['states'][test].numpy(),
             labels=d['labels'][test].numpy(),mask=d['mask'][test].numpy(),
             truth=d['delta'][test].numpy(),permutation=wrong.numpy(),**pred)
    record=dict(config=config,head_parameters=config_size,aux_parameters=num_aux,
                train=len(train),valid=len(test),valid_steps=int(d['mask'][test].sum()),
                delta_mean=mu.tolist(),delta_std=sd.tolist(),scores=scores,logs=logs,peak_gpu_mib=peak,
                artifacts={f:digest(out/f) for f in ('model.pt','heldout.npz')})
    tmp=out/'summary.tmp'
    tmp.write_text(json.dumps(record,allow_nan=False,indent=2)+'\n')
    tmp.replace(out/'summary.json')
    print(mode,seed,'z-MAE',round(scores['correct']['z_mae'],6),
          'elapsed',round(logs[-1]['elapsed'],2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--cache',type=Path,default=CACHE)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--encoder-device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--steps',type=int,default=3000)
    parser.add_argument('--budget',type=int,choices=tuple(BUDGETS),default=160)
    parser.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    parser.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    a=parser.parse_args()
    if a.threads<1 or a.steps<1 or (a.steps!=3000 or a.budget!=160 or a.device!='cpu') and a.out==OUT:
        parser.error('Use positive counts and a separate --out for other budgets or devices')
    assert digest(PLAN)==PLAN.with_suffix('.sha256').read_text().split()[0]
    assert digest(BUDGET_PLAN)==BUDGET_PLAN.with_suffix('.sha256').read_text().split()[0]
    torch.set_num_threads(a.threads)
    obs=data(a.modes,a.cache,a.encoder_device,a.budget)
    for seed in a.seeds:
        for mode in a.modes:
            run(obs,mode,seed,a.out/f's{seed}'/mode,a.threads,steps=a.steps,device=a.device)
