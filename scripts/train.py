"""8-query MicroVLA study. Example: python scripts/train.py --out runs/learn --steps 100 --batch 8"""
import argparse
import json
import math
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from microvla.indexed import Examples, Index, MODES
from microvla.train import initialize, projection, batch_loss, policy_dict, save_atomic, load_trained, backward_cached


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True)
    p.add_argument('--mode',choices=MODES,default='atc')
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--accum',type=int,default=1)
    p.add_argument('--cache-slice',type=int,default=0,
                   help='Recompute encoder slices, retaining all in-batch negatives. 0 disables.')
    p.add_argument('--checkpoint-blocks',type=int,default=0,choices=range(13),
                   help='Recompute the first N ViT blocks in backward. Does not change the training batch.')
    p.add_argument('--keep-every',type=int,default=0,help='Keep an extra inference-only snapshot every N updates.')
    p.add_argument('--keep-at',type=int,action='append',default=[],
                   help='Also validate and keep this specific update. May be specified more than once.')
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--vision-lr',type=float,default=1e-5)
    p.add_argument('--warmup',type=int,default=10)
    p.add_argument('--ssl-weight',type=float,default=.2)
    p.add_argument('--temperature',type=float,default=.1)
    p.add_argument('--window',type=int,default=8)
    p.add_argument('--log-every',type=int,default=10)
    p.add_argument('--val-every',type=int,default=100)
    p.add_argument('--val-size',type=int,default=64)
    p.add_argument('--save-every',type=int,default=100)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--split',choices=['train','all'],default='train')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--init',help='Continue training an independent 8-query model; reset optimiser.')
    p.add_argument('--freeze-vision',action='store_true')
    p.add_argument('--stop-at',type=int,help='Stop early after this step; retains full schedule for resuming.')
    p.add_argument('--memorize',type=int,default=0,help='Use a fixed mini set instead of all anchors, for teaching.')
    args = p.parse_args()
    if min(args.batch,args.steps,args.accum,args.log_every,args.val_every,args.val_size,
           args.save_every,args.window) < 1:
        p.error('All counts except warmup and workers must be positive.')
    if not 0<=args.cache_slice<=args.batch or min(args.keep_every,args.warmup,args.memorize,args.workers)<0:
        p.error('Cache slice must fit the batch, and counts cannot be negative.')
    if any(step<1 or step>args.steps for step in args.keep_at):
        p.error('Each --keep-at step must be within the training schedule.')
    if args.stop_at is not None and args.stop_at<1:
        p.error('stop-at must be positive.')
    if args.temperature<=0 or args.ssl_weight<0 or min(args.lr,args.vision_lr)<0:
        p.error('Invalid learning rate, temperature or coefficient.')
    if args.batch<2 and MODES[args.mode][0]!='none':
        p.error('A contrastive loss requires a batch of at least 2.')
    if args.resume and args.init:
        p.error('Choose one of resume and init')
    return args


def keep_snapshot(a,step):
    return step in a.keep_at or (a.keep_every>0 and step%a.keep_every==0)


def run(a):
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=True)
    meta=out/'config.json'
    dev=torch.device(a.device)
    seed=a.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    idx=Index()
    val_seed=1171
    config={k:v for k,v in vars(a).items() if k not in ('resume','stop_at','out','workers','device','keep_every','keep_at','cache_slice','checkpoint_blocks')}
    start=0
    if a.resume:
        prev=torch.load(out/'resume.pt',map_location='cpu',weights_only=True)
        original=prev['training']
        if a.init is None:
            config['init']=original['init']
        if config!=original:
            raise ValueError('Resume with the same hyperparameters.')
        start=prev['step']
        model=load_trained(out/'resume.pt')
    elif meta.exists():
        raise FileExistsError('Select a new --out or pass --resume.')
    else:
        model=load_trained(a.init) if a.init else initialize(idx,a.split)
        meta.write_text(json.dumps(config, indent=2)+'\n')
    if model.recipe.variant!='paper':
        raise ValueError('The training script expects the 8-query variant')
    model=model.to(dev)
    model.vision.vit.checkpoint_blocks=a.checkpoint_blocks
    if a.freeze_vision:
        model.vision.requires_grad_(False)
    aux=projection(model.cond_dim).to(dev)
    with torch.no_grad():
        table=model.embed(idx.labels).detach()
    core=[p for k,p in model.named_parameters() if not k.startswith("vision.") and p.requires_grad]
    if MODES[a.mode][0]!='none':
        core+=list(aux.parameters())
    groups=[dict(params=core,lr=a.lr)]
    rates=[a.lr]
    if not a.freeze_vision:
        groups.append(dict(params=model.vision.parameters(),lr=a.vision_lr))
        rates.append(a.vision_lr)
    optim=torch.optim.AdamW(groups,weight_decay=.01, fused=dev.type=='cuda')
    params=[p for g in groups for p in g['params']]
    if a.resume:
        aux.load_state_dict(prev['aux'])
        optim.load_state_dict(prev['optim'])
        del prev
    limit=min(a.steps,a.stop_at) if a.stop_at else a.steps
    if limit<=start:
        print(f'No remaining updates at step {start}.')
        return
    effective=a.batch*a.accum
    anchors=None
    if a.memorize:
        anchors=np.random.default_rng(seed).choice(idx.select(a.split),a.memorize,replace=False)
    train=Examples(idx,(limit-start)*effective,mode=a.mode,split=a.split,seed=seed,window=a.window,
                   start=start*effective,anchors=anchors)
    val=Examples(idx,a.val_size,mode='bc',split='val' if a.split=='train' else 'all',
                 seed=val_seed,anchors=anchors)
    iterator=iter(DataLoader(train,batch_size=a.batch,num_workers=a.workers,pin_memory=dev.type=='cuda',
                             **({'prefetch_factor':2} if a.workers else {})))
    loader=DataLoader(val,batch_size=min(a.batch,32),num_workers=0)
    valname='memorized_l1' if a.memorize else ('val_l1' if a.split=='train' else 'in_sample_l1')
    def log(data):
        line=json.dumps(data,ensure_ascii=False)
        print(line,flush=True)
        with (out/'metrics.jsonl').open('a') as f:
            f.write(line+'\n')
    @torch.no_grad()
    def validate():
        model.eval()
        total,den=0.,0
        for b in loader:
            loss,_=batch_loss(model,aux,b,table,dev)
            count=b['mask'].sum().item()
            total+=loss.item()*count
            den+=count
        model.train()
        return total/den
    def save(step):
        obj=policy_dict(model,step,config)
        save_atomic(out/'model.pt',obj)
        if keep_snapshot(a,step):
            save_atomic(out/f'step_{step:06}.pt',obj)
        obj.update(aux=aux.state_dict(),optim=optim.state_dict())
        save_atomic(out/'resume.pt',obj)
    if start==0:
        log({'step':0,valname:validate(),'device':str(dev),'total_parameters':sum(p.numel() for p in model.parameters()),
             'effective_batch':effective,'contrastive_batch':a.batch if MODES[a.mode][0]!='none' else 0})
    model.train()
    log(dict(start_step=start,stop_step=limit,cache_slice=a.cache_slice,workers=a.workers,
             checkpoint_blocks=a.checkpoint_blocks))
    begin=time.monotonic()
    losses=[]
    for step in range(start+1,limit+1):
        scale=step/max(1,a.warmup) if step<=a.warmup else 0.1+0.9*(
            1+math.cos(math.pi*(step-a.warmup)/max(1,a.steps-a.warmup)))/2
        for g,base in zip(optim.param_groups,rates):
            g['lr']=base*scale
        optim.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            b=next(iterator)
            if a.cache_slice:
                action,ssl=backward_cached(model,aux,b,table,dev,a.temperature,a.ssl_weight,a.accum,a.cache_slice)
            else:
                action,ssl=batch_loss(model,aux,b,table,dev,a.temperature)
                loss=(action+a.ssl_weight*ssl)/a.accum
                loss.backward()
            losses.append(torch.stack([action.detach(),ssl.detach()]))
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optim.step()
        validate_now=step%a.val_every==0 or step==limit or step in a.keep_at
        if step==start+1 or step%a.log_every==0 or validate_now:
            action,ssl=torch.stack(losses).mean(0).tolist()
            losses.clear()
            elapsed=time.monotonic()-begin
            metrics={'step':step,'train_l1':action,'info_nce':ssl,'grad_norm':float(norm),'lr':rates[0]*scale,
                     'elapsed':elapsed,'anchors_per_second':(step-start)*effective/elapsed}
            if dev.type=='cuda':
                metrics['peak_mib']=torch.cuda.max_memory_allocated()/2**20
            if validate_now:
                metrics[valname]=validate()
            log(metrics)
        if step%a.save_every==0 or step==limit or keep_snapshot(a,step):
            save(step)
    if limit==a.steps:
        log(dict(complete=True,step=limit,wall_training_seconds=time.monotonic()-begin))


if __name__=='__main__':
    run(parse_args())

