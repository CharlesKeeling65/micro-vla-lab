"""Evaluate whether actions distinguish their actual simulated outcomes.
All branches in a case start from the same observed context. No physical control.
"""
from pathlib import Path
import argparse
from collections import Counter
import json
import csv
import numpy as np
import torch
from microvla.indexed import Index
from microvla.data import ROOT,resize,transform
from microvla.predictive import Auxiliary,spatial_target,RESIDUAL,ACTION_CONDITIONED
from microvla.train import initialize,load_trained
from scripts.branches import LABELS,CASES,name,check
from scripts.libero_cache import load_cache,digest
from scripts.frozen_report import SEEDS,SUITES,training,sample_ids

MODES=('jepa','jepa_ac','jepa_res','jepa_ac_res')
VIEWS=('both','agent','wrist')
K=4


def metrics(cost):
    """Distance axes are [..., predicted action, observed endpoint].
    For each known endpoint, identify the best action. Split exact numerical ties.
    """
    cost=np.asarray(cost,dtype=np.float64)
    if cost.shape[-2:]!=(K,K) or not np.isfinite(cost).all():
        raise ValueError('Expected 4x4 finite costs')
    right=cost.diagonal(axis1=-2,axis2=-1)
    wrong=(cost.sum(-2)-right)/(K-1)
    best=np.isclose(cost,cost.min(-2,keepdims=True),atol=1.e-7,rtol=0.)
    mass=best/best.sum(-2,keepdims=True)
    return dict(credit=mass.diagonal(axis1=-2,axis2=-1),correct=right,
                mismatch=wrong,gap=wrong-right,assigned=mass)


def resample(x,eligible):
    """Resample training seeds and tasks within suites, retaining all paired branches."""
    values=np.asarray(x,float)
    if values.shape[1]!=int(eligible.sum()):
        raise ValueError('Bad case count')
    grid=np.zeros((len(values),len(CASES)))
    grid[:,eligible]=values
    total=grid.reshape(len(values),40,4).sum(-1)
    count=eligible.reshape(40,4).sum(-1)
    seeds,tasks=sample_ids(len(values),4,10)
    num=total[seeds[:,:,None],tasks[:,None,:]].sum((1,2))
    den=count[tasks].sum(-1)*len(values)
    return np.quantile(num[den>0]/den[den>0],[.025,.975]).tolist()


def summarize(cost,eligible,full):
    measure=metrics(cost)
    out={}
    for k in ('credit','correct','mismatch','gap'):
        a=measure[k]  # [seed, case, endpoint]
        item=dict(mean=float(a.mean()),each=a.mean((1,2)).tolist(),
                  by_target=dict(zip(LABELS[:K],a.mean((0,1)).tolist())))
        if full:
            item['descriptive95']=resample(a.mean(-1),eligible)
            item['by_suite']={}
            for s in SUITES:
                ids=[c[0]==s for c,use in zip(CASES,eligible) if use]
                if any(ids):
                    item['by_suite'][s]=float(a[:,ids,:].mean())
        out[k]=item
    out['assignment_rows_pred_cols_outcome']=measure['assigned'].mean((0,1)).tolist()
    out['cost_rows_pred_cols_outcome']=cost.mean((0,1)).tolist()
    return out


def encode(m,frames):
    x=transform(np.array([[resize(img,interp='pil') for img in frame] for frame in frames]))
    return m.images(x[:,0],x[:,1]).half().float()


def feature_stats(index):
    ids,_tokens,pooled,card=load_cache(index)
    train=np.array([e['split']=='train' for e in index.episodes])[index.episode[ids]]
    assert train.sum()==63969 and digest(ROOT/'data/libero-features/pooled.npy')==card['sha256']['pooled.npy']
    x=torch.from_numpy(pooled[train])
    return x.mean(0),x.std(0,unbiased=False).clamp_min(1.e-4)


def prepare(folder,cases,index,m):
    meta=json.loads((folder/'protocol.json').read_text())
    assert meta['labels']==list(LABELS) and meta['branch_length']==8 and meta['prefix_length']==16
    assert meta['plan']==digest(ROOT/'references/branch-plan.md')
    assert meta['source']==digest(ROOT/'scripts/branches.py')
    logs=[]
    entries=[]
    mean,std=feature_stats(index)
    for i,key in enumerate(cases):
        p=folder/name(key)
        with np.load(p,allow_pickle=False) as z:
            assert (z['suite'].item(),z['task'].item(),z['episode'].item())==key
            excludes,repeat=check(z)
            text=z['text'].item()
            assert text in index.labels
            details=dict(suite=key[0],task=key[1],episode=key[2],language=text,include=not excludes,
                         excluded=' '.join(excludes),repeat_equal=repeat,sha256=digest(p))
            logs.append(details)
            if excludes:
                continue
            rgb=z['rgb'][0]
            results=z['end_rgb']
            features=encode(m,np.concatenate((rgb[None],results)))
            latent=(spatial_target(features)-mean)/std
            # First is the common start, then four branch endpoints and one repeat.
            actions=torch.from_numpy(z['actions'][:K].astype('float32'))
            entries.append((features[0],torch.from_numpy(z['state'][0]),text,actions,
                            latent[0],latent[1:5],latent[5]))
        if i%20==19:
            print('Verified and encoded',i+1,'of',len(cases),flush=True)
    if not entries:
        raise RuntimeError('No matched branch states. Inspect the reset protocol.')
    fields=list(zip(*entries))
    data=[torch.stack(x) if i!=2 else list(x) for i,x in enumerate(fields)]
    return logs,data


def predict(folder,mode,seed,inputs,vision):
    directory=folder/f's{seed}'/mode
    item=training(directory,seed,mode)
    policy=load_trained(directory/'model.pt')
    raw=torch.load(directory/'resume.pt',map_location='cpu',weights_only=True,mmap=True)
    assert raw['training']==item['training'] and raw['step']==12000
    assert all(torch.equal(raw['model'][k],v) for k,v in policy.state_dict().items())
    assert all(torch.equal(policy.vision.state_dict()[k],v) for k,v in vision.state_dict().items())
    aux=Auxiliary(mode,action_dim=7,gap=8)
    aux.load_state_dict(raw['aux'],strict=True)
    aux.eval()
    # No target or endpoint is passed into either network.
    tokens,state,text,ctrl,current=inputs
    cond=policy.features(tokens,policy.embed(text),state)
    u=policy.normalize(ctrl)
    if mode in ACTION_CONDITIONED:
        x=cond[:,None,:].expand(-1,K,-1).reshape(len(ctrl)*K,-1)
        pred=aux.predict(x,u.reshape(len(ctrl)*K,8,7)).reshape(len(ctrl),K,-1)
    else:
        pred=aux.predict(cond,u[:,0])[:,None,:].expand(-1,K,-1)
    if mode in RESIDUAL:
        pred=pred+current[:,None,:]
    return pred


def distance(pred,target):
    # No averaging across candidate choices. Each arm has its own correct endpoint.
    per_cam=(pred[:,:,None,:]-target[:,None,:,:]).abs().reshape(len(pred),K,K,2,-1).mean(-1)
    return torch.stack([per_cam.mean(-1),per_cam[...,0],per_cam[...,1]],1).numpy()


def write_csv(path,records):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    full=not args.pilot
    if args.pilot and args.out.name=='branches':
        raise ValueError('Use --out runs/analysis/branches_pilot when checking a subset')
    cases=CASES if full else CASES[:args.pilot]
    seeds=SEEDS if full else SEEDS[:1]
    idx=Index()
    encoder=initialize(idx,'train').eval()
    logs,data=prepare(args.source,cases,idx,encoder)
    current,target,repeat=data[4:]
    eligible=np.array([v['include'] for v in logs],dtype=bool)
    active=[v for v in logs if v['include']]
    keys=[name(key) for key,ok in zip(cases,eligible) if ok]
    repeat_mae=(target[:,0]-repeat).abs().mean(-1)
    tensors={}
    tensors['copy']=distance(current[:,None,:].expand(-1,K,-1),target)[None,...]
    for mode in MODES:
        tensors[mode]=np.stack([distance(predict(args.train_root,mode,seed,data[:5],encoder.vision),target)
                                for seed in seeds])
    groups={}
    rows=[]
    for mode,cost in tensors.items():
        if mode not in ACTION_CONDITIONED:
            np.testing.assert_allclose(metrics(cost)['credit'],.25,atol=1.e-12)
        groups[mode]={v:summarize(cost[:,:,j],eligible,full) for j,v in enumerate(VIEWS)}
        details=groups[mode]['both']
        print(mode,'retrieval',round(details['credit']['mean'],4),'right',round(details['correct']['mean'],5),
              'wrong minus right',round(details['gap']['mean'],5),flush=True)
        scores=metrics(cost[:,:,0])
        for j,seed in enumerate([None] if mode=='copy' else seeds):
            for i,rec in enumerate(active):
                for b,label in enumerate(LABELS[:K]):
                    rows.append(dict(mode=mode,seed=seed,suite=rec['suite'],task=rec['task'],
                        episode=rec['episode'],endpoint=label,credit=scores['credit'][j,i,b],
                        correct=scores['correct'][j,i,b],wrong_mean=scores['mismatch'][j,i,b],
                        **{n:float(cost[j,i,0,l,b]) for l,n in enumerate(LABELS[:K])}))
    report=dict(pilot=args.pilot,plan=digest(ROOT/'references/branch-plan.md'),source=str(args.source),
                train_root=str(args.train_root),seeds=seeds,cases=len(logs),included=int(eligible.sum()),
                excluded=sum(not x['include'] for x in logs),exclusions=Counter(v['excluded'] for v in logs if not v['include']),
                comparable_targets=int(eligible.sum()*K),same_repeat=sum(v['repeat_equal'] for v in active),
                repeat_mae=float(repeat_mae.mean()),repeat_max_mae=float(repeat_mae.max()),
                candidate_order=LABELS[:K],axis_order=['seed','included_context','view','predicted_action','endpoint'],
                views=VIEWS,groups=groups)
    out=args.out
    out.parent.mkdir(exist_ok=True,parents=True)
    write_csv(out.with_suffix('.csv'),rows)
    write_csv(out.parent/(out.name+'_contexts.csv'),logs)
    np.savez_compressed(out.with_suffix('.npz'),case_keys=np.array(keys),**tensors)
    out.with_suffix('.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--threads',type=int,default=5)
    p.add_argument('--source',type=Path,default=Path('runs/branches'))
    p.add_argument('--train-root',type=Path,default=Path('runs/frozen'))
    p.add_argument('--pilot',type=int,default=0,help='Check first N cases and seed 7 only.')
    p.add_argument('--out',type=Path,default=Path('runs/analysis/branches'))
    args=p.parse_args()
    if not 0<=args.pilot<=len(CASES):
        p.error('Invalid count')
    run(args)
