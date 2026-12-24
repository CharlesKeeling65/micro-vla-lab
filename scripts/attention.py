"""What does a query read? Compare attention weights with two separate interventions.

Uses only recorded frames and a trained eight-query policy. No simulation or
robot action is sent. The analysis plan is in references/attention-plan.md.
"""
import argparse
from dataclasses import asdict
import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import rankdata
import torch
from torch.nn import functional as F

from microvla.data import ROOT,resize,transform
from microvla.model import weighted_norm
from microvla.train import load_trained
from microvla.edge import preprocess
from scripts.prepare_sources import digest
from scripts.summarize import SUITES

PLAN=ROOT/'references/attention-plan.md'
DEFAULT_MODEL=ROOT/'runs/atc_b128/step_010000.pt'
OUT=ROOT/'runs/attention'
STAGES=('pool','last')
INTERVENTIONS=('pixels','token')
SLICE={'both':slice(None),'scene':slice(0,196),'wrist':slice(196,None)}


def frames():
    for name in [f'{s}_{k:02}_00' for s in SUITES for k in range(10)]:
        yield name,ROOT/f'runs/big/{name}.npz',0
    for plan in range(5):
        yield f'lesson_{plan}',ROOT/'runs/pilot/spatial_00_00.npz',plan


def read(p,index):
    with np.load(p,allow_pickle=False) as z:
        pair=z['rgb_at_replans'][index]
        s=z['states'][index*16]
        text=z['text'].item()
    rgb=np.stack([resize(pair[0],crop=.9,interp='pil'),resize(pair[1],interp='pil')])
    x=transform(rgb[None])
    a,w,state=preprocess(pair,s)
    np.testing.assert_array_equal(x[0,0].numpy(),a[0])
    np.testing.assert_array_equal(x[0,1].numpy(),w[0])
    return rgb,x,torch.from_numpy(state),text


def grid_mask(which):
    """True on exactly one 16x16 patch per batch item, left-to-right, top-to-bottom."""
    return F.one_hot(which,196).reshape(len(which),1,14,14).bool().repeat_interleave(16,2).repeat_interleave(16,3)


def read_weights(m,tokens,emb,state):
    # Rebuild the pooling equation independently and compare it with the tensor
    # that actually reaches refine_blocks[0]. Preserve the model's fast path.
    r=m.recipe
    f=m.fusion
    assert r.pool_heads==1 and r.stream_before and r.cls and r.pool_res=='none'
    assert f.queries==8 and f.width==192
    p=f.attn.pool
    u=p.latents*(p.gamma_proj(emb).view(1,8,192)+r.q_plus)+p.beta_proj(emb).view(1,8,192)
    q=weighted_norm(u,p.q_norm,r.norm)
    gamma=f.film.gamma_proj(emb)+r.film_plus
    beta=f.film.beta_proj(emb)
    mem=(tokens+m.stream_embed[None,:,None,:]).reshape(1,394,192)
    x=mem*gamma[:,None]+beta[:,None]
    alpha=((q*r.pool_scale)@x.transpose(1,2)/(192**.5)).softmax(-1)
    explicit=alpha@x
    snapshot={}
    def capture_pool(module,args):
        snapshot['pool']=args[0].detach().clone()
    def capture_last(module,args,result):
        snapshot['args']=tuple(a.detach().clone() for a in args)
        snapshot['last']=result[0].detach().clone()
    last=f.attn.refine_blocks[-1].cross_attn
    h1=f.attn.refine_blocks[0].register_forward_pre_hook(capture_pool)
    h2=last.register_forward_hook(capture_last)
    try:
        cond=m.features(tokens,emb,state)
    finally:
        h1.remove()
        h2.remove()
    check,heads=last(*snapshot['args'],need_weights=True,average_attn_weights=False)
    assert heads.shape==(1,4,8,394)
    err=[]
    for manual,actual in [(explicit,snapshot['pool']),(check,snapshot['last'])]:
        err.append(float((manual-actual).abs().max()))
        torch.testing.assert_close(manual,actual,rtol=1.e-4,atol=2.e-5)
    result=torch.stack([alpha[0],heads.mean(1)[0]]).reshape(2,8,2,197)
    torch.testing.assert_close(result.sum((2,3)),torch.ones(2,8),atol=1e-6,rtol=1e-6)
    return result,m.head(cond,r),np.array(err),dict(emb=emb[0],gamma=gamma[0],beta=beta[0],
             q=q[0],pool_vectors=explicit[0],cond=cond[0],tokens=tokens[0],last_heads=heads[0])


def intervene(m,inp,tokens,emb,state,batch):
    all_predictions=[]
    sanity=[]
    def policy(views):
        c=m.features(views,emb.expand(len(views),-1),state.expand(len(views),-1))
        return m.head(c,m.recipe)
    for cam in range(2):
        first=[]
        second=[]
        for indices in torch.arange(196).split(batch):
            n=len(indices)
            fixed=tokens.expand(n,-1,-1,-1).contiguous().clone()
            rgb=inp[:,cam].expand(n,-1,-1,-1)
            missing=grid_mask(indices)
            obscured=torch.where(missing,0.,rgb)
            masked=m.vision.vit(obscured)
            if not int(indices[0]):
                # Compare the single-camera reuse with recomputing both cameras.
                both=inp.clone()
                both[:,cam]=obscured[0]
                reference=m(both[:,0],emb,both[:,1],state)
                repeated=policy(fixed)
                sanity.append((repeated[0]-policy(tokens)[0]).abs().max().item())
            edited=fixed.clone()
            edited[:,cam]=masked
            z=policy(edited)
            if not int(indices[0]):
                torch.testing.assert_close(z[:1],reference,rtol=1.e-4,atol=2.e-5)
                sanity.append((z[:1]-reference).abs().max().item())
            first.append(z)
            # A post-encoder token is distinct from that pixel region.
            fixed[torch.arange(n),cam,1+indices]=0.
            second.append(policy(fixed))
        all_predictions.append(torch.stack((torch.cat(first),torch.cat(second))))
    return torch.stack(all_predictions,dim=1),np.array(sanity)


def config(a):
    step=torch.load(a.model,map_location='cpu',weights_only=True)['step']
    return dict(model=digest(a.model),step=step,plan=digest(PLAN),implementation=digest(Path(__file__)),
                tokenizer=digest(ROOT/'weights/potion/tokenizer.json'),potion=digest(ROOT/'weights/potion/model.safetensors'),
                torch=str(torch.__version__),batch=a.batch,threads=a.threads)


@torch.inference_mode()
def extract(a):
    torch.set_num_threads(a.threads)
    assert digest(PLAN)==PLAN.with_suffix('.sha256').read_text().split()[0]
    a.out.mkdir(parents=True,exist_ok=True)
    spec=config(a)
    if a.out==OUT and a.model!=DEFAULT_MODEL:
        raise ValueError('Choose another output directory for other checkpoints')
    model=load_trained(a.model)
    card=a.out/'card.json'
    spec['recipe']=asdict(model.recipe)
    if card.exists():
        assert spec==json.loads(card.read_text())
    else:
        card.write_text(json.dumps(spec,indent=2)+'\n')
    for name,p,index in list(frames())[a.start:a.end]:
        out=a.out/f'{name}.npz'
        if out.exists():
            with np.load(out,allow_pickle=False) as z:
                assert z['source'].item()==digest(p) and z['card'].item()==digest(card)
            continue
        tic=time.monotonic()
        rgb,x,state,text=read(p,index)
        emb=model.embed([text])
        tokens=model.images(x[:,0],x[:,1])
        w,z,diff,extras=read_weights(model,tokens,emb,state)
        direct=model(x[:,0],[text],x[:,1],state)
        torch.testing.assert_close(z,direct)
        outputs,err=intervene(model,x,tokens,emb,state,a.batch)
        assert torch.isfinite(outputs).all()
        tmp=out.with_suffix('.pending.npz')
        np.savez_compressed(tmp,source=digest(p),card=digest(card),query_index=index,
                  rgb=rgb,text=text,state=state[0].numpy(),weights=w.numpy(),z=z[0].numpy(),
                  masked=outputs.numpy(),attention_max_abs=diff,reuse_max_abs=err,
                  mean=model.action_mean.numpy(),sd=model.action_std.numpy(),
                  **{k:v.numpy() for k,v in extras.items()})
        tmp.replace(out)
        print(name,round(time.monotonic()-tic,1),'s',np.max(diff),np.max(err),flush=True)


def indices(a,b):
    a,b=np.asarray(a),np.asarray(b)
    if a.ndim!=1 or b.shape!=a.shape or len(a)<10 or not np.isfinite([a,b]).all():
        raise ValueError('Require at least ten matching finite scores')
    def top10(x):
        return set(np.argsort(-x,kind='stable')[:10])
    rho=float(np.corrcoef(rankdata(a),rankdata(b))[0,1])
    if not np.isfinite(rho):
        raise ValueError('Constant rank vector')
    return rho,len(top10(a)&top10(b))


def effects(z):
    diff=z['masked']-z['z'][None,None,None]
    v=np.abs(diff).mean((-2,-1))
    grip=z['masked'][...,6]*z['sd'][6]+z['mean'][6]
    true=z['z'][:,6]*z['sd'][6]+z['mean'][6]
    flips=np.count_nonzero((grip>=0)!=(true>=0),axis=-1)
    return v,flips


def evaluate(a):
    torch.set_num_threads(a.threads)
    card=a.out/'card.json'
    spec=json.loads(card.read_text())
    check=config(a)
    assert all(spec[k]==v for k,v in check.items())
    rec=[]
    layers=[]
    manifests={}
    for name,p,index in frames():
        fn=a.out/f'{name}.npz'
        manifests[name]=digest(fn)
        with np.load(fn,allow_pickle=False) as z:
            assert z['source'].item()==digest(p) and z['card'].item()==digest(card)
            assert int(z['query_index'])==index
            rgb,x,state,text=read(p,index)
            np.testing.assert_array_equal(rgb,z['rgb'])
            np.testing.assert_array_equal(state[0].numpy(),z['state'])
            assert z['text'].item()==text
            assert z['masked'].shape==(2,2,196,16,7)
            w=z['weights']
            assert w.shape==(2,8,2,197) and np.all(w>=0)
            np.testing.assert_allclose(w.sum((2,3)),1.,atol=1.e-6)
            assert np.max(z['reuse_max_abs'])<1.e-4 and np.max(z['attention_max_abs'])<1.e-4
            np.testing.assert_allclose(w[1].reshape(8,-1),z['last_heads'].mean(0),atol=1.e-6)
            # Numerical reconstruction of first attention in an independent library.
            memory=z['tokens']+load_stream(a)[...,None,:]
            k=(memory*z['gamma']+z['beta']).reshape(394,192)
            dots=z['q']@k.T/np.sqrt(192)
            attn=np.exp(dots-dots.max(1,keepdims=True))
            attn=attn/attn.sum(1,keepdims=True)
            np.testing.assert_allclose(attn,w[0].reshape(8,-1),atol=2.e-6,rtol=2.e-5)
            np.testing.assert_allclose(w[0].reshape(8,-1)@k,z['pool_vectors'],atol=1.e-5)
            v,flips=effects(z)
            assert v.shape==flips.shape==(2,2,196)
            for i,stage in enumerate(STAGES):
                mass=w[i].mean(0)
                layers.append(dict(name=name,layer=stage,scene=float(mass[0].sum()),
                    wrist=float(mass[1].sum()),both_cls=float(mass[:,0].sum()),
                    check=float(z['attention_max_abs'][i]),reuse=float(z['reuse_max_abs'].max())))
                for j,kind in enumerate(INTERVENTIONS):
                    for label,sl in SLICE.items():
                        signal=v[j].reshape(-1)[sl]
                        score=mass[:,1:].reshape(-1)[sl]
                        rho,common=indices(score,signal)
                        fg=flips[j].reshape(-1)[sl]
                        rec.append(dict(name=name,layer=stage,intervention=kind,camera=label,
                            spearman=rho,shared_top10=common,mean_abs=float(signal.mean()),
                            max_abs=float(signal.max()),flip_count=int(fg.sum()),patched=len(fg)))
    result=dict(card=spec,manifest=manifests,main_frames=40,lesson_frames=5,patches=40*392,groups={})
    def stats(values):
        return {k:float(f(values)) for k,f in [('mean',np.mean),('median',np.median),('min',np.min),('max',np.max)]}
    for layer in STAGES:
        subset=[r for r in layers if not r['name'].startswith('lesson_') and r['layer']==layer]
        assert len(subset)==40
        group=result['groups'][layer]={k:stats([r[k] for r in subset]) for k in
                                     ('scene','wrist','both_cls','check','reuse')}
        for kind in INTERVENTIONS:
            tag=group[kind]={}
            for key in SLICE:
                part=[r for r in rec if not r['name'].startswith('lesson_') and r['layer']==layer
                      and r['intervention']==kind and r['camera']==key]
                assert len(part)==40
                tag[key]={k:stats([r[k] for r in part]) for k in ('spearman','shared_top10','mean_abs','max_abs')}
                tag[key].update(flips=sum(r['flip_count'] for r in part),decisions=sum(16*r['patched'] for r in part))
                print(layer,kind,key,'rho',round(tag[key]['spearman']['mean'],4),'match',tag[key]['shared_top10']['mean'])
    for filename,data in [('scores.csv',rec),('layers.csv',layers)]:
        with (a.out/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
    (a.out/'summary.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


def load_stream(a):
    if not hasattr(a,'stream'):
        a.stream=torch.load(a.model,weights_only=True,map_location='cpu')['model']['stream_embed'].numpy()
    return a.stream


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--model',type=Path,default=DEFAULT_MODEL)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--end',type=int,default=45)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--batch',type=int,default=24)
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    if not 0<=a.start<a.end<=45 or not 1<=a.batch<=196 or a.threads<1:
        parser.error('Invalid frame range, batch or threads.')
    if not a.verify:
        extract(a)
    if a.verify or (a.start,a.end)==(0,45):
        evaluate(a)
