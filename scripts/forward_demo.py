"""Trace one real action chunk. Cross the recorded observation and the inference snapshot.

Use t=32 of episode spatial_00_00. Recompute predictions on the CPU, never apply them.
Each row is one observation collected by a policy. Each column is a model reading that observation.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from microvla.data import MEAN, STD, ROOT
from microvla.sim import command
from microvla.train import load_trained
from scripts.attention import read, read_weights
from scripts.training_report import FULL, file, trace
from scripts.preserve import digest

START=32
CASE='spatial_00_00'


def vector(t):
    return t.detach().cpu().numpy().astype(float).round(8).tolist()


def recorded(root,step):
    folder=root/FULL[step]
    rec=file(folder/(CASE+'.json'))
    protocol=file(folder/'protocol.json')
    assert protocol['execute']==16 and protocol['crop']==.9 and protocol['interp']=='pil'
    assert rec['steps']>=START+16 and rec['episode']==rec['task']==0
    trace(folder,rec)
    path=folder/(CASE+'.npz')
    rgb,x,s,prompt=read(path,START//16)
    with np.load(path,allow_pickle=False) as z:
        ref=z['predictions'][START//16]
        sent=z['executed'][START:START+16]
    return (rgb,x,s,prompt),dict(step=step,name=FULL[step]+'/'+CASE,
        policy_sha256=protocol['checkpoint_sha256'],actual=sent.astype(float).round(8).tolist(),
        reference=ref.astype(float).round(8).tolist(),initial=rec['initial'])


def text_trace(policy,prompt):
    r=policy.recipe
    assert r.variant=='paper' and r.text_scale=='raw' and not r.special and r.text_norm
    layer=policy.text_adapter
    words=layer.tokenizer.encode(prompt,add_special_tokens=False)
    x=layer.table[torch.tensor(words.ids)]
    mean=x.mean(0)
    v=policy.embed([prompt])
    torch.testing.assert_close(F.normalize(mean,dim=0),v[0])
    assert len(x)==len(words.tokens) and x.shape[1]==v.shape[1]==64
    return dict(text=prompt,tokens=words.tokens,ids=words.ids,norm=float(mean.norm()),
                first=vector(mean[:3]),unit=vector(v[0,:3]))


def one(policy,packet):
    rgb,x,s,prompt=packet
    r=policy.recipe
    assert list(rgb.shape)==[2,224,224,3] and list(x.shape)==[1,2,3,224,224]
    tokens=policy.images(x[:,0],x[:,1])
    emb=policy.embed([prompt])
    weights,z,err,snap=read_weights(policy,tokens,emb,s)
    cond=snap['cond']
    assert tokens.shape==(1,2,197,192) and cond.shape==(1600,) and z.shape==(1,16,7)
    assert r.proprio_act=='gelu' and r.proprio_final=='identity'
    torch.testing.assert_close(cond[-64:],policy.proprio_proj(s)[0])
    torch.testing.assert_close(z,policy(x[:,0],[prompt],x[:,1],s))
    raw=policy.denormalize(z)[0]
    actual=np.stack([command(v) for v in raw.numpy()])
    # Probe channel 0 of the spatial token for pixel [112,112]. Token zero holds CLS.
    loc=1+(112//16)*14+112//16
    marked=tokens[0,:,loc,0]+policy.stream_embed[:,0]
    gamma,beta=snap['gamma'][0],snap['beta'][0]
    film=gamma*marked+beta
    # Sum each of the eight pool queries over CLS + the 196 patches of each view.
    mass=weights[0].sum(-1)
    cameras=weights[0,:,:,1:].sum(-1)
    cls=weights[0,:,:,0].sum(-1)
    torch.testing.assert_close(cameras.sum(-1)+cls,torch.ones(8))
    torch.testing.assert_close(mass.sum(-1),torch.ones(8))
    return dict(center=rgb[:,112,112].tolist(),normalized=vector(x[0,:,:,112,112]),state=vector(s[0]),
                state_features=vector(cond[-64:-61]),queries=vector(cond[:3]),channel=0,token=loc,
                marked=vector(marked),gamma=float(gamma),beta=float(beta),film=vector(film),
                attention=vector(torch.cat((cameras,cls[:,None]),dim=1)),
                reconstruction_error=float(max(err)),standardized=vector(z[0]),prediction=vector(raw),
                controls=actual.astype(float).round(8).tolist())


@torch.inference_mode()
def build(root,through):
    steps=[n for n in FULL if n<=through]
    inputs,rows=zip(*(recorded(root,n) for n in steps))
    assert len(set(v[-1] for v in inputs))==1
    common={}
    for row in rows:
        row['same_as_first']=row['initial']==rows[0]['initial']
        row['outputs']={}
    for row in rows:
        del row['initial']
    for i,n in enumerate(steps):
        path=root/'atc_b128'/f'step_{n:06d}.pt'
        assert digest(path)==rows[i]['policy_sha256']
        policy=load_trained(path).eval()
        shared=dict(pixel_mean=MEAN,pixel_std=STD,mean=vector(policy.action_mean),
                    std=vector(policy.action_std),language=text_trace(policy,inputs[i][-1]))
        if not common:
            common=shared
        assert common==shared
        for j,(packet,row) in enumerate(zip(inputs,rows)):
            cell=one(policy,packet)
            if i==j:
                diff=np.abs(np.array(cell['prediction'])-row['reference'])
                row['max_difference']=float(diff.max())
                assert row['max_difference']<.001
                np.testing.assert_array_equal(np.array(cell['controls'])[:,6],np.array(row['actual'])[:,6])
            row['outputs'][str(n)]=cell
    return dict(start=START,steps=steps,observations=rows,**common)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,default=ROOT/'runs')
    p.add_argument('--through',type=int,choices=sorted(FULL),default=40000)
    a=p.parse_args()
    if not __debug__:
        p.error('Keep validation enabled')
    torch.set_num_threads(3)
    result=build(a.runs,a.through)
    out=a.runs/'analysis'/f'forward_{a.through:06}.json'
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
    print(result['language'])
    for row in result['observations']:
        print(row['step'],row['same_as_first'],row['max_difference'],
              {k:round(v['prediction'][5][6],6) for k,v in row['outputs'].items()})

