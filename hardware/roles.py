"""Controlled instruction order task. Simulation and offline training only.

The 5035-parameter actor expects a red/blue selector. We hold that actor fixed,
including its goal, and vary how it gets that selector from language.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from hardware import contact as sim
from hardware import so101_pick as pick
from microvla.data import ROOT
from microvla.model import TextAdapter, static_recipe
from scripts.prepare_sources import digest

OUT=ROOT/'runs/roles'
PLAN=ROOT/'references/roles-plan.md'
SEEDS=(7,19,53)
GROUPS=('familiar','recombined','new_words')
CONDITIONS=('action_first','balanced')
MODELS=('mean','bigru')
UPPER='oracle'
# Each clause has exactly one color placeholder.
MOVE=('move the {} cube to the target',
      'place the {} cube on the target',
      'put the {} cube on the target',
      'bring the {} cube to the target',
      'carry the {} cube to the goal',
      'set the {} cube on the marker',
      'transport the {} cube to the marker',
      'transfer the {} cube to the goal')
STAY=('leave the {} cube alone',
      'keep the {} cube in place',
      'do not touch the {} cube',
      'ignore the {} cube',
      'avoid the {} cube',
      'keep away from the {} cube',
      'leave the {} cube where it is',
      'do not disturb the {} cube')


def corpus():
    result=[]
    combinations=[(i,j) for i in range(4) for j in range(4) if i!=j]
    segments=[('familiar',combinations),('recombined',[(i,i) for i in range(4)]),
              ('new_words',[(i,i) for i in range(4,8)])]
    for group,pairs in segments:
        for i,j in pairs:
            for order in range(2):
                for y in range(2):
                    clauses=[MOVE[i].format(sim.NAMES[y]),STAY[j].format(sim.NAMES[1-y])]
                    text=' and '.join(clauses[::-1] if order else clauses)
                    first=int(text.index('blue')<text.index('red'))
                    assert first==y^order
                    result.append(dict(id=len(result),group=group,move=i,stay=j,order=order,
                                       text=text,label=y,first=first))
    assert len(result)==len(set(r['text'] for r in result))==80
    return result


def frozen_physics(out):
    # Only the student output and the initial scene enter the trajectory.
    # Use each label on both executed actions. Repeated scoring must give
    # the exact same physical trajectory irrespective of the queried object.
    model=pick.load(ROOT/'runs/contact')
    m=sim.build()
    d=mj.MjData(m)
    scores=[]
    frames=[]
    positions=sim.scenes(7042,64)
    choices=[]
    with mj.Renderer(m,160,160) as viewer:
        for i,xy in enumerate(positions):
            sim.reset(m,d,xy)
            frame=pick.render(m,d,viewer)
            frames.append(frame)
            plans=np.stack([model.infer(frame,t) for t in sim.TEXT])
            choices.append(plans)
            for a in (0,1):
                hashes=[]
                for required in (0,1):
                    traj=[]
                    def record(phase,state):
                        traj.append(np.r_[state.time,state.qpos,state.qvel,state.ctrl])
                    r=sim.run(m,d,xy,required,plans[a],record=record)
                    assert len(traj)==230
                    h=hashlib.sha256(np.stack(traj).tobytes()).hexdigest()
                    scores.append(dict(scene=i,choice=a,required=required,trace=h,**r))
                    hashes.append(h)
                assert hashes[0]==hashes[1]
    np.savez_compressed(out/'scenes.npz',xy=positions,rgb=np.stack(frames),poses=np.stack(choices))
    p=out/'physics.json'
    p.write_text(json.dumps(scores,allow_nan=False)+'\n')
    meta=dict(plan=digest(PLAN),simulation=digest(Path(sim.__file__)),student=digest(ROOT/'runs/contact/pick.pt'),
              score_sha=digest(p),input_sha=digest(out/'scenes.npz'),trials=len(scores),
              different_traces=len(set(r['trace'] for r in scores)))
    assert meta['trials']==256 and meta['different_traces']==128
    (out/'physics-card.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta)


@torch.no_grad()
def inputs(rows):
    table=TextAdapter(use_gru=False).eval()
    phrases=[r['text'] for r in rows]
    tokens=table.tokenizer.encode_batch(phrases,add_special_tokens=False)
    ids=[t.ids for t in tokens]
    for a,b in zip(ids[::2],ids[1::2]):
        if a==b or sorted(a)!=sorted(b):
            raise ValueError('The order test needs a matching token multiset and different sequences.')
    lengths=torch.tensor(list(map(len,ids)))
    padded=nn.utils.rnn.pad_sequence([torch.tensor(x) for x in ids],batch_first=True)
    words=table.table[padded].clone()
    # Right padding is ignored by packing below. Sorting stabilizes the sum only
    # for the algebraically permutation-invariant static pool.
    avg=F.normalize(torch.stack([table.table[sorted(x)].mean(0) for x in ids]),dim=1)
    raw=table(phrases,static_recipe())
    assert torch.equal(avg[::2],avg[1::2])
    assert (raw-avg).abs().max()<1.e-5
    raw_err=(raw[::2]-raw[1::2]).abs().amax(1)
    return (words,lengths,avg),ids,raw_err


class Language(nn.Module):
    def __init__(self,model):
        super().__init__()
        if model not in MODELS:
            raise ValueError(model)
        self.model=model
        if model=='mean':
            self.readout=nn.Sequential(nn.Linear(64,84),nn.GELU(),nn.Linear(84,2))
        else:
            self.rnn=nn.GRU(64,12,batch_first=True,bidirectional=True)
            self.readout=nn.Linear(24,2)

    def forward(self,words,lengths,pooled):
        if self.model=='mean':
            return self.readout(pooled)
        seq=nn.utils.rnn.pack_padded_sequence(words,lengths,batch_first=True,enforce_sorted=False)
        _,h=self.rnn(seq)
        return self.readout(torch.cat((h[0],h[1]),dim=-1))


def train(x,rows,seed,mode,condition,path):
    torch.manual_seed(seed)
    model=Language(mode)
    chosen=[r['id'] for r in rows if r['group']=='familiar' and
            (condition=='balanced' or not r['order'])]
    assert len(chosen)==(24 if condition=='action_first' else 48)
    y=torch.tensor([r['label'] for r in rows])[chosen]
    batch=[z[chosen] for z in x]
    opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.01)
    for _ in range(500):
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model(*batch),y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    model.eval()
    with torch.no_grad():
        logits=model(*x)
        assert torch.isfinite(logits).all()
        if mode=='mean':
            assert torch.equal(logits[::2],logits[1::2])
        choices=logits.argmax(1).numpy()
        torch.save(model.state_dict(),path)
    return dict(seed=seed,condition=condition,model=mode,steps=500,train_ids=chosen,
                parameters=sum(p.numel() for p in model.parameters()),checkpoint=path.name,
                sha256=digest(path),selected=choices.tolist(),logits=logits.tolist())

def physical_table(out):
    meta=json.loads((out/'physics-card.json').read_text())
    assert meta['plan']==digest(PLAN) and meta['score_sha']==digest(out/'physics.json')
    assert meta['simulation']==digest(Path(sim.__file__)) and meta['student']==digest(ROOT/'runs/contact/pick.pt')
    assert meta['input_sha']==digest(out/'scenes.npz')
    with np.load(out/'scenes.npz',allow_pickle=False) as imgs:
        np.testing.assert_array_equal(imgs['xy'],sim.scenes(7042,64))
        assert imgs['rgb'].shape==(64,160,160,3) and imgs['poses'].shape==(64,2,3,3)
    ok=np.full((64,2,2),-1,dtype=np.int8)
    seen={}
    for r in json.loads((out/'physics.json').read_text()):
        s,a,y=r['scene'],r['choice'],r['required']
        assert ok[s,a,y]==-1
        ok[s,a,y]=r['success']
        assert seen.setdefault((s,a),r['trace'])==r['trace']
    assert not (ok==-1).any() and len(set(seen.values()))==128
    return ok.astype(bool)


def scores(ok,pred,rows):
    y=np.array([r['label'] for r in rows])
    g=np.array([r['group'] for r in rows])
    r=np.array([r['order'] for r in rows])
    good=ok[:,np.array(pred),y]
    records=[]
    for group in GROUPS:
        for section in [-1,0,1]:
            ix=g==group
            if section!=-1:
                ix&=r==section
            z=good[:,ix]
            both=z.reshape(len(z),-1,2).all(-1)
            full=z.reshape(len(z),-1,4).all(-1) if section==-1 else None
            records.append(dict(group=group,order=section,commands=int(ix.sum()),
                correct=int((np.asarray(pred)[ix]==y[ix]).sum()),
                single_ok=int(z.sum()),singles=z.size,both_ok=int(both.sum()),pairs=both.size,
                four_ok=int(full.sum()) if full is not None else None,
                fours=full.size if full is not None else None))
    return records


def grid(out,check):
    ok=physical_table(out)
    rows=corpus()
    x,ids,errs=inputs(rows)
    for r,words in zip(rows,ids):
        r['ids']=words
    print('Max error of unmodified POTION pooling across pairs',errs.max().item())
    initial=[('first_color',[r['first'] for r in rows]),('always_red',[0]*len(rows)),
             (UPPER,[r['label'] for r in rows])]
    allmodels=[dict(model=m,selected=results,condition='rule',seed=None,parameters=0) for m,results in initial]
    if check:
        old=json.loads((out/'study.json').read_text())
        assert old['plan']==digest(PLAN) and old['phrases']==rows and old['raw_max']==errs.max().item()
        assert old['models'][:3]==allmodels
    for condition in CONDITIONS:
        for mode in MODELS:
            for seed in SEEDS:
                path=out/f'{condition}_{mode}_{seed}.pt'
                if not check:
                    rec=train(x,rows,seed,mode,condition,path)
                else:
                    rec=old['models'][len(allmodels)]
                assert (rec['model'],rec['condition'],rec['seed'])==(mode,condition,seed)
                assert rec['checkpoint']==path.name and rec['sha256']==digest(path)
                fit_ids=[r['id'] for r in rows if r['group']=='familiar' and
                         (condition=='balanced' or r['order']==0)]
                assert rec['train_ids']==fit_ids and rec['steps']==500
                model=Language(mode).eval()
                model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
                with torch.inference_mode():
                    result=model(*x)
                    torch.testing.assert_close(result,torch.tensor(rec['logits']))
                    assert rec['selected']==result.argmax(1).tolist()
                allmodels.append(rec)
    summary=[]
    for k,a in enumerate(allmodels):
        group=scores(ok,a['selected'],rows)
        for r in group:
            summary.append(dict(model_id=k,model=a['model'],condition=a['condition'],seed=a['seed'],**r))
        s=group[3]
        print(a['condition'],a['model'],a['seed'],a['parameters'],s['both_ok'],'/',s['pairs'])
    data=dict(phrases=rows,models=allmodels,scores=summary,plan=digest(PLAN),
              raw_max=errs.max().item(),raw_per_pair=errs.tolist(),physics=ok.sum(0).tolist(),
              tokenizer=digest(ROOT/'weights/potion/tokenizer.json'),
              table=digest(ROOT/'weights/potion/model.safetensors'))
    if check:
        assert old==data
        return
    (out/'study.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    with (out/'scores.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--stage',choices=['physics','grid','all','check'],default='all')
    a=parser.parse_args()
    torch.set_num_threads(1)
    assert digest(PLAN)==PLAN.with_suffix('.sha256').read_text().split()[0]
    a.out.mkdir(exist_ok=True,parents=True)
    if a.stage in ('physics','all'):
        if (a.out/'physics-card.json').exists():
            physical_table(a.out)
        else:
            frozen_physics(a.out)
    if a.stage in ('grid','all','check'):
        if a.stage!='check' and (a.out/'study.json').exists():
            raise FileExistsError('Use --stage check or a new directory.')
        grid(a.out,a.stage=='check')
