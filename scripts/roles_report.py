"""Verify a frozen, paired language task, save renderer outputs and test new wordings."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image
import torch

from hardware import roles as problem
from hardware import contact as sim
from hardware import so101_pick as pick
from scripts.prepare_sources import digest, ROOT


def frames(out,folder):
    """Regenerate the held-out motions solely to check trajectory identity and save views."""
    problem.physical_table(out)
    m=sim.build()
    d=mj.MjData(m)
    model=pick.load(ROOT/'runs/contact')
    folder.mkdir(exist_ok=True,parents=True)
    hashes={}
    source=json.loads((out/'physics.json').read_text())
    trials={(row['scene'],row['choice']):row['trace'] for row in source}
    assert len(trials)==128
    with np.load(out/'scenes.npz',allow_pickle=False) as z:
        xy,rgb,poses=z['xy'],z['rgb'],z['poses']
    with mj.Renderer(m,160,160) as viewer:
        for i,scene in enumerate(xy):
            sim.reset(m,d,scene)
            start=pick.render(m,d,viewer)
            np.testing.assert_array_equal(start,rgb[i])
            views=[start]
            for j in range(2):
                traj=[]
                def record(phase,state):
                    traj.append(np.r_[state.time,state.qpos,state.qvel,state.ctrl])
                action=model.infer(start,sim.TEXT[j])
                np.testing.assert_array_equal(action,poses[i,j])
                sim.run(m,d,scene,j,action,record=record)
                assert hashlib.sha256(np.stack(traj).tobytes()).hexdigest()==trials[i,j]
                views.append(pick.render(m,d,viewer))
            for name,img in zip(['start','red','blue'],views):
                p=folder/f'{i:02}_{name}.png'
                Image.fromarray(img).save(p)
                np.testing.assert_array_equal(np.asarray(Image.open(p)),img)
                hashes[p.name]=digest(p)
            if i%8==7:
                print('render and verify:',i+1,flush=True)
    (out/'frames.json').write_text(json.dumps(hashes,indent=2)+'\n')


@torch.inference_mode()
def extra(out):
    plan=ROOT/'references/roles-extra.md'
    assert digest(plan)==plan.with_suffix('.sha256').read_text().split()[0]
    templates=re.findall(r'^\d+\. (.*)$',plan.read_text(),re.M)
    rows=[]
    for i,t in enumerate(templates):
        for k in range(2):
            command=t.format(x=sim.NAMES[k],y=sim.NAMES[1-k])
            first=int(command.index('blue')<command.index('red'))
            rows.append(dict(text=command,first=first,label=k,id=len(rows),group='extra',template=i))
    assert len(rows)==16
    x,ids,err=problem.inputs(rows)
    for a,b in zip(rows,ids):
        a['ids']=b
    normal=json.loads((out/'study.json').read_text())
    models=[]
    truth=torch.tensor([r['label'] for r in rows])
    for source in normal['models']:
        mode=source['model']
        if mode=='oracle':
            choice=truth
        elif mode=='always_red':
            choice=torch.zeros(16,dtype=torch.long)
        elif mode=='first_color':
            choice=torch.tensor([r['first'] for r in rows])
        else:
            model=problem.Language(mode).eval()
            weight=out/source['checkpoint']
            assert source['sha256']==digest(weight)
            model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True)
            choice=model(*x).argmax(1)
        ones=(choice==truth)
        ok=ones.reshape(-1,2).all(-1)
        models.append(dict(selected=choice.tolist(),model=mode,seed=source['seed'],condition=source['condition'],
                           correct=int(ones.sum()),paired=int(ok.sum()),by_pair=ok.tolist()))
        print(mode,source['seed'],source['condition'],int(ones.sum()),int(ok.sum()),flush=True)
    obj=dict(plan=digest(plan),main=digest(out/'study.json'),phrases=rows,models=models,
             poolmax=err.max().item(),physical_trials=0)
    (out/'extra.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=problem.OUT)
    p.add_argument('--frames',action='store_true')
    p.add_argument('--dest',type=Path,default=ROOT/'docs/assets/roles')
    a=p.parse_args()
    torch.set_num_threads(1)
    problem.grid(a.out,True)
    extra(a.out)
    if a.frames:
        frames(a.out,a.dest)
