"""Learn image-conditioned joint waypoints for a contact lesson. Simulation only.

Two exact commands. The student sees the same initial RGB for both. Its only
training labels are teacher joint waypoints. A fixed sequence handles timing and
the destination. Nothing in this file connects to a physical control interface.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from torch import nn
import mujoco as mj
from hardware import contact as sim
from hardware.so101_lab import render


def palette(rgb):
    """Group identical 4-bit/channel pixels. Keep their counts and mean image xy.
    Exact sufficient statistics for a pointwise network + spatial softmax.
    """
    rgb=np.asarray(rgb)
    b,h,w,c=rgb.shape
    assert rgb.dtype==np.uint8 and c==3
    codes=(rgb.astype(np.int32)//16)@np.array([256,16,1],np.int32)
    yy,xx=np.meshgrid(np.linspace(-1,1,h),np.linspace(-1,1,w),indexing='ij')
    a=np.empty((b,4096,3),dtype=np.float32)
    for i,z in enumerate(codes):
        for k,grid in enumerate((None,xx.ravel(),yy.ravel())):
            a[i,:,k]=np.bincount(z.ravel(),weights=grid,minlength=4096)
    active=a[:,:,0].sum(0)>0
    a=a[:,active]
    colors=np.arange(4096)[active,None]//np.array([256,16,1])%16
    colors=2.*colors/15.-1.
    count=a[:,:,0]
    mean=a[:,:,1:]/np.maximum(count[:,:,None],1.)
    # Mask absent colours exactly, even at high attention scores.
    logmass=np.where(count>0,np.log(np.maximum(count,1.)),-np.inf)
    return tuple(torch.tensor(i,dtype=torch.float32) for i in (colors,logmass,mean))


class Pick(nn.Module):
    def __init__(self):
        super().__init__()
        self.score=nn.Sequential(nn.Linear(3,16),nn.Tanh(),nn.Linear(16,2))
        self.to_pose=nn.Sequential(nn.Linear(2,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,9))
        self.register_buffer('mu',torch.zeros(3,3))
        self.register_buffer('sigma',torch.ones(3,3))

    def forward(self,colors,logmass,mean):
        scores=self.score(colors).T*4.
        p=(scores[None]+logmass[:,None]).softmax(-1)
        point=p@mean
        return self.to_pose(point).reshape(len(point),2,3,3)

    @torch.inference_mode()
    def infer(self,frame,text):
        if text not in sim.TEXT:
            raise ValueError('Expected one of the two exact strings for this lesson.')
        z=self(*palette(frame[None]))[0,sim.TEXT.index(text)]
        return (z*self.sigma+self.mu).double().numpy()


def dataset(m,seed,n):
    xy=sim.scenes(seed,n)
    frames,labels=[],[]
    d=mj.MjData(m)
    with mj.Renderer(m,height=160,width=160) as viewer:
        for pair in xy:
            sim.reset(m,d,pair)
            frames.append(render(m,d,viewer))
            labels.append(np.stack([sim.teach(m,obj) for obj in pair]))
    return np.stack(frames),np.stack(labels)


def fit(rgb,labels,seed,epochs):
    torch.manual_seed(seed)
    learner=Pick()
    views=palette(rgb)
    y=torch.tensor(labels,dtype=torch.float32)
    learner.mu.copy_(y.mean((0,1)))
    learner.sigma.copy_(y.std((0,1),unbiased=False).clamp(min=1.e-5))
    z=(y-learner.mu)/learner.sigma
    opt=torch.optim.AdamW(learner.parameters(),lr=.007,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=.0003)
    trace=[]
    for step in range(1,epochs+1):
        opt.zero_grad(set_to_none=True)
        pred=learner(*views)
        loss=(pred-z).square().mean()
        loss.backward()
        opt.step()
        sched.step()
        if step==1 or step%200==0 or step==epochs:
            trace.append({'step':step,'mse_before_update':loss.item()})
    return learner.eval(),trace


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def train(folder,seed=17,epochs=2000,n=256):
    folder.mkdir(exist_ok=True,parents=True)
    m=sim.build()
    data=folder/'teach.npz'
    if not data.exists():
        frames,y=dataset(m,seed,n)
        np.savez_compressed(data,rgb=frames,labels=y,seed=seed,source=digest(Path(sim.__file__)))
    with np.load(data) as z:
        assert int(z['seed'])==seed and len(z['rgb'])==n and z['source'].item()==digest(Path(sim.__file__))
        frames,y=z['rgb'],z['labels']
    Image.fromarray(frames[0]).save(folder/'example.png')
    start=time.perf_counter()
    model,trace=fit(frames,y,seed,epochs)
    elapsed=time.perf_counter()-start
    path=folder/'pick.pt'
    torch.save(model.state_dict(),path)
    report=dict(seed=seed,epochs=epochs,n_train=n,fit_seconds=elapsed,train_pairs=n*2,
                parameters=sum(p.numel() for p in model.parameters()),training=trace,
                mujoco=mj.__version__,torch=str(torch.__version__),data=digest(data),model=digest(path),
                so101=(Path(__file__).resolve().parents[1]/'sources/so101-commit.txt').read_text().strip())
    (folder/'train.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)
    return model


def load(folder):
    report=json.loads((folder/'train.json').read_text())
    assert digest(folder/'pick.pt')==report['model']
    model=Pick()
    model.load_state_dict(torch.load(folder/'pick.pt',map_location='cpu',weights_only=True))
    return model.eval()


CONDITIONS=('teacher','student','shift','registered','yaw','open')
METRICS=('grasp','lift','transport','place','success')


def register(rgb):
    """Known camera moved +15 mm. Plane approximation at the cube's top."""
    width=rgb.shape[1]
    dx=round(.015*width/(2*(.635-.024)*np.tan(np.deg2rad(35/2))))
    return np.pad(rgb,((0,0),(dx,0),(0,0)),mode='edge')[:,:width].copy()


def select_view(m,d,viewer,xy,mode):
    yaw=np.deg2rad([20.,20.]) if mode=='yaw' else np.zeros(2)
    sim.reset(m,d,xy,yaw)
    camera='shifted' if mode in ('shift','registered') else 'overhead'
    rgb=render(m,d,viewer,camera)
    return (register(rgb) if mode=='registered' else rgb),yaw


def trial(m,d,model,frame,xy,k,mode,yaw,i):
    poses=sim.teach(m,xy[k]) if mode=='teacher' else model.infer(frame,sim.TEXT[k])
    try:
        score=sim.run(m,d,xy,k,poses,yaws=yaw,close=mode!='open')
    except ValueError as e:
        if str(e)!='Out of simulation control range':
            raise
        score={**dict.fromkeys(METRICS,False),'first_missed':'abstain','stages':{}}
    return dict(scene=i,mode=mode,xy=xy.tolist(),yaw=yaw.tolist(),which=k,text=sim.TEXT[k],
                frame_sha256=hashlib.sha256(frame.tobytes()).hexdigest(),poses=poses.tolist(),**score)


def stats(rows):
    from collections import Counter
    out={}
    for mode in CONDITIONS:
        subset=[r for r in rows if r['mode']==mode]
        assert len(subset)*len(CONDITIONS)==len(rows) and len(subset)%2==0
        for a,b in zip(subset[::2],subset[1::2]):
            assert a['frame_sha256']==b['frame_sha256'] and a['scene']==b['scene']
            assert (a['which'],b['which'])==(0,1)
        out[mode]=dict(attempts=len(subset),
                      **{k:sum(int(r[k]) for r in subset) for k in METRICS},
                      paired_success=sum(a['success'] and b['success'] for a,b in zip(subset[::2],subset[1::2])),
                      by_color={name:sum(r['success'] for r in subset if r['which']==k)
                                for k,name in enumerate(sim.NAMES)},
                      other_lift_possible=sum(r.get('max_other_drift_mm',0)>=40. for r in subset),
                      reasons=Counter(r['first_missed'] for r in subset))
    return out


def evaluate(folder,n=50,seed=2716):
    m=sim.build()
    d=mj.MjData(m)
    model=load(folder)
    train_meta=json.loads((folder/'train.json').read_text())
    assert seed!=train_meta['seed']
    rows=[]
    clock=time.perf_counter()
    with mj.Renderer(m,height=160,width=160) as camera:
        for i,xy in enumerate(sim.scenes(seed,n)):
            for mode in CONDITIONS:
                frame,yaw=select_view(m,d,camera,xy,mode)
                if i==0:
                    Image.fromarray(frame).save(folder/(mode+'-frame.png'))
                for k in range(2):
                    rows.append(trial(m,d,model,frame,xy,k,mode,yaw,i))
            if (i+1)%5==0:
                print(i+1,'scenes done',round(time.perf_counter()-clock,1),'seconds',flush=True)
    groups=stats(rows)
    dest=folder/'trials.json'
    dest.write_text(json.dumps(rows,indent=1,allow_nan=False)+'\n')
    plan=Path(__file__).resolve().parents[1]/'references/contact-plan.md'
    summary=dict(test_seed=seed,test_scenes=n,groups=groups,train=train_meta,inputs=list(sim.TEXT),
                 simulation_seconds=sim.HORIZON,jaw_limit=sim.JAW_LIMIT,
                 plan=digest(plan),trials=digest(dest),physics=digest(Path(sim.__file__)),
                 test_runtime_s=time.perf_counter()-clock)
    (folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(groups,indent=2))
    return rows


def videos(folder):
    import imageio.v2 as iio
    m=sim.build()
    d=mj.MjData(m)
    summary=json.loads((folder/'summary.json').read_text())
    assert digest(folder/'trials.json')==summary['trials'] and digest(Path(sim.__file__))==summary['physics']
    rows=json.loads((folder/'trials.json').read_text())
    assert stats(rows)==summary['groups']
    cases={sim.NAMES[k]:next(r for r in rows if r['mode']=='student' and r['which']==k)
           for k in range(2)}
    failed=next((r for r in rows if r['mode']=='shift' and not r['success'] and r['stages']),None)
    if failed:
        cases['shift']=failed
        cases['registered']=next(r for r in rows if r['mode']=='registered' and
                                 r['scene']==failed['scene'] and r['which']==failed['which'])
    for group in ('student','yaw'):
        example=next((r for r in rows if r['mode']==group and not r['success'] and r['stages']),None)
        if example:
            cases['miss_'+group]=example
    cases['open']=next(r for r in rows if r['mode']=='open' and r['stages'])
    camera=mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.lookat[:]=[.167,0,.109]
    camera.distance=.66
    camera.azimuth=144
    camera.elevation=-27
    visual=mj.MjData(m)
    manifest={}
    with mj.Renderer(m,height=352,width=480) as viewer:
        for name,item in cases.items():
            if not item['stages']:
                continue
            print('Video',name,item['scene'],item['text'],flush=True)
            path=folder/(name+'.mp4')
            trace=[]
            stage=[]
            with iio.get_writer(path,fps=25,quality=9,macro_block_size=16,codec='libx264',
                                output_params=['-threads','2','-movflags','+faststart']) as movie:
                def capture(s,x):
                    # Ensure rendered geometry and recorded generalized coordinates agree.
                    visual.qpos[:]=x.qpos
                    mj.mj_forward(m,visual)
                    frame=render(m,visual,viewer,camera)
                    movie.append_data(frame)
                    stage.append(s)
                    trace.append(np.r_[x.time,x.qpos,x.ctrl])
                score=sim.run(m,d,np.array(item['xy']),item['which'],np.array(item['poses']),
                              yaws=np.array(item['yaw']),close=item['mode']!='open',record=capture)
            assert len(trace)==round(sim.HORIZON*25)
            assert all(score[k]==item[k] for k in METRICS)
            np.testing.assert_allclose(score['release_error_mm'],item['release_error_mm'],atol=1.e-6)
            np.savez_compressed(folder/(name+'.npz'),t_qpos_ctrl=np.stack(trace),stage=np.array(stage))
            manifest[name]=dict(file=path.name,sha256=digest(path),frames=len(trace),**item)
    (folder/'videos.json').write_text(json.dumps(manifest,indent=1)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('runs/contact'))
    parser.add_argument('--stage',choices=['all','train','eval','videos'],default='all')
    parser.add_argument('--train-seed',type=int,default=17)
    parser.add_argument('--test-seed',type=int,default=2716)
    parser.add_argument('--epochs',type=int,default=2500)
    parser.add_argument('--n-train',type=int,default=256)
    parser.add_argument('--n-test',type=int,default=50)
    a=parser.parse_args()
    torch.set_num_threads(3)
    if a.stage in ('all','train'):
        train(a.out,a.train_seed,a.epochs,a.n_train)
    if a.stage in ('all','eval'):
        evaluate(a.out,a.n_test,a.test_seed)
    if a.stage in ('all','videos'):
        videos(a.out)


if __name__=='__main__':
    main()
