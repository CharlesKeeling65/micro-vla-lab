"""A simulation-only SO-101 lesson. No real motor commands or serial access.

The observation is ONE overhead RGB image at a known home pose. A tiny model
predicts four arm joint targets, with wrist roll and jaw held fixed. An analytic
expert is used only during training. Scoring uses MuJoCo's gripperframe site.
This lab deliberately uses an engineered colour prior and two fixed commands.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import mujoco as mj
from scipy.optimize import least_squares
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT/'vendor/SO-ARM100/Simulation/SO101'
HOME = np.array([1.05,-.85,.45,.25,0.,.25])
HEIGHT = .105
TEXT = ('hover over the red disc','hover over the blue disc')
NAMES = ('red','blue')


def build():
    # Use the official new-calibration model in memory, no edits to shared assets.
    xml=(DIR/'so101_new_calib.xml').read_text().replace('meshdir="assets"',f'meshdir="{DIR}/assets"')
    lights = """
      <light pos="0.25 -0.35 1.4" dir="0.1 0.25 -1" diffuse="0.7 0.7 0.7"/>
      <geom name="floor" type="plane" size="0 0 0.01" rgba="0.58 0.64 0.64 1" pos="0 0 -0.001"/>
      <camera name="overhead" pos="0.24 0 0.68" xyaxes="1 0 0 0 1 0" fovy="38"/>
      <body name="red" mocap="true">
        <geom type="cylinder" size="0.017 0.005" rgba="0.95 0.08 0.05 1" contype="0" conaffinity="0"/>
      </body>
      <body name="blue" mocap="true">
        <geom type="cylinder" size="0.017 0.005" rgba="0.05 0.24 0.95 1" contype="0" conaffinity="0"/>
      </body>
    """
    xml=xml.replace('<worldbody>', '<worldbody>'+lights)
    model=mj.MjModel.from_xml_string(xml)
    assert model.nq == model.nu == 6
    return model


def scenes(rng, n):
    for _ in range(n):
        while True:
            r=rng.uniform(.165,.27,2)
            theta=rng.uniform(-.55,.55,2)
            xy=np.column_stack((.0388353 + r*np.cos(theta),r*np.sin(theta)))
            if np.linalg.norm(xy[0]-xy[1])>.078:
                yield xy
                break


def reset(m,d,xy):
    mj.mj_resetData(m,d)
    d.qpos[:]=d.ctrl[:]=HOME
    d.mocap_pos[:,:2]=xy
    d.mocap_pos[:,2]=.005
    mj.mj_forward(m,d)


def teach(m,xy):
    d=mj.MjData(m)
    delta=xy-np.array([.0388353,0.])
    pan=-np.arctan2(delta[1],delta[0])
    def residual(x):
        d.qpos[:]=[pan,x[0],x[1],.85-x.sum(),0.,.25]
        mj.mj_forward(m,d)
        return d.site('gripperframe').xpos-np.r_[xy,HEIGHT]
    sol=least_squares(residual,[-.75,.65],bounds=([-1.55,-1.4],[1.55,1.4]),gtol=1e-10)
    if np.linalg.norm(residual(sol.x))>.0001 or (np.abs(d.qpos[:4])>1.6).any():
        raise ValueError('Teacher could not reach target.')
    return d.qpos[:4].copy()


def perception(rgb):
    """Colour opponency + centroid. No ground-truth simulator state."""
    im=rgb.astype(np.float32)/255.
    yy,xx=np.mgrid[-1:1:complex(0,len(im)), -1:1:complex(0,im.shape[1])]
    points=[]
    for c in [0,2]:
        conf=np.maximum(im[:,:,c]-np.delete(im,c,axis=2).max(-1)-.2,0.)
        if conf.sum() < 2:
            raise ValueError('Cannot see both discs. Abstain.')
        points.append([(conf*xx).sum()/conf.sum(),(conf*yy).sum()/conf.sum()])
    return np.array(points,dtype=np.float32)


class Reach(nn.Module):
    """The text selects a row of the 2x2 visual feature matrix before regression."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(2,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,4))
    def forward(self, coordinates, choice):
        return self.net((coordinates*choice.unsqueeze(-1)).sum(1))
    @torch.no_grad()
    def infer(self, image, command):
        if command not in TEXT:
            raise ValueError('This lesson only supports the two stated instructions.')
        choice=torch.eye(2)[[TEXT.index(command)]]
        target=self(torch.tensor(perception(image))[None],choice)[0].numpy()
        return np.r_[target, HOME[4:]]


def render(m,d,renderer,camera='overhead'):
    renderer.update_scene(d,camera=camera)
    return renderer.render().copy()


def simulate(m,d,xy,qgoal,recorder=None):
    reset(m,d,xy)
    lo,hi=m.actuator_ctrlrange.T
    if not np.isfinite(qgoal).all() or np.any(qgoal<lo) or np.any(qgoal>hi):
        raise ValueError('Invalid simulator goal')
    dt=m.opt.timestep
    for t in range(int(1.8/dt)):
        u=min(1., (t+1)*dt / 1.5)
        easing=u**3*(10+u*(-15+6*u))
        d.ctrl[:]=HOME+(qgoal-HOME)*easing
        mj.mj_step(m,d)
        if recorder and (t+1)%20==0:
            recorder()
    mj.mj_forward(m,d)
    return d.site('gripperframe').xpos.copy()


def run(out, ntrain=256, ntest=50, epochs=1200, seed=9):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    out.mkdir(exist_ok=True,parents=True)
    m=build()
    d=mj.MjData(m)
    examples,choices,labels=[],[],[]
    train=list(scenes(np.random.default_rng(seed),ntrain))
    test=list(scenes(np.random.default_rng(seed+1),ntest))
    with mj.Renderer(m,height=128,width=128) as r:
        for j,xy in enumerate(train):
            reset(m,d,xy)
            image=render(m,d,r)
            if j==0:
                Image.fromarray(image).save(out/'first_rgb.png')
            visual=perception(image)
            for k in range(2):
                examples.append(visual)
                choices.append(np.eye(2)[k])
                labels.append(teach(m,xy[k]))
        x,c,y=[torch.tensor(np.asarray(u),dtype=torch.float32) for u in (examples,choices,labels)]
        policy=Reach()
        opt=torch.optim.AdamW(policy.parameters(),lr=.005,weight_decay=.0001)
        for epoch in range(epochs):
            pred=policy(x,c)
            loss=(pred-y).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if epoch in (0,epochs//2,epochs-1):
                print(epoch,loss.item(),flush=True)
        torch.save(policy.state_dict(),out/'reach.pt')
        policy.eval()
        rows=[]
        for j,xy in enumerate(test):
            reset(m,d,xy)
            img=render(m,d,r)
            # Both commands see the very same pixels. The visible discs are held fixed.
            for k in range(2):
                goal=policy.infer(img,TEXT[k])
                tip=simulate(m,d,xy,goal)
                dist=np.linalg.norm(tip-np.r_[xy[k],HEIGHT])*1000
                swapped=np.linalg.norm(tip-np.r_[xy[1-k],HEIGHT])*1000
                rows.append(dict(scene=j,command=TEXT[k],distance_mm=dist,
                                 other_mm=swapped,success=bool(dist<15),joint_target=goal.tolist(),
                                 tip_xyz=tip.tolist(),target_xy=xy[k].tolist()))
        img_target=test[0]
        reset(m,d,img_target)
        img=render(m,d,r)
        Image.fromarray(img).save(out/'test_rgb.png')
    import imageio.v2 as iio
    camera=mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.lookat[:]=[.163,0,.115]
    camera.distance=.69
    camera.azimuth=112
    camera.elevation=-31
    with mj.Renderer(m,height=352,width=480) as viewer:
        for k,name in enumerate(NAMES):
            with iio.get_writer(out/(name+'.mp4'),fps=25,quality=9,macro_block_size=16,
                                codec='libx264',output_params=['-threads','2','-movflags','+faststart']) as video:
                def record():
                    video.append_data(render(m,d,viewer,camera))
                simulate(m,d,img_target,policy.infer(img,TEXT[k]),record)
                Image.fromarray(render(m,d,viewer,camera)).save(out/(name+'.png'))
    mm=[r['distance_mm'] for r in rows]
    summary=dict(n_train_scenes=ntrain,seed=seed,epochs=epochs,n_test_scenes=ntest,
                 n_test_commands=len(rows),threshold_mm=15,parameters=sum(p.numel() for p in policy.parameters()),
                 successes=sum(r['success'] for r in rows),swapped_successes=sum(bool(r["other_mm"]<15) for r in rows),
                 median_error_mm=float(np.median(mm)),p95_error_mm=float(np.percentile(mm,95)),
                 max_error_mm=float(max(mm)),mujoco=mj.__version__,
                 source=(ROOT/'sources/so101-commit.txt').read_text().strip())
    print(json.dumps(summary,indent=2))
    (out/'trials.json').write_text(json.dumps(rows,indent=1)+'\n')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'runs/so101')
    ap.add_argument('--seed',type=int,default=9)
    a=ap.parse_args()
    run(a.out,seed=a.seed)

