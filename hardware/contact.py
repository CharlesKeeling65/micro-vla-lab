"""SO-101 contact mechanics for the lesson. Simulator only. SI units.

Only initial object poses and initial robot joints are set in reset().
From there the simulator sees motor targets only. No attach or scripted cube state.
"""
from functools import lru_cache
from pathlib import Path
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

DIR = Path(__file__).resolve().parents[1]/'vendor/SO-ARM100/Simulation/SO101'
NAMES = ('red','blue')
TEXT = ('place the red cube on the target','place the blue cube on the target')
HOME = np.array([1.05,-.85,.45,.25,0.,.60])
HALF = .0125
GOAL = np.array([.196,.112])
JAW_OPEN, JAW_CLOSED = .60, .17
HIGH, LOW = .072, .015
OFFSET = np.array([.0145,-.00022,-.094])
CLOSED_OFFSET = .003
# Minutes of real servo use, physical force and pinch safety cannot be inferred.
JAW_LIMIT = .40
MOTION = (
    ('approach',1.70),('descend',.84),('grasp',1.30),('lift',.84),
    ('transport',1.40),('lower',.88),('release',1.32),('withdraw',.92))
HORIZON = sum(duration for _,duration in MOTION)


def build():
    xml=(DIR/'so101_new_calib.xml').read_text().replace('meshdir="assets"',f'meshdir="{DIR}/assets"')
    xml=xml.replace('<worldbody>','''<option impratio="5" cone="elliptic"
            timestep="0.002" integrator="implicitfast"/>
          <worldbody>''')
    extra=f"""
        <light pos="0.16 -0.28 1.5" dir="0.10 0.22 -1" diffuse=".72 .72 .72"/>
        <geom name="table" type="plane" size="0 0 .01" rgba=".50 .59 .61 1" pos="0 0 -.001"/>
        <geom name="target" type="cylinder" size=".025 .00015" pos="{GOAL[0]} {GOAL[1]} -.0008"
             rgba=".12 .25 .22 1" contype="0" conaffinity="0"/>
        <camera name="overhead" pos="0.223 0 0.635" xyaxes="1 0 0 0 1 0" fovy="35"/>
        <camera name="shifted" pos="0.238 0 0.635" xyaxes="1 0 0 0 1 0" fovy="35"/>
    """
    for i,color in enumerate(('0.92 0.06 0.04 1','0.04 0.18 0.96 1')):
        extra+=f"""
          <body name="{NAMES[i]}" pos=".22 {-.06+i*.1} {HALF}">
            <freejoint/>
            <geom type="box" name="{NAMES[i]}" size="{HALF} {HALF} {HALF}" mass=".015"
                rgba="{color}" priority="2" solimp=".95 .99 .001" solref=".004 1"
                condim="4" friction="1.3 .002 .0001"/>
          </body>"""
    m=mj.MjModel.from_xml_string(xml.replace('</worldbody>',extra+'</worldbody>'))
    assert m.nq==20 and m.nu==6 and m.nmocap==0 and m.neq==0
    # A lower gripper-only actuator force bound than the official XML. In simulation.
    m.actuator_forcerange[5]=[-JAW_LIMIT,JAW_LIMIT]
    return m


def scenes(seed,n):
    rng=np.random.default_rng(seed)
    result=[]
    while len(result)<n:
        xy=rng.uniform([.181,-.095],[.242,.039],(2,2))
        if np.linalg.norm(xy[0]-xy[1])>.064:
            result.append(xy)
    return np.stack(result)


def reset(m,d,xy,yaws=None):
    mj.mj_resetData(m,d)
    d.qpos[:6]=d.ctrl[:]=HOME
    for j,theta in enumerate((0.,0.) if yaws is None else yaws):
        d.qpos[6+j*7:13+j*7]=[*xy[j],HALF,np.cos(theta/2),0,0,np.sin(theta/2)]
    mj.mj_forward(m,d)
    mj.mj_step(m,d,nstep=100)
    mj.mj_forward(m,d)


def fingertip(d):
    b=d.body('gripper')
    return b.xpos+b.xmat.reshape(3,3)@OFFSET


def joints(angles,jaw):
    pan,lift,elbow=angles
    return np.array([pan,lift,elbow,np.pi/2-lift-elbow,pan+.04868,jaw])


def ik(m,point):
    """Teacher only. Keep gripper vertical with a fixed closing direction."""
    d=mj.MjData(m)
    def residual(v):
        d.qpos[:6]=joints(v,JAW_OPEN)
        mj.mj_forward(m,d)
        return fingertip(d)-point
    sol=least_squares(residual,[0,-.5,.65],gtol=1.e-11)
    if np.linalg.norm(residual(sol.x))>1.e-5:
        raise ValueError('Unreachable teacher point')
    valid(m,joints(sol.x,JAW_OPEN))
    return sol.x.copy()


def valid(m,target):
    lo,hi=m.actuator_ctrlrange.T
    if not np.isfinite(target).all() or np.any(target<lo) or np.any(target>hi):
        raise ValueError('Out of simulation control range')


def teach(m,xy):
    # Each stage predicts the three independent arm coordinates.
    return np.stack([ik(m,np.r_[xy,HIGH]),ik(m,np.r_[xy,LOW]),
                     ik(m,np.r_[xy+[CLOSED_OFFSET,0],LOW])])


@lru_cache(maxsize=4)
def destination(m):
    return ik(m,np.r_[GOAL,HIGH]),ik(m,np.r_[GOAL,.017])


def trajectory(m,poses,close=True):
    high,low,pinch=poses
    dest,place=destination(m)
    q=JAW_CLOSED if close else JAW_OPEN
    steps=[joints(high,JAW_OPEN),joints(low,JAW_OPEN),joints(pinch,q),
           joints(high,q),joints(dest,q),joints(place,q),
           joints(place,JAW_OPEN),joints(dest,JAW_OPEN)]
    for target in steps:
        valid(m,target)
    return steps


def touching(m,d,which):
    name=NAMES[which]
    g=m.geom(name).id
    other=set()
    for a,b in d.contact.geom:
        if a==g or b==g:
            other.add(m.geom_bodyid[b if a==g else a])
    return (m.body('gripper').id in other,m.body('moving_jaw_so101_v1').id in other,
            0 in other)


def run(m,d,xy,which,poses,*,yaws=None,close=True,record=None):
    reset(m,d,xy,yaws)
    target=trajectory(m,poses,close)
    def xyz(j):
        return d.qpos[6+j*7:9+j*7]
    start=xyz(which).copy()
    distractor=xyz(1-which).copy()
    drift=0.
    phases={}
    dt=m.opt.timestep
    elapsed_ticks=0
    for (phase,duration),q in zip(MOTION,target):
        begin=d.ctrl.copy()
        n=round(duration/dt)
        # Interpolate only the robot motor targets. Object velocities and poses
        # for both free cubes are determined by mj_step, including after release.
        u=np.minimum(1.,np.arange(1,n+1)/(.85*n))
        ctrl=begin+np.outer(u**3*(10+u*(-15+6*u)),q-begin)
        for t,c in enumerate(ctrl):
            d.ctrl[:]=c
            mj.mj_step(m,d)
            if (t+1)%5==0:
                drift=max(drift,np.linalg.norm(xyz(1-which)-distractor))
            elapsed_ticks+=1
            if record and elapsed_ticks%20==0:
                record(phase,d)
        mj.mj_forward(m,d)
        a,b,ground=touching(m,d,which)
        phases[phase]=dict(xyz=xyz(which).tolist(),rise_mm=float((xyz(which)[2]-start[2])*1000),
                           jaw=float(d.qpos[5]),both=a and b,arm_contact=a or b,on_table=ground,
                           finger_xyz=fingertip(d).tolist())
    final=phases['withdraw']
    pos_error=float(np.linalg.norm(xyz(which)[:2]-GOAL)*1000)
    v=d.qvel[6+which*6:12+which*6]
    speed,spin=float(np.linalg.norm(v[:3])),float(np.linalg.norm(v[3:]))
    two=phases['grasp']['both']
    lift=two and phases['lift']['both'] and phases['lift']['rise_mm']>=40.
    carry=lift and phases['transport']['both'] and phases['transport']['rise_mm']>=40.
    stable=(final['on_table'] and not final['arm_contact'] and speed<.010 and spin<.1)
    placed=carry and stable and pos_error<25.
    flags=dict(grasp=two,lift=lift,transport=carry,place=placed,success=bool(placed and drift<.010))
    first=next((k for k,v in flags.items() if not v),'ok')
    return dict(**flags,first_missed=first,release_error_mm=pos_error,speed_m_s=speed,spin_rad_s=spin,
                max_other_drift_mm=float(1000*drift),stages=phases)

