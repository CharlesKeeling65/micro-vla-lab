"""No model downloads needed for these checkpoint accounting tests."""
import numpy as np
import pytest

from scripts.preserve import digest,freeze,rate
from scripts.training_report import segments,trace,pair,FINGERPRINTS

CFG=dict(batch=128,steps=400000,warmup=4000,lr=.0001,log_every=2,val_every=2)


def log(start,end):
    s=[dict(start_step=start,stop_step=end,cache_slice=16,workers=2)]
    for i in range(start+1,end+1):
        t=3*(i-start)
        s.append(dict(step=i,elapsed=t,peak_mib=1500.,anchors_per_second=128/3,
                      train_l1=.5,lr=CFG['lr']*rate(i,CFG),in_sample_l1=.51))
    return s


def test_rollback_removes_stale_log_entries():
    lines=[dict(step=0,effective_batch=128,contrastive_batch=128,total_parameters=10451952,in_sample_l1=1)]
    tail=log(2,6)
    tail[1]['train_l1']=.1
    parts,data=segments(lines+log(0,4)+tail,CFG,6)
    assert [s['stop'] for s in parts]==[2,6]
    assert data[3]['train_l1']==.1 and sum(s['seconds'] for s in parts)==18
    tail[-1]['lr']=0.
    with pytest.raises(AssertionError):
        segments(lines+log(0,4)+tail,CFG,6)


def test_freeze_is_a_separate_copy_and_refuses_conflicts(tmp_path):
    a,b=tmp_path/'resume.pt',tmp_path/'frozen.pt'
    a.write_bytes(b'123')
    freeze(a,b,digest(a))
    freeze(a,b,digest(a))
    a.write_bytes(b'456')
    with pytest.raises(ValueError):
        freeze(a,b,digest(a))
    assert b.read_bytes()==b'123'


def test_unequal_start_hashes_and_legacy_records():
    keys=[('goal',0,i) for i in range(3)]
    x={k:dict(language='x',success=k[-1]==0,initial=dict.fromkeys(FINGERPRINTS,'a')) for k in keys}
    y={k:dict(language='x',success=k[-1]!=0,initial=dict.fromkeys(FINGERPRINTS,'a')) for k in keys}
    y[keys[1]]['initial']['nullspace']='b'
    del y[keys[2]]['initial']
    stats=pair(x,y)
    assert stats['comparable']==2 and stats['by_id']['b_only']==2
    assert stats['identical_initial']['n']==1 and stats['identical_initial']['delta_b_minus_a']==-1
    assert stats['matching']['nullspace']==1
    assert pair(x,{keys[0]:y[keys[0]]},True)['by_id']['n']==1


def test_trace_clipping_and_hidden_mismatch(tmp_path):
    import hashlib
    name='ten_00_00'
    (tmp_path/(name+'.mp4')).write_bytes(b'x'*1123)
    s=np.ones((18,8),np.float32)
    im=np.zeros((2,2,256,256,3),np.uint8)
    y=np.zeros((2,16,7),np.float32)
    y[0,0,0]=1.25
    y[0,1,-1]=-.01
    sent=np.zeros((18,7))
    sent[0,0]=1.
    sent[:,-1]=1.
    sent[1,-1]=-1.
    h=hashlib.sha256(s[0].tobytes()+im[0].tobytes()).hexdigest()
    row=dict(video=name+'.mp4',suite='ten',task=0,language='demo',steps=18,queries=2,
             initial=dict(settled_observation=h))
    def store():
        np.savez(tmp_path/(name+'.npz'),text='demo',states=s,rgb_at_replans=im,
                 predictions=y,executed=sent)
    store()
    trace(tmp_path,row)
    sent[-1,5]=.125
    store()
    with pytest.raises(AssertionError):
        trace(tmp_path,row)

def test_restore_uses_fixed_copy_and_fails_closed(tmp_path,monkeypatch):
    import json
    from scripts import preserve
    origin=tmp_path/'original'
    origin.mkdir()
    (origin/'config.json').write_text('{}')
    snapshot=origin/'resume_040000.pt'
    policy=origin/'step_040000.pt'
    snapshot.write_bytes(b'saved')
    policy.write_bytes(b'inference')
    (origin/'resume.pt').write_bytes(b'different later step')
    info=dict(step=40000,policy_sha256=digest(policy),resume_sha256=digest(snapshot),next_examples={'count':2})
    snapshot.with_suffix('.json').write_text(json.dumps(info))
    monkeypatch.setattr(preserve,'inspect',lambda folder,step:info)
    dest=tmp_path/'copy'
    preserve.restore_snapshot(origin,dest,info)
    assert (dest/'resume.pt').read_bytes()==b'saved'
    assert not snapshot.samefile(dest/'resume.pt')
    assert not policy.samefile(dest/policy.name)
    (dest/'resume.pt').write_bytes(b'future')
    assert snapshot.read_bytes()==b'saved'
    with pytest.raises(FileExistsError):
        preserve.restore_snapshot(origin,dest,info)
    assert (dest/'resume.pt').read_bytes()==b'future'
    snapshot.write_bytes(b'broken')
    with pytest.raises(ValueError):
        preserve.restore_snapshot(origin,tmp_path/'bad',info)
    assert not (tmp_path/'bad').exists()

def test_extra_snapshot_works_between_regular_steps(tmp_path,monkeypatch):
    """Exercise real saving, logging and validation on a scalar toy, without a GPU or real data."""
    import json
    import sys
    import torch
    from types import SimpleNamespace
    from scripts import train
    from microvla.model import Recipe

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vision=torch.nn.Module()
            self.vision.vit=torch.nn.Linear(1,1)
            self.head=torch.nn.Linear(1,1)
            self.recipe=Recipe(variant='paper')
            self.cond_dim=1
            self.action_mean,self.action_std=torch.zeros(7),torch.ones(7)

        def embed(self,x):
            return torch.ones(1,1)

    def loss(net,aux,b,table,dev,*args):
        pred=net.head(net.vision.vit(b['x']))
        return pred.square().mean(),torch.tensor(0.)

    monkeypatch.setattr(train,'Index',lambda:SimpleNamespace(labels=['mock']))
    monkeypatch.setattr(train,'Examples',lambda idx,n,**kw:[dict(x=torch.ones(1),mask=torch.ones(1))]*n)
    monkeypatch.setattr(train,'initialize',lambda idx,split:Toy())
    monkeypatch.setattr(train,'batch_loss',loss)
    args=['train.py','--steps','8','--batch','2','--out',str(tmp_path),'--mode','bc','--device','cpu',
          '--workers','0','--val-size','2','--keep-every','4','--save-every','4','--stop-at','6']
    monkeypatch.setattr(sys,'argv',[*args,'--keep-at','0'])
    with pytest.raises(SystemExit):
        train.parse_args()
    monkeypatch.setattr(sys,'argv',[*args,'--keep-at','3'])
    train.run(train.parse_args())
    assert {p.name for p in tmp_path.glob('step_*.pt')}=={'step_000003.pt','step_000004.pt'}
    early=torch.load(tmp_path/'step_000003.pt',weights_only=True)
    final=torch.load(tmp_path/'resume.pt',weights_only=True)
    assert early['step']==3 and final['step']==6 and 'optim' not in early
    assert 'keep_at' not in early['training'] and early['training']==final['training']
    logged=[json.loads(v) for v in (tmp_path/'metrics.jsonl').read_text().splitlines()]
    assert [r['step'] for r in logged if 'val_l1' in r]==[0,3,6]


def test_movie_count_and_camera_order():
    from scripts.replay_audit import compare_frames
    refs=np.zeros((2,2,256,256,3),np.uint8)
    refs[0,1]=117
    refs[1,0]=34
    refs[1,1]=222
    first,last=(np.hstack(row).tobytes() for row in refs)
    clip=[first]*16+[last]*2
    error=compare_frames(clip,refs,17)
    np.testing.assert_array_equal(error[:,0],0.)
    with pytest.raises(ValueError,match='frames'):
        compare_frames(clip[:-1],refs,17)
    with pytest.raises(ValueError,match='views'):
        compare_frames(clip,refs[:,::-1],17)
    with pytest.raises(ValueError,match='t=16'):
        compare_frames([first]*18,refs,17)
