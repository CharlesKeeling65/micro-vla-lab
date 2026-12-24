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
