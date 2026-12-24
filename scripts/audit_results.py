"""Audit the published-weight rollouts, calibration diagnostics, and paired perturbations."""
from pathlib import Path
import csv
import json
import numpy as np
from scripts.summarize import report,SUITES
from microvla.model import SEQ_SHA,BIG_SHA,ROOT
from microvla.edge import digest
from microvla.indexed import MODES


def read(path):
    return json.loads(Path(path).read_text())


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def compare_drawer():
    rows=[]
    with np.load(ROOT/'runs/replay_order/goal_00_12.npz') as a,np.load(ROOT/'runs/reset_sequential/goal_00_12.npz') as b:
        for i in range(min(len(a['rgb_at_replans']),len(b['rgb_at_replans']))):
            t=i*16
            x,y=a['rgb_at_replans'][i],b['rgb_at_replans'][i]
            d=np.abs(x.astype(float)-y)
            s=np.abs(a['states'][t]-b['states'][t])
            u=np.abs(a['predictions'][i]-b['predictions'][i])
            rows.append(dict(t=t,changed_rgb_channel_values=int((d!=0).sum()),max_pixel_abs=int(d.max()),
                             mean_pixel_abs=float(d.mean()),state_max_abs=float(s.max()),chunk_max_abs=float(u.max())))
    return rows


def language():
    base=ROOT/'weights/seqgru/results'
    normal,swap=[read(base/f'lang_{k}_ept10.json') for k in ['correct','roleswap']]
    def tasks(doc):
        return {(t['suite'],t['task_index']):t for t in doc['per_task']}
    a,b=tasks(normal),tasks(swap)
    assert set(b)<=set(a)
    return dict(matched_tasks=len(b),correct=sum(a[k]['successes'] for k in b),
                swap=sum(b[k]['successes'] for k in b),n=sum(t['n_episodes'] for t in b.values()),
                correct_full=normal['overall'])


def main():
    base=ROOT/'runs'
    dest=base/'analysis'
    dest.mkdir(exist_ok=True)
    rows={}
    total=0
    for name in ('full','seq_nocrop','big','big_nocrop'):
        s=report(base/name)
        assert s==read(base/name/'summary.json') and s['complete_2000']
        p=s['protocol']
        assert p['crop']==(1 if 'nocrop' in name else .9)
        assert p['checkpoint_sha256']==(BIG_SHA if name.startswith('big') else SEQ_SHA)
        assert not p['sparse_render'] and p['max_steps']==600 and p['execute']==16 and p['settle']==10
        total+=s['overall']['episodes']
        for t in s['per_task']:
            key=(t['suite'],t['task_index'])
            r=rows.setdefault(key,dict(suite=key[0],task=key[1],prompt=t['language']))
            assert r['prompt']==t['language'] and t['episodes']==50
            r[name+'_wins_out_of_50']=t['successes']
    assert len(rows)==40
    write_csv(dest/'tasks.csv',[rows[k] for k in sorted(rows,key=lambda k:(SUITES.index(k[0]),k[1]))])
    write_csv(dest/'drawer.csv',compare_drawer())
    grid=[]
    valid=None
    for key in MODES:
        a=read(base/'grid'/key/'model.heldout.json')
        b=report(base/'grid_eval'/key)
        assert a['checkpoint_sha256']==digest(base/'grid'/key/'model.pt')==b['protocol']['checkpoint_sha256']
        assert a['episodes']==120 and a['update']==2000 and b['overall']['episodes']==40
        assert a['overall']['frames']==19913 and a['overall']['valid_steps']==304208
        if valid is None:
            valid=set(a['per_episode'])
        assert valid==set(a['per_episode'])
        grid.append(dict(mode=key,frames=a['overall']['frames'],z_l1=a['overall']['z_l1'],
                         macro_episode_z_l1=a['macro_episode_z_l1'],sign_acc=a['overall']['sign_acc'],
                         success=b['overall']['successes'],denominator=b['overall']['episodes'],
                         sha256=a['checkpoint_sha256']))
    write_csv(dest/'grid.csv',grid)
    summary=dict(published_rollouts=total,grid=len(grid),matched_author_language=language())
    (dest/'audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)


if __name__=='__main__':
    main()
