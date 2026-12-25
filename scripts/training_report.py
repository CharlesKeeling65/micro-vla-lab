"""Audit the independently trained paper-style ATC model and fixed LIBERO checks.

Every full evaluation and sparse check is tied to the digest of a specific inference
snapshot. Use --through for complete prefixes; incomplete comparisons cannot pass.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import re

import numpy as np
import torch

from microvla.data import ROOT
from scripts.compare import read, scores
from scripts.summarize import report, SUITES
from scripts.preserve import digest, rate, inspect

STEPS=(1500,*range(5000,40001,5000))
FULL={25000:'local25',35000:'local_final',40000:'local40'}
PLAN=ROOT/'references/local-eval-plan.md'
FINGERPRINTS=('init_file_state','nullspace','settled_observation')


def file(p):
    return json.loads(p.read_text())


def segments(lines,cfg,through):
    # On recovery discard observations beyond the actual saved step, then resume.
    data={}
    chunks=[]
    start=None
    active=False
    for row in lines:
        if 'start_step' in row:
            start=row['start_step']
            assert 0<=start<row['stop_step']<=cfg['steps'] and start in data
            if start>=through:
                break
            data={k:v for k,v in data.items() if k<=start}
            chunks=[c for c in chunks if c['start']<start]
            chunks.append(dict(start=start,slice=row['cache_slice'],blocks=row.get('checkpoint_blocks',0),
                               workers=row['workers']))
            active=True
        elif 'train_l1' in row:
            step=row['step']
            if step>through:
                break
            if not active or step<=max(data):
                raise ValueError('Disordered training log')
            assert step==start+1 or step%cfg['log_every']==0 or 'in_sample_l1' in row
            assert math.isclose(row['lr'],cfg['lr']*rate(step,cfg),rel_tol=1e-10)
            assert all(math.isfinite(v) and v>=0 for v in row.values())
            assert math.isclose(row['anchors_per_second'],(step-start)*cfg['batch']/row['elapsed'])
            assert row['peak_mib']>0
            data[step]=row
        elif row.get('step')==0:
            assert row['effective_batch']==row['contrastive_batch']==cfg['batch']
            assert row['total_parameters']==10451952 and row['in_sample_l1']>0
            data[0]=row
    assert through in data and chunks and chunks[0]['start']==0
    assert all(k in data for k in range(cfg['log_every'],through+1,cfg['log_every']))
    assert all('in_sample_l1' in data[k] for k in range(0,through+1,cfg['val_every']))
    for i,c in enumerate(chunks):
        stop=chunks[i+1]['start'] if i+1<len(chunks) else through
        seq=[v for k,v in data.items() if c['start']<k<=stop]
        assert seq and seq[0]['step']==c['start']+1 and seq[-1]['step']==stop
        assert all(x['elapsed']<y['elapsed'] for x,y in zip(seq,seq[1:]))
        c.update(stop=stop,seconds=seq[-1]['elapsed'],peak_mib=max(v['peak_mib'] for v in seq),
                 anchors_per_second=seq[-1]['anchors_per_second'])
    return chunks,data


def pair(a,b,subset=False):
    if not subset:
        assert set(a)==set(b)
    keys=sorted(set(a)&set(b))
    assert keys and len(keys)==min(len(a),len(b))
    assert all(a[k]['language']==b[k]['language'] for k in keys)
    both=[k for k in keys if 'initial' in a[k] and 'initial' in b[k]]
    matched=[k for k in both if a[k]['initial']==b[k]['initial']]
    def metric(ids):
        return scores([(*k,int(a[k]['success']),int(b[k]['success'])) for k in ids]) if ids else None
    all_ids=metric(keys)
    return dict(by_id=all_ids,comparable=len(both),
                matching={f:sum(a[k]['initial'][f]==b[k]['initial'][f] for k in both) for f in FINGERPRINTS},
                identical_initial=all_ids if matched==keys else metric(matched))


def trace(folder,r):
    p=folder/r['video']
    assert p.name==f"{r['suite']}_{r['task']:02}_00.mp4" and p.is_file() and p.stat().st_size>1000
    with np.load(p.with_suffix('.npz'),allow_pickle=False) as sample:
        n,m=r['steps'],r['queries']
        assert sample['text'].item()==r['language']
        rgb,state=sample['rgb_at_replans'],sample['states']
        assert rgb.shape==(m,2,256,256,3) and rgb.dtype==np.uint8
        assert state.shape==(n,8) and np.isfinite(state).all()
        assert hashlib.sha256(state[0].tobytes()+rgb[0].tobytes()).hexdigest()==r['initial']['settled_observation']
        y=sample['predictions']
        assert y.shape==(m,16,7) and np.isfinite(y).all()
        sent=np.clip(y.reshape(-1,7)[:n],-1.,1.)
        sent[:,6]=np.where(sent[:,6]>=0,1.,-1.)
        assert sample['executed'].shape==(n,7)
        np.testing.assert_array_equal(sample['executed'],sent)


def group(path,sha,recipe,full,reference):
    r=report(path)
    assert r==file(path/'summary.json') and r['complete_2000']==full
    prot=r['protocol']
    assert prot['checkpoint_sha256']==sha and prot['recipe']==recipe
    assert prot['libero_commit']==(ROOT/'sources/libero-commit.txt').read_text().strip()
    assert all(prot[k]==v for k,v in dict(seed=7,max_steps=600,execute=16,settle=10,crop=.9,interp='pil',
                size=256,gripper='sign',instruction='correct',device='cuda',sparse_render=not full,
                reset_order='sequential').items())
    rows=read(path)
    assert set(rows)==set(itertools.product(SUITES,range(10),range(50 if full else 5)))
    for k,v in rows.items():
        assert v['language']==reference[k]['language'] and set(v['initial'])==set(FINGERPRINTS)
        assert all(re.fullmatch('[a-f0-9]{64}',s) for s in v['initial'].values())
        if full and k[-1]==0:
            trace(path,v)
        else:
            assert v['video'] is None
    return (dict(wins=r['overall']['successes'],n=len(rows),queries=r['overall']['queries'],
                 steps=r['overall']['steps'],by_suite=[r['per_suite'][s]['successes'] for s in SUITES],
                 by_task=[sum(rows[s,t,i]['success'] for i in range(50 if full else 5))
                          for s in SUITES for t in range(10)]),rows)


def task_labels():
    """Use the pinned LIBERO task list without needing a second policy or its rollouts."""
    from libero.libero import benchmark
    suite_defs=benchmark.get_benchmark_dict()
    labels={}
    for suite in SUITES:
        bench=suite_defs['libero_'+('10' if suite=='ten' else suite)]()
        for task in range(10):
            text=bench.get_task(task).language
            assert isinstance(text,str) and text.strip()
            for i in range(50):
                labels[suite,task,i]=dict(language=text)
    return labels


def check(through,run,student_only=False):
    train=run/'atc_b128'
    assert digest(PLAN)==PLAN.with_suffix('.sha256').read_text().split()[0]
    cfg=file(train/'config.json')
    assert all(cfg[k]==v for k,v in dict(mode='atc',batch=128,accum=1,split='all',warmup=4000,
                steps=400000,lr=.0001,vision_lr=.00001,window=8,seed=0,temperature=.1,ssl_weight=.2,
                memorize=0,init=None,freeze_vision=False,val_every=2500,val_size=512,log_every=100).items())
    logs=[json.loads(line) for line in (train/'metrics.jsonl').read_text().splitlines()]
    chunks,data=segments(logs,cfg,through)
    if student_only:
        base=task_labels()
    else:
        base=read(run/'full')
        assert len(base)==2000 and sum(x['success'] for x in base.values())==1880
        assert report(run/'full')==file(run/'full/summary.json')
    checks={}
    episodes=[]
    diffs={}
    curve={}
    for step in STEPS:
        if step>through:
            break
        key=f'{step:06}'
        model=train/f'step_{key}.pt'
        pack=torch.load(model,weights_only=True,map_location='cpu')
        assert pack['step']==step and pack['recipe']['variant']=='paper' and pack['training']==cfg
        assert all(torch.isfinite(v).all() for v in pack['model'].values())
        item=dict(step=step,sha256=digest(model),train_l1=data[step]['train_l1'],
                  in_sample_l1=data[step]['in_sample_l1'],info_nce=data[step]['info_nce'])
        curve[key]=item
        for label,folder in [('sparse','checkpoints/s'+key)]+([('full',FULL[step])] if step in FULL else []):
            name=label+key
            item[label],rows=group(run/folder,item['sha256'],pack['recipe'],label=='full',base)
            if label=='full':
                diffs['sparse_to_full_'+key]=pair(checks['sparse'+key],rows,True)
                if not student_only:
                    diffs['seqgru_to_'+key]=pair(base,rows)
            earlier=[t for t in checks if t.startswith(label)]
            if earlier:
                diffs[earlier[-1]+'_to_'+name]=pair(checks[earlier[-1]],rows)
                if label=='full' and len(earlier)>1:
                    diffs[earlier[0]+'_to_'+name]=pair(checks[earlier[0]],rows)
            checks[name]=rows
            for (s,t,i),v in sorted(rows.items()):
                episodes.append(dict(step=step,render=label,suite=s,task=t,episode=i,success=int(v['success']),
                                 steps=v['steps'],queries=v['queries'],**v['initial']))
        print(key,*(f"{k} {item[k]['wins']}/{item[k]['n']}" for k in ('sparse','full') if k in item),flush=True)
    if through==40000:
        recovery=inspect(train,40000)
        assert recovery==file(train/'resume_040000.json')
        assert recovery['policy_sha256']==curve['040000']['sha256']
    summary=dict(through=through,planned=cfg['steps'],anchors=through*cfg['batch'],config=cfg,
                 segments=chunks,elapsed=sum(c['seconds'] for c in chunks),plan_sha256=digest(PLAN),
                 fit=[(k,v['in_sample_l1']) for k,v in data.items() if 'in_sample_l1' in v],
                 curve=curve,pairs=diffs,record_count=len(episodes),resume_checked=through==40000)
    if student_only:
        summary['reference']='libero-tasks-only'
    return summary,episodes


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--through',type=int,choices=STEPS,default=40000)
    p.add_argument('--runs',type=Path,default=ROOT/'runs')
    p.add_argument('--out',type=Path)
    p.add_argument('--student-only',action='store_true',
                   help='Audit a new run against the task list, without the original seqGRU experiment.')
    a=p.parse_args()
    if not __debug__:
        p.error('Do not disable assertions')
    torch.set_num_threads(3)
    out=a.out or a.runs/'analysis'/('training' if a.through==40000 else f'training_{a.through:06}')
    if a.student_only:
        out=a.out or a.runs/'analysis'/f'replication_{a.through:06}'
        if out.stem=='training' or out.stem.startswith('training_'):
            p.error('Choose a separate output for a new simulation series')
    if a.through!=40000 and out.stem=='training':
        p.error('Use a separate name for interim results')
    stats,rows=check(a.through,a.runs,a.student_only)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.with_suffix('.csv').open('w',newline='') as f:
        table=csv.DictWriter(f,fieldnames=rows[0].keys())
        table.writeheader()
        table.writerows(rows)
    out.with_suffix('.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    print('Audited',stats['record_count'],'episodes. Logged training hours:', round(stats['elapsed']/3600,2))
