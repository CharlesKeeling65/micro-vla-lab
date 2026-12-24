"""Reuse 0-4, separately audit 5-49, then combine 50 starts for each frozen model.
See references/extended-plan.md. Original small-sample directories stay intact.
"""
import argparse
import csv
import itertools
import json
from pathlib import Path
import os
import numpy as np
from scripts.compare import read
from scripts.summarize import report,SUITES
from scripts.frozen_report import training,check_evaluation,paired,sha,KEYS,SEEDS

METHODS=('bc','temporal','jepa')
PLAN=Path('references/extended-plan.md')
PAIRS=(('bc','temporal'),('bc','jepa'),('temporal','jepa'))
SLICES={'first5':slice(None,5),'added45':slice(5,None),'all':slice(None)}
STARTS=list(itertools.product(SUITES,range(10),range(50)))


def same_copy(src,dest):
    if not dest.is_file():
        tmp=dest.with_name(dest.name+f'.{os.getpid()}.tmp')
        tmp.write_bytes(src.read_bytes())
        tmp.replace(dest)
    assert dest.read_bytes()==src.read_bytes(),f'Mismatch between {src} and {dest}'


def prepare(a,seed,method,copy):
    tag=f's{seed}/{method}'
    src=a.original/tag
    dst=a.root/tag
    meta=training(a.train/tag,seed,method)
    proto,_=check_evaluation(src,meta)
    if copy:
        dst.mkdir(parents=True,exist_ok=True)
        same_copy(src/'protocol.json',dst/'protocol.json')
        for source in src.glob('*_[0-9][0-9]_[0-9][0-9].json'):
            same_copy(source,dst/source.name)
        assert len(read(dst))>=200
        return
    res=report(dst)
    assert res==json.loads((dst/'summary.json').read_text()) and res['complete_2000']
    assert res['protocol']==json.loads((src/'protocol.json').read_text())
    assert res['protocol']['checkpoint_sha256']==meta['model_sha256']
    for p in src.glob('*_[0-9][0-9]_[0-9][0-9].json'):
        assert p.read_bytes()==(dst/p.name).read_bytes()
    rows=read(dst)
    assert set(rows)==set(STARTS) and len(rows)==2000
    return proto,[rows[k] for k in STARTS]


def summarize_scores(scores,fingerprints):
    groups,comparisons={},{}
    assert scores.keys()==fingerprints.keys()==set(METHODS)
    for key,x in scores.items():
        assert x.ndim==4 and x.shape[1:3]==(4,10)
        assert fingerprints[key].shape==x.shape+(3,)
        assert np.isin(x,[0,1]).all()
        groups[key]=dict(episodes=x.size,successes=int(x.sum()),rate=float(x.mean()),
                         by_seed=x.sum((1,2,3)).tolist(),
                         by_suite=dict(zip(SUITES,x.sum((0,2,3)).tolist())))
    for left,right in PAIRS:
        match=fingerprints[left]==fingerprints[right]
        comparisons[f'{right}_minus_{left}']=dict(
            left=left,right=right,
            individual={k:int(match[...,j].sum()) for j,k in enumerate(KEYS)},
            by_id=paired(scores[left],scores[right]),
            matched=paired(scores[left],scores[right],match.all(-1)))
    return dict(groups=groups,pairs=comparisons)


def build(a):
    verify=sha(PLAN)
    assert Path('references/extended-plan.sha256').read_text().split()[0]==verify
    if a.prepare is not None:
        s,m=a.prepare
        assert int(s) in SEEDS and m in METHODS
        return prepare(a,int(s),m,True)
    assert a.seeds and tuple(a.seeds)==SEEDS[:len(a.seeds)]
    if len(a.seeds)!=len(SEEDS) and a.out.name=='extended':
        raise ValueError('Name a separate --out for partial results')
    first=labels=None
    keys,flags,records={}, {}, []
    for mode in METHODS:
        signatures=[]
        wins=[]
        for seed in a.seeds:
            proto,rows=prepare(a,seed,mode,False)
            texts=[r['language'] for r in rows]
            if first is None:
                first,labels=proto,texts
            assert proto==first and texts==labels
            signatures.append([tuple(r['initial'][k] for k in KEYS) for r in rows])
            wins.append([int(r['success']) for r in rows])
            for r in rows:
                records.append(dict(seed=seed,mode=mode,reused=int(r['episode']<5),
                     **{k:r[k] for k in ('suite','task','episode','success','steps','queries')},
                     **r['initial']))
        flags[mode]=np.array(wins,dtype=np.int8).reshape(len(a.seeds),4,10,50)
        keys[mode]=np.array(signatures).reshape(len(a.seeds),4,10,50,3)
    data=dict(analysis='frozen extension, 5 reused + 45 additional starts per task',
              seeds=a.seeds,plan=verify,protocol=first,rows=len(records),
              reused=sum(r['reused'] for r in records))
    for name,sl in SLICES.items():
        data[name]=summarize_scores({k:v[...,sl] for k,v in flags.items()},
                                    {k:v[...,sl,:] for k,v in keys.items()})
        print(name,[(k,v['successes'],v['episodes']) for k,v in data[name]['groups'].items()])
    assert data['rows']==len(a.seeds)*3*2000 and data['reused']==data['rows']//10
    if len(a.seeds)==len(SEEDS):
        old=json.loads(a.primary.read_text())['groups']
        for mode in METHODS:
            for key in ['successes','episodes','by_seed','by_suite','rate']:
                assert old[mode][key]==data['first5']['groups'][mode][key]
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.with_suffix('.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    with a.out.with_suffix('.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('runs/frozen_extended'))
    p.add_argument('--train',type=Path,default=Path('runs/frozen'))
    p.add_argument('--original',type=Path,default=Path('runs/frozen_eval'))
    p.add_argument('--prepare',nargs=2,metavar=('SEED','METHOD'))
    p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    p.add_argument('--primary',type=Path,default=Path('runs/analysis/frozen.json'))
    p.add_argument('--out',type=Path,default=Path('runs/analysis/extended'))
    build(p.parse_args())
