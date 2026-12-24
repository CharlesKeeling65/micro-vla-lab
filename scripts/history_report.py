"""Verify each closed-loop record and independently replay offline validation for history policies."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from hardware.video_probe import SEEDS, draws, model_id, signature
from microvla.data import ROOT
from scripts.history_train import MODES, Small, OUT, Data, checked_plan, digest
from scripts.history_eval import RESULTS
from scripts.frozen_report import KEYS, paired
from scripts.summarize import SUITES, report
from scripts.compare import read

PAIRS=(('blind','blind_q'),('theia','theia_q'),('blind','theia'),('blind_q','theia_q'),('blind_q','theia'))
STARTS=list(itertools.product(SUITES,range(10),range(5)))


def load(p):
    return json.loads(p.read_text())


@torch.inference_mode()
def training(src,d,mode,seed):
    doc=load(src/'summary.json')
    c=doc['config']
    assert all(digest(src/k)==v for k,v in doc['files'].items())
    assert c['plan']==checked_plan() and c['cache']==d.provenance and c['anchors']==d.key
    assert c['source']==digest(ROOT/'scripts/history_train.py') and c['mode']==mode and c['seed']==seed
    assert (c['steps'],c['batch'],c['threads'],c['lr'],c['lr_end'],c['clip'],c['wd'])==(12000,32,4,.001,.0001,1.,.01)
    assert (doc['train_anchors'],doc['heldout_anchors'],doc['steps'],doc['parameters'])==(63969,5022,76772,506480)
    torch.manual_seed(seed)
    head=Small().eval()
    assert model_id(head)==c['init'] and signature(draws(d.training,seed,12000,32))==c['draws']
    pack=torch.load(src/'model.pt',map_location='cpu',weights_only=True)
    head.load_state_dict(pack['head'],strict=True)
    assert pack['mode']==mode and pack['seed']==seed and pack['steps']==12000 and pack['labels']==d.labels
    for k,(mu,sd) in pack['stats'].items():
        torch.testing.assert_close(mu,d.stats[k][0],rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(sd,d.stats[k][1],rtol=1e-5,atol=1e-6)
    z,s,t,h=d.inputs(mode)
    test=d.test
    pred=torch.cat([head(z[i],s[i],t[i],h[i]) for i in test.split(256)])
    with np.load(src/'valid.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['ids'],d.ep[test].numpy())
        np.testing.assert_array_equal(f['frames'],d.frames[test.numpy()])
        np.testing.assert_allclose(f['predicted_z'],pred.numpy(),rtol=1e-6,atol=1e-6)
    loss=(pred-d.actions[test]).abs().double().mean(-1)
    v=d.mask[test]
    avg=float(loss[v].mean())
    assert abs(avg-doc['validation_z_mae'])<1e-6
    return dict(z_mae=avg,first=float(loss[:,0].mean()),last=float(loss[v[:,-1],-1].mean()),
                head_sha=doc['files']['model.pt'],elapsed=doc['logs'][-1]['seconds'])


def checked_records(path,mode,seed,meta):
    result=report(path)
    assert result==load(path/'summary.json') and result['overall']['episodes']==200
    prot=result['protocol'].copy()
    assert prot.pop('mode')==mode and prot.pop('training_seed')==seed
    assert prot.pop('checkpoint_sha256')==meta['head_sha']
    assert prot['evaluator']==digest(ROOT/'scripts/history_eval.py') and prot['plan']==checked_plan()
    assert prot['renderer']=='Mesa EGL' and prot['device']=='cpu' and prot['sparse_render']
    assert all(prot[k]==v for k,v in dict(train_steps=12000,max_steps=600,execute=16,crop=1.,interp='pil',
               instruction='correct',size=256,reset_order='sequential',seed=7,settle=10,gripper='sign').items())
    rows=read(path)
    assert set(rows)==set(STARTS)
    return prot,[rows[key] for key in STARTS]


def pairs(flags,hashes):
    obj={}
    for a,b in PAIRS:
        good=(hashes[a]==hashes[b]).all(-1)
        obj[b+'_minus_'+a]=dict(left=a,right=b,by_id=paired(flags[a],flags[b]),
                            matched=paired(flags[a],flags[b],good) if good.any() else None)
    return obj


def build(args):
    if not args.seeds or tuple(args.seeds)!=SEEDS[:len(args.seeds)]:
        raise ValueError('Use seeds in the planned order')
    if len(args.seeds)<len(SEEDS) and args.out.stem=='history':
        raise ValueError('Specify a separate output for the interim analysis')
    torch.set_num_threads(4)
    d=Data()
    all_data={}
    flags={}
    fingerprints={}
    csvrows=[]
    protocol=None
    for mode in MODES:
        records=[]
        ids=[]
        items=[]
        for seed in args.seeds:
            tag=f's{seed}/{mode}'
            meta=training(args.train/tag,d,mode,seed)
            settings,rows=checked_records(args.eval/tag,mode,seed,meta)
            texts=[r['language'] for r in rows]
            if protocol is None:
                protocol,common=settings,texts
            assert settings==protocol and texts==common
            items.append(meta)
            records.append([int(r['success']) for r in rows])
            ids.append([[r['initial'][q] for q in KEYS] for r in rows])
            for r in rows:
                csvrows.append(dict(mode=mode,training_seed=seed,z_mae=meta['z_mae'],
                                    **{k:r[k] for k in ('suite','task','episode','success','steps','queries')},**r['initial']))
        x=flags[mode]=np.array(records,np.int8).reshape(-1,4,10,5)
        fingerprints[mode]=np.array(ids).reshape(x.shape+(3,))
        obs=np.array([m['z_mae'] for m in items])
        g=all_data[mode]=dict(offline=items,z_mae=float(obs.mean()),wins=int(x.sum()),n=int(x.size),
                           rate=float(x.mean()),by_seed=x.sum((1,2,3)).tolist(),
                           by_suite=dict(zip(SUITES,x.sum((0,2,3)).tolist())),
                           per_task=x.sum((0,3)).reshape(-1).tolist())
        print(mode,round(g['z_mae'],5),g['wins'],g['n'],g['by_seed'])
    result=dict(groups=all_data,pairs=pairs(flags,fingerprints),seeds=args.seeds,protocol=protocol,
                tasks=common[::5],episodes=len(csvrows),anchors=len(d.test),heldout_episodes=120,
                interpretation='Task-ID controllers on LIBERO. Simulation, not language generalization or a real arm.')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.with_suffix('.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    with args.out.with_suffix('.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=csvrows[0].keys())
        w.writeheader()
        w.writerows(csvrows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',type=Path,default=OUT)
    p.add_argument('--eval',type=Path,default=RESULTS)
    p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=list(SEEDS))
    p.add_argument('--out',type=Path,default=ROOT/'runs/analysis/history')
    build(p.parse_args())
