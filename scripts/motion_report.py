"""Recompute all 36 paired history heads in a common unit. Never pool frames as IID."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from hardware import motion_probe as motion
from hardware.fruit_data import COMMIT, FRUITS, JOINTS, metadata, demo, offsets
from hardware.video_probe import training_ids, SEEDS
from microvla.data import ROOT
from scripts.prepare_sources import digest
from scripts.fruit_report import data, estimate, metric
from scripts.video_budget import SOURCE, stats

PAIRS=[
    ('theia','theia_q'),('blind','blind_q'),('image224','image224_q'),('clip224','clip224_q'),
    ('theia_q','clip224'),('image224_q','clip224_q'),('blind_q','theia_q'),
    ('theia_q','clip224_q'),('image224','clip224')]


def read(path):
    return json.loads(path.read_text())


def check(folder):
    d=read(folder/'summary.json')
    for f,sha in d['artifacts'].items():
        assert digest(folder/f)==sha
    return d


def difference(e):
    s,_=demo(e)
    # Independent recomputation from the original frame grid, not the tensor cache.
    frames=np.arange(0,len(s),4)
    return np.hstack([s[frames]-s[np.clip(frames-lag,0,None)] for lag in [4,8,12]])


def assess(pred,truth,mask,denom,ids,unique,fruit):
    assert pred.shape==truth.shape and np.isfinite(pred).all()
    err=np.abs(pred.astype(np.float64)-truth)/denom
    score=err.mean(-1)
    av=np.array([score[ids==i][mask[ids==i]].mean() for i in unique])
    k=np.arange(mask.shape[1])
    fields=dict(correct=float(score[mask].mean()),episode=float(av.mean()),
                first=float(score[:,0].mean()),last=float(score[mask[:,15],15].mean()))
    for label,cols in [('steps_1_4',k<4),('steps_5_8',(k>=4)&(k<8)),('steps_9_16',k>=8)]:
        fields[label]=float(score[mask&cols].mean())
    for j,name in enumerate(JOINTS):
        fields[name]=float(err[:,:,j][mask].mean())
    for j,name in enumerate(FRUITS):
        fields[name]=float(score[mask&(fruit[:,None]==j)].mean())
    return av,fields


def build(base,root,out):
    manifest={}
    plan=digest(motion.PLAN)
    assert plan==motion.PLAN.with_suffix('.sha256').read_text().split()[0]
    rows=metadata()
    ids,fruit,_,truth,mask=data()
    unique=np.unique(ids)
    assert len(unique)==40 and len(ids)==2463 and int(mask.sum())==38160
    counts=np.array([mask[ids==i].sum() for i in unique])
    labels=np.array([fruit[ids==i][0] for i in unique])
    scales=stats(rows,training_ids(rows,160))[1]
    prior=read(root/'analysis/video_budget.json')
    np.testing.assert_array_equal(prior['common_scale'],scales)
    test_changes=np.concatenate([difference(rows[i]) for i in unique])
    groups={}
    contrasts={}
    csvrows=[]
    arrays={}
    compact=[]
    for n,where in SOURCE.items():
        episodes=training_ids(rows,n)
        assert set(episodes).isdisjoint(unique)
        shifts=np.concatenate([difference(rows[i]) for i in episodes]).astype(float)
        mean,sd=shifts.mean(0),shifts.std(0).clip(1.e-5)
        _,train_scale,anchors,_=stats(rows,episodes)
        assert len(shifts)==anchors
        groups[n]={}
        by_ep={}
        for key in motion.MODES:
            for added in [False,True]:
                mode=key+'_q' if added else key
                samples=[]
                percase={}
                for j,seed in enumerate(SEEDS):
                    ref=root/where/f's{seed}'/key
                    baseline=check(ref)
                    folder=base/f'b{n}'/f's{seed}'/key if added else ref
                    doc=check(folder)
                    if added:
                        manifest[f'b{n}/s{seed}/{key}']=digest(folder/'summary.json')
                        cfg=doc['config']
                        assert cfg['episodes']==episodes and cfg['budget']==n and cfg['plan']==plan
                        assert cfg['source']==COMMIT and cfg['implementation']==digest(Path(motion.__file__))
                        assert cfg['prior']==digest(ref/'summary.json') and doc['training_anchors']==len(shifts)
                        assert cfg['draws']==baseline['config']['draws'] and cfg['init']==baseline['config']['head']
                        assert cfg['threads']==4 and cfg['device']=='cpu' and cfg['steps']==3000 and cfg['mode']==key
                        assert cfg['seed']==seed and cfg['batch']==32 and doc['params']==490848
                        assert doc['logs'][-1]['step']==3000 and np.isclose(doc['logs'][-1]['lr'],.0001)
                        np.testing.assert_allclose(doc['motion_mean'],mean,rtol=1e-5,atol=3e-6)
                        np.testing.assert_allclose(doc['motion_std'],sd,rtol=1e-5,atol=3e-6)
                        if key=='blind':
                            assert doc['compact']['params']==97632 and doc['compact']['max_abs']<.001
                            compact.append(doc['compact'])
                    with np.load(folder/'heldout.npz',allow_pickle=False) as y:
                        for k,raw in [('ids',ids),('mask',mask),('truth',truth)]:
                            np.testing.assert_array_equal(y[k],raw)
                        if added:
                            np.testing.assert_allclose(y['motion'],(test_changes-mean)/sd,rtol=1.e-5,atol=2.e-5)
                        cases=motion.CASES if added else ('correct','wrong_image','wrong_text')
                        values={}
                        for case in cases:
                            pred=y[case]
                            own=float((np.abs(pred-truth)/train_scale)[mask].mean())
                            expected=doc['scores'][case] if added else doc['scores'][case]['z_mae']
                            np.testing.assert_allclose(own,expected,atol=2.e-6)
                            arr,stats_row=assess(pred,truth,mask,scales,ids,unique,fruit)
                            percase.setdefault(case,[]).append(arr)
                            if case=='correct':
                                values.update(stats_row)
                                if not added:
                                    fixed=prior['groups'][str(n)]['methods'][key]['fixed_z_mae']['each'][j]
                                    np.testing.assert_allclose(fixed,stats_row['correct'],atol=2.e-6)
                            else:
                                values[case]=stats_row['correct']
                        if key=='blind':
                            np.testing.assert_array_equal(y['wrong_image'],y['correct'])
                    samples.append(values)
                    csvrows.append(dict(n=n,mode=mode,seed=seed,**values))
                groups[n][mode]={k:metric([x[k] for x in samples]) for k in samples[0]}
                for case,seq in percase.items():
                    arrays[f'{n}_{mode}_{case}']=np.stack(seq)
                by_ep[mode]=np.stack(percase['correct'])
        contrasts[n]={}
        for a,b in PAIRS:
            contrasts[n][b+'_vs_'+a]=dict(action=estimate(by_ep[a],by_ep[b],counts,labels),
                          episode=estimate(by_ep[a],by_ep[b],np.ones_like(counts),labels))
        print('episodes',n,*(f'{k}={row["correct"]["mean"]:.5f}' for k,row in groups[n].items()))
    assert len(manifest)==36 and len(csvrows)==72 and len(compact)==9
    result=dict(groups=groups,contrasts=contrasts,manifest=manifest,old=36,added=36,plan=plan,
                compact=compact,seeds=SEEDS,heldout=unique.tolist(),common_scale=scales.tolist(),
                method='fixed training (n=160) per-joint scale for reporting only. Positive gain favors first named method.')
    out.parent.mkdir(exist_ok=True,parents=True)
    out.with_suffix('.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    with out.with_suffix('.csv').open('w',newline='') as f:
        order=list(dict.fromkeys(k for row in csvrows for k in row))
        writer=csv.DictWriter(f,fieldnames=order)
        writer.writeheader()
        writer.writerows(csvrows)
    np.savez(out.with_suffix('.npz'),ids=unique,counts=counts,labels=labels,**arrays)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=motion.BASE)
    p.add_argument('--root',type=Path,default=ROOT/'runs')
    p.add_argument('--out',type=Path,default=ROOT/'runs/analysis/motion')
    a=p.parse_args()
    build(a.base,a.root,a.out)
