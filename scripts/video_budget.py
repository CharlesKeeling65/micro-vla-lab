"""Cross-budget scores in fixed units, audited against the SO-101 demo files.

The 160-episode scaling below is strictly post-hoc evaluation. Each lower-budget
head is trained with its own, nested training-only statistics.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from hardware.fruit_data import COMMIT, FRUITS, metadata, demo, offsets
from hardware.video_probe import BUDGETS, BUDGET_PLAN, MODES, SEEDS, training_ids
from scripts.prepare_sources import digest
from scripts.fruit_report import data, estimate, metric
from scripts.video_report import PAIRS

SOURCE={16:'video_b16',40:'video_b40',160:'video_probe'}


def stats(rows,selected):
    samples=[]
    anchors=0
    for i in selected:
        s,t,v=offsets(*demo(rows[i]))
        samples.append(t[v])
        anchors+=len(s)
    a=np.concatenate(samples).astype(float)
    return a.mean(0),a.std(0).clip(1.e-5),anchors,len(a)


def evaluate(root,out):
    assert digest(BUDGET_PLAN)==BUDGET_PLAN.with_suffix('.sha256').read_text().split()[0]
    eps=metadata()
    test,fruit,state,truth,mask=data()
    ids=np.unique(test)
    labels=np.array([fruit[test==e][0] for e in ids])
    counts=np.array([mask[test==e].sum() for e in ids])
    normalization=stats(eps,training_ids(eps,160))[1]
    groups={}
    paired={}
    csvrows=[]
    manifest={}
    earlier=set()
    by_ep={}
    for n,where in SOURCE.items():
        subset=training_ids(eps,n)
        assert earlier<set(subset) and set(ids).isdisjoint(subset)
        earlier=set(subset)
        mu,scale,anchors,steps=stats(eps,subset)
        verified=root/'analysis'/f'{where}.json'
        one=json.loads(verified.read_text())
        assert one['episodes']==subset and one['budget']==n and one['train_anchors']==anchors
        assert one['heldout_anchors']==len(test) and one['valid_steps']==int(mask.sum())
        g=groups[n]=dict(episodes=subset,count=n,anchors=anchors,valid_steps=steps,
                         report_sha=digest(verified),own_scale=scale.tolist(),methods={})
        for mode in MODES:
            values=[]
            each=[]
            for j,seed in enumerate(SEEDS):
                folder=root/where/f's{seed}'/mode
                summary=folder/'summary.json'
                meta=json.loads(summary.read_text())
                config=meta['config']
                assert config['dataset']==COMMIT and config['episodes']==subset and config['budget_plan']==digest(BUDGET_PLAN)
                assert (config['seed'],config['mode'],config['steps'],config['batch'])==(seed,mode,3000,32)
                assert meta['train']==anchors
                np.testing.assert_allclose(mu,meta['delta_mean'],rtol=1.e-5,atol=2.e-5)
                np.testing.assert_allclose(scale,meta['delta_std'],rtol=1.e-5,atol=2.e-5)
                manifest[f'{n}/{seed}/{mode}']=digest(summary)
                for key in ('model.pt','heldout.npz'):
                    assert digest(folder/key)==meta['artifacts'][key]
                with np.load(folder/'heldout.npz',allow_pickle=False) as z:
                    for k,a in [('truth',truth),('states',state),('ids',test),('labels',fruit),('mask',mask)]:
                        np.testing.assert_array_equal(z[k],a)
                    diff=np.abs(z['correct']-truth)
                    own=(diff[mask]/scale).mean()
                    np.testing.assert_allclose(own,one['scores'][mode]['correct']['each'][j],atol=1.e-6)
                    val=(diff/normalization).mean(2)
                    individual=np.array([val[test==i][mask[test==i]].mean() for i in ids])
                    each.append(individual)
                    fixed=float(val[mask].mean())
                    np.testing.assert_allclose(fixed,np.average(individual,weights=counts))
                    row=dict(fixed_z_mae=fixed,episode_z_mae=float(individual.mean()),
                             own_z_mae=float(own),seconds=float(meta['logs'][-1]['elapsed']))
                    for k,name in enumerate(FRUITS):
                        loc=fruit==k
                        row[name]=float(val[loc][mask[loc]].mean())
                    values.append(row)
                    csvrows.append(dict(n=n,anchors=anchors,mode=mode,seed=seed,**row))
            by_ep[n,mode]=np.stack(each)
            g['methods'][mode]={k:metric([x[k] for x in values]) for k in values[0]}
        paired[n]={}
        for a,b in PAIRS:
            paired[n][f'{b}_vs_{a}']=dict(action=estimate(by_ep[n,a],by_ep[n,b],counts,labels),
                                        episode=estimate(by_ep[n,a],by_ep[n,b],np.ones_like(counts),labels))
    result=dict(groups=groups,contrasts=paired,training_seeds=SEEDS,validation_episodes=ids.tolist(),
                assignment_seed=20261224,common_scale=normalization.tolist(),runs=len(manifest),
                summaries=manifest,plan=digest(BUDGET_PLAN))
    assert len(manifest)==len(csvrows)==90
    out.parent.mkdir(exist_ok=True,parents=True)
    out.with_suffix('.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    with out.with_suffix('.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=csvrows[0].keys())
        writer.writeheader()
        writer.writerows(csvrows)
    np.savez(out.with_suffix('.npz'),episode=ids,fruit=labels,valid=counts,seeds=SEEDS,
             **{f'{n}_{mode}':value for (n,mode),value in by_ep.items()})
    for mode in MODES:
        print(f'{mode:10}',*(round(groups[n]['methods'][mode]['fixed_z_mae']['mean'],6) for n in SOURCE))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('runs'))
    p.add_argument('--out',type=Path,default=Path('runs/analysis/video_budget'))
    a=p.parse_args()
    evaluate(a.root,a.out)
