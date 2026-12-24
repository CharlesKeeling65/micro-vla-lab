"""Post-hoc diagnostics for the conditional future predictor. No actions are executed.
Replace control prefixes by ones drawn from other episodes, without changing the observed features.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from microvla.predictive import Auxiliary,spatial_target,future_indices,RESIDUAL
from hardware.fruit_data import metadata,STRIDE,TEXT
from hardware.fruit_train import RecordedJointPolicy,arrays


def other_episode(ids,episode,label,same_fruit=False):
    subset=torch.empty_like(ids)
    buckets=label[ids] if same_fruit else torch.zeros_like(ids)
    for value in torch.unique(buckets):
        mask=buckets==value
        subset[mask]=ids[mask].roll(int(mask.sum())//2)
    if not torch.equal(ids.sort().values,subset.sort().values) or (episode[ids]==episode[subset]).any():
        raise ValueError('Could not find cross-episode shift')
    if same_fruit:
        assert torch.equal(label[ids],label[subset])
    return subset


@torch.inference_mode()
def run(folder,out):
    torch.set_num_threads(4)
    rows=[e for e in metadata() if e['val']]
    features,state,delta,mask,val,label,ep=arrays(rows)
    raw=torch.cat([spatial_target(x) for x in features.split(32)])
    assert bool(val.all()) and len(features)==2463
    seeds=(9,17,29,41,63)
    result={}
    for mode in ['jepa_ac','jepa_ac_res']:
        runs=[]
        for seed in seeds:
            p=folder/f's{seed}'/mode
            summary=json.loads((p/'summary.json').read_text())
            stored=torch.load(p/'model.pt',map_location='cpu',weights_only=True)
            record=torch.load(p/'auxiliary.pt',map_location='cpu',weights_only=True)
            m=RecordedJointPolicy()
            m.load_state_dict(stored['state'],strict=True)
            m.action_mean.copy_(torch.tensor(stored['mean']))
            m.action_std.copy_(torch.tensor(stored['std']))
            m.eval()
            gap=record['gap']
            assert gap==8 and record['mode']==mode
            aux=Auxiliary(mode,gap=gap).eval()
            aux.load_state_dict(record['aux'],strict=True)
            latent=(raw-record['mean'])/record['std']
            nxt,good=future_indices(torch.arange(len(ep)),ep,gap//STRIDE)
            ix=torch.where(good)[0]
            assert mask[ix,:gap].all()
            y=m.normalize(delta)
            table=m.embed(TEXT)
            cond=torch.cat([m.condition(features[group].float(),table[label[group]],state[group])
                            for group in ix.split(32)])
            pred=torch.cat([m.head(h,m.recipe) for h in cond.split(32)])
            method=dict(expert=y[ix],policy=pred,adjacent=y[ix.roll(1)],
                        other_episode=y[other_episode(ix,ep,label)],
                        same_fruit_other_episode=y[other_episode(ix,ep,label,True)],
                        hold=m.normalize(torch.zeros_like(y[ix])))
            z=latent[ix]
            target=latent[nxt[ix]]
            metrics={}
            for name,actions in {**method,'copy':None}.items():
                if actions is None:
                    estimate=z
                else:
                    estimate=torch.cat([aux.predict(h,u) for h,u in zip(cond.split(32),actions.split(32))])
                    if mode in RESIDUAL:
                        estimate=estimate+z
                err=(estimate-target).abs().reshape(len(ix),2,-1).mean(2)
                metrics[name]=dict(average=float(err.mean()),front=float(err[:,0].mean()),wrist=float(err[:,1].mean()))
            prev=summary['forecast']['predictor_z_mae']
            for f,t in [('expert','expert'),('policy','policy'),('adjacent','permuted')]:
                np.testing.assert_allclose(metrics[f]['average'],prev[t],atol=2e-6)
            runs.append(metrics)
            print(mode,seed,[round(v['average'],5) for v in metrics.values()],flush=True)
        result[mode]=dict(seeds=seeds,runs=runs,means={
            k:{c:float(np.mean([r[k][c] for r in runs])) for c in metrics[k]} for k in metrics})
    report=dict(episodes=len(rows),pairs=len(ix),adjacent_same_episode=float((ep[ix]==ep[ix.roll(1)]).float().mean()),
                note='Post-hoc cross-episode controls. Actual observed expert future held fixed. Not a counterfactual ground truth.',
                models=result)
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--folder',type=Path,default=Path('runs/fruit_compare'))
    ap.add_argument('--out',type=Path,default=Path('runs/analysis/fruit_forecast.json'))
    a=ap.parse_args()
    run(a.folder,a.out)
