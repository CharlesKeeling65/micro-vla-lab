"""Post-hoc shortcut check. Predict change from controls alone, plus a copy skip.

Fit on the frozen policy training episodes. Evaluate on (i) held-out expert
pairs and (ii) the already collected, matched four-action rollouts. No new
hyperparameters are chosen from these two scores.
"""
import json
from pathlib import Path
import time
import numpy as np
import torch
from scripts.branch_report import prepare,CASES,distance,VIEWS,summarize,metrics,resample
from scripts.frozen import Inputs
from scripts.libero_cache import digest
from microvla.indexed import Index
from microvla.train import initialize

ROOT=Path(__file__).resolve().parents[1]
STUDY=ROOT/'runs/analysis'
ALPHA=.001


def features(controls,mode):
    u=controls[...,:8,:]
    if u.shape[-2:]!=(8,7):
        raise ValueError('Need eight consecutive actions and seven controls')
    if mode=='xyz_mean':
        return u[...,:3].mean(-2)
    if mode=='mean':
        return u.mean(-2)
    if mode=='sequence':
        return u.flatten(-2)
    raise ValueError(mode)


def ridge(x,y,alpha=ALPHA):
    """Mean squared error per channel + alpha times squared slope norm.
    Unpenalized intercept. Work in double precision for the normal equations.
    """
    if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or not len(x) or alpha<=0:
        raise ValueError('Invalid design, response or penalty')
    x,y=x.double(),y.double()
    mx,my=x.mean(0),y.mean(0)
    x=x-mx
    gram=x.T@x/len(x)+alpha*torch.eye(x.size(1),dtype=x.dtype)
    w=torch.linalg.solve(gram,x.T@(y-my)/len(x))
    return w.float(),(my-mx@w).float()


@torch.inference_mode()
def main():
    torch.set_num_threads(5)
    index=Index()
    policy=initialize(index,'train').eval()
    pairs=Inputs(index,policy,8)
    train,test=[split[pairs.good[split]] for split in (pairs.train_ix,pairs.test_ix)]
    response=pairs.latent[pairs.next[train]]-pairs.latent[train]
    here,truth=pairs.latent[test],pairs.latent[pairs.next[test]]
    logs,data=prepare(ROOT/'runs/branches',CASES,index,policy)
    eligible=np.array([r['include'] for r in logs],bool)
    actions=policy.normalize(data[3])
    here4,truth4=data[4:6]
    reference=np.load(STUDY/'branches.npz',allow_pickle=False)
    np.testing.assert_array_equal(reference['case_keys'],[f"{r['suite']}_{r['task']:02}_{r['episode']:02}.npz"
                                                        for r in logs if r['include']])
    np.testing.assert_allclose(distance(here4[:,None].expand(-1,4,-1),truth4),
                               reference['copy'][0],rtol=1.e-6,atol=1.e-6)
    control=metrics(reference['jepa_ac_res'][:,:,0])['credit'].mean(-1)
    output=dict(exploratory=True,train_pairs=len(train),test_pairs=len(test),groups={},
                test_copy=float((truth-here).abs().mean()),contexts=int(eligible.sum()),
                branch_report_sha256=digest(STUDY/'branches.json'),penalty=ALPHA)
    comparison=control-metrics(reference['jepa_ac'][:,:,0])['credit'].mean(-1)
    output['residual_minus_direct']=dict(mean=float(comparison.mean()),delta95=resample(comparison,eligible))
    records={}
    for mode in ('xyz_mean','mean','sequence'):
        start=time.perf_counter()
        w,b=ridge(features(pairs.actions[train],mode),response)
        elapsed=time.perf_counter()-start
        pred=here+features(pairs.actions[test],mode)@w+b
        test_mae=(truth-pred).abs().mean()
        pred4=here4[:,None,:]+features(actions,mode)@w+b
        c=distance(pred4,truth4)[None]
        gap=control-metrics(c[:,:,0])['credit'].mean(-1)
        g=dict(params=w.numel()+b.numel(),elapsed=elapsed,validation_mae=float(test_mae),
               neural_minus_linear=float(gap.mean()),delta95=resample(gap,eligible))
        for j,v in enumerate(VIEWS):
            g[v]=summarize(c[:,:,j],eligible,True)
        output['groups'][mode]=g
        records[mode]=c
        records[mode+'_weights']=w.numpy()
        records[mode+'_bias']=b.numpy()
        print(mode,g['params'],g['validation_mae'],g['both']['credit']['mean'],
              g['both']['correct']['mean'],g['neural_minus_linear'],g['delta95'],flush=True)
    np.savez_compressed(STUDY/'linear.npz',case_keys=reference['case_keys'],**records)
    (STUDY/'linear.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
