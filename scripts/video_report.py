"""Recompute the V-JEPA 2.1 transfer table and paired, per-episode changes.

An improvement is error(A)-error(B) so positive means B has lower error.
Score exactly the prespecified heldout records and verify all model state.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from hardware.fruit_data import COMMIT, FRUITS, JOINTS, STRIDE, CHUNK
from hardware import video_probe as vp
from hardware.video_encoder import PLAN
from scripts.prepare_sources import digest
from scripts.fruit_report import estimate, metric, data as recorded_data

PAIRS=[('theia','history'),('image224','clip224'),('repeat224','clip224'),
       ('clip224','clip384'),('history','clip224'),('theia','distill'),('shuffle','distill')]
EXPLORATORY=[('blind','theia'),('image384','clip384'),('image224','image384'),
             ('theia','clip224'),('theia','shuffle'),('blind','clip224')]


def load_metrics(base,seed,mode,d,truth,expected):
    rec=json.loads((base/'summary.json').read_text())
    config=rec['config']
    head,aux=vp.create(seed,mode)
    plan=dict(seed=seed,mode=mode,device='cpu',threads=4,batch=32,steps=3000,lr=.001,
              min_lr=.0001,weight_decay=.01,clip=1.,aux_weight=.2 if aux is not None else 0.,
              dataset=COMMIT,chunk=CHUNK,stride=STRIDE,joints=JOINTS,plan=digest(PLAN),
              source=digest(Path(vp.__file__)),torch=str(torch.__version__))
    assert all(config[k]==v for k,v in plan.items())
    assert config['head']==vp.model_id(head)
    assert config['auxiliary']==(vp.model_id(aux) if aux is not None else None)
    assert config['draws']==vp.signature(vp.draws(torch.where(d['train'])[0],seed,3000,32))
    assert config['budget_plan']==digest(vp.BUDGET_PLAN) and config['episodes']==d['episodes']
    key=vp.source_mode(mode)
    names=['states','delta',key]+(['clip224'] if aux is not None else [])
    assert config['features']=={k:d['signatures'][k] for k in names}
    assert rec['logs'][-1]['step']==3000 and rec['logs'][0]['lr']==.001 and rec['logs'][-1]['lr']==.0001
    assert (rec['train'],rec['valid'],rec['valid_steps'])==(int(d['train'].sum()),2463,38160)
    assert rec['head_parameters']==486240 and rec['aux_parameters']==(394752 if aux is not None else 0)
    assert set(rec['artifacts'])=={'model.pt','heldout.npz'}
    assert all(digest(base/f)==v for f,v in rec['artifacts'].items())
    package=torch.load(base/'model.pt',map_location='cpu',weights_only=True)
    assert package['mode']==key and package['seed']==seed and package['steps']==3000
    assert set(package['stats'])=={'states','delta',key}
    for k,stats in package['stats'].items():
        for original,refit in zip(stats,d['stats'][k]):
            torch.testing.assert_close(original,refit,rtol=1e-6,atol=1e-6)
    mu,sd=d['stats']['delta']
    np.testing.assert_allclose(sd.numpy(),rec['delta_std'])
    np.testing.assert_allclose(mu.numpy(),rec['delta_mean'])
    head.load_state_dict(package['head'],strict=True)
    head.eval()
    values={}
    epi=expected['ids']
    ids=np.unique(epi)
    valid=expected['mask']
    fruit=expected['labels']
    test=torch.where(d['val'])[0]
    wrong=vp.validation_images(test)
    with np.load(base/'heldout.npz',allow_pickle=False) as cache,torch.inference_mode():
        for k,ref in expected.items():
            np.testing.assert_array_equal(cache[k],ref)
        for name,src,off in [('correct',test,0),('wrong_image',wrong,0),('wrong_text',test,1)]:
            pred=cache[name]
            infer=head(d[key+'_z'][src],d['states_z'][test],(d['labels'][test]+off)%3)[0]*sd+mu
            np.testing.assert_allclose(pred,infer.numpy(),rtol=1e-6,atol=1e-6)
            assert np.isfinite(pred).all() and pred.shape==truth.shape
            e=np.abs(pred-truth)
            norm=(e/sd.numpy()).astype(float).mean(-1)
            vals=np.asarray([norm[epi==i][valid[epi==i]].mean() for i in ids])
            ref=rec['scores'][name]
            np.testing.assert_allclose(vals,[ref['per_episode'][str(i)] for i in ids],atol=1e-6)
            np.testing.assert_allclose([norm[valid].mean(),vals.mean()],[ref['z_mae'],ref['macro_episode_z_mae']],atol=1e-6)
            values[name]=float(norm[valid].mean())
            if name=='correct':
                by_ep=vals
                values.update(macro=float(vals.mean()),first=float(norm[:,0].mean()),
                              last=float(norm[valid[:,-1],-1].mean()),seconds=rec['logs'][-1]['elapsed'])
                for i,f in enumerate(FRUITS):
                    values[f]=float(norm[fruit==i][valid[fruit==i]].mean())
                for j,k in enumerate(JOINTS):
                    values[k]=float(e[valid][:,j].astype(float).mean())
        if mode=='blind':
            np.testing.assert_array_equal(cache['wrong_image'],cache['correct'])
    return values,by_ep

def main(folder,out,cache,budget=160):
    torch.set_num_threads(4)
    modes=vp.MODES
    assert digest(PLAN)==PLAN.with_suffix('.sha256').read_text().split()[0]
    assert digest(vp.BUDGET_PLAN)==vp.BUDGET_PLAN.with_suffix('.sha256').read_text().split()[0]
    d=vp.data(modes,cache,budget=budget)
    epi,fruits,states,truth,mask=recorded_data()
    ids=np.unique(epi)
    counts=np.array([mask[epi==i].sum() for i in ids])
    labels=np.array([fruits[epi==i][0] for i in ids])
    assert list(np.bincount(labels))==[27,6,7]
    expected=dict(ids=epi,states=states,mask=mask,labels=fruits,truth=truth,
                  permutation=vp.validation_images(torch.where(d['val'])[0]).numpy())
    raw=[]
    rows={}
    results={}
    for mode in modes:
        scores=[]
        metrics=[]
        for seed in vp.SEEDS:
            base=folder/f's{seed}'/mode
            m,s=load_metrics(base,seed,mode,d,truth,expected)
            raw.append(dict(mode=mode,seed=seed,**m))
            scores.append(s)
            metrics.append(m)
        rows[mode]=np.stack(scores)
        results[mode]={k:metric([m[k] for m in metrics]) for k in metrics[0]}
        print(mode,*(f"{results[mode][k]['mean']:.6f}" for k in
                    ('correct','macro','wrong_image','wrong_text','seconds')))
    paired={}
    for a,b in PAIRS+EXPLORATORY:
        # Use one vote per episode in both the point estimate and bootstrap.
        macro=estimate(rows[a],rows[b],np.ones(len(ids)),labels)
        weighted=estimate(rows[a],rows[b],counts,labels)
        paired[b+'_vs_'+a]=dict(a=a,b=b,macro=macro,per_action=weighted,planned=(a,b) in PAIRS)
        print(b,'vs',a,round(macro['gain']['mean'],6),np.round(macro['bootstrap95'],6))
    costs={}
    for key in vp.VIDEO:
        log=json.loads((cache/key/'manifest.json').read_text())
        secs=sum(i['seconds'] for i in log['records'])
        assert abs(log['seconds']-secs)<1.e-6
        costs[key]=dict(anchors=log['anchors'],encoder_seconds=secs,
                        bytes=sum(p.stat().st_size for p in (cache/key).glob('e*.npz')))
    rec=dict(seeds=vp.SEEDS,heldout_anchors=len(epi),heldout_episodes=len(ids),
             episodes=d['episodes'],train_anchors=int(d['train'].sum()),budget=budget,
             valid_steps=int(mask.sum()),scores=results,comparisons=paired,costs=costs,
             paired_reps=10000,paired_seed=20261119,plan=digest(PLAN),
             interpretation='positive gain means lower absolute error for b')
    out.parent.mkdir(exist_ok=True,parents=True)
    out.with_suffix('.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
    np.savez(out.with_suffix('.npz'),ids=ids,fruit=labels,valid=counts,seeds=np.array(vp.SEEDS),**rows)
    with out.with_suffix('.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(raw[0]))
        writer.writeheader()
        writer.writerows(raw)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=vp.OUT)
    parser.add_argument('--out',type=Path,default=Path('runs/analysis/video_probe'))
    parser.add_argument('--cache',type=Path,default=vp.CACHE)
    parser.add_argument('--budget',type=int,choices=tuple(vp.BUDGETS),default=160)
    args=parser.parse_args()
    if args.budget!=160 and args.out==Path('runs/analysis/video_probe'):
        parser.error('Specify a separate --out for reduced training sets')
    main(**vars(args))
