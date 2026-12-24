"""Recompute the SO-101 error grid from predictions, checking every mask, target and split.
A positive gain is LOWER error than BC. Resample episode IDs within each fruit, not frames.
"""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from hardware.fruit_data import metadata,FRUITS,STRIDE,CHUNK,COMMIT,JOINTS,demo,offsets
from microvla.predictive import MODES

SEEDS=(9,17,29,41,63)


def data():
    rows=metadata()
    coll=[]
    for e in rows:
        if not e['val']:
            continue
        s,t,m=offsets(*demo(e))
        coll.append((np.full(len(s),e['episode_index']),np.full(len(s),e['label']),s,t,m))
    return [np.concatenate(q) for q in zip(*coll)]


def metric(values):
    values=np.array(values,float)
    return dict(mean=float(values.mean()),sd=float(values.std(ddof=1)),each=values.tolist())


def estimate(a,b,counts,fruits,reps=10000):
    """a and b are [seeds,episodes]. Same indices used for both and all comparisons."""
    rng=np.random.default_rng(20261119)
    diff=a-b
    gain=(diff*counts).sum(1)/counts.sum()
    picks=np.concatenate([rng.choice(np.where(fruits==i)[0],(reps,np.sum(fruits==i))) for i in range(3)],1)
    seeds=rng.integers(0,len(diff),(reps,len(diff)))
    resampled=diff[seeds[:,:,None],picks[:,None,:]]
    dist=(resampled.mean(1)*counts[picks]).sum(1)/counts[picks].sum(1)
    return dict(gain=metric(gain),better_seeds=int((gain>0).sum()),bootstrap95=np.quantile(dist,[.025,.975]).tolist(),
                macro_gain=metric(diff.mean(1)),fraction_episodes_improved=float((diff.mean(0)>0).mean()))


def compute(folder,out):
    ids,fruit,states,truth,mask=data()
    unique=np.unique(ids)
    counts=np.array([mask[ids==k].sum() for k in unique])
    labels=np.array([fruit[ids==k][0] for k in unique])
    assert len(unique)==40 and len(ids)==2463 and list(np.bincount(labels))==[27,6,7]
    raw={}
    scores={}
    common=None
    for seed in SEEDS:
        reference=None
        for mode in MODES:
            base=folder/f's{seed}'/mode
            rec=json.loads((base/'summary.json').read_text())
            cfg=rec['training']
            assert (cfg['seed'],cfg['mode'],cfg['steps'],cfg['batch'],cfg['threads'],cfg['device'])==(
                seed,mode,3000,32,5,'cpu')
            assert cfg['gap']==8 and cfg['weight']==.2 and cfg['lr']==.0002
            assert rec['source']==COMMIT and rec['joints']==JOINTS and rec['stride']==STRIDE and rec['chunk']==CHUNK
            assert rec['train_frames']==7460 and rec['train_episodes']==160 and rec['eval_frames']==len(ids)
            assert rec['eval_episode_ids']==unique.tolist()
            if common is None:
                common=(rec['delta_mean'],rec['delta_std'])
            assert common==(rec['delta_mean'],rec['delta_std'])
            scale=np.array(rec['delta_std'])
            values={}
            with np.load(base/'heldout.npz',allow_pickle=False) as saved:
                for k,arr in [('ids',ids),('truth',truth),('mask',mask),('states',states)]:
                    np.testing.assert_array_equal(arr,saved[k])
                if reference is None:
                    reference=saved['state_only']
                np.testing.assert_allclose(reference,saved['state_only'],atol=1.e-6)
                for key in ('vla','hold','state_only','wrong_text','wrong_image'):
                    pred=saved[key]
                    assert np.isfinite(pred).all() and pred.shape==truth.shape
                    if key=='hold':
                        assert not pred.any()
                    errors=np.abs(pred-truth)/scale
                    z=errors.mean(2)
                    per_ep=np.array([z[ids==j][mask[ids==j]].mean() for j in unique])
                    result=rec['results'][key]
                    np.testing.assert_allclose([float(z[mask].mean()),float(per_ep.mean())],
                                               [result['z_mae'],result['macro_episode_z_mae']],atol=1.e-6)
                    np.testing.assert_allclose(per_ep,[result['per_episode'][str(j)] for j in unique],atol=1.e-6)
                    values[key]=float(z[mask].mean())
                    if key=='vla':
                        scores[mode,seed]=per_ep
                        values.update(macro=float(per_ep.mean()),first=float(z[:,0].mean()),
                                      last=float(z[mask[:,-1],-1].mean()),duration=rec['log'][-1]['elapsed'])
                        for i,name in enumerate(FRUITS):
                            values[name]=float(z[fruit==i][mask[fruit==i]].mean())
                        for j,name in enumerate(JOINTS):
                            values[name]=float(np.abs(pred-truth)[mask][:,j].mean())
            fc=rec['forecast']
            if fc:
                assert fc['future_eval_pairs']==len(ids)-2*len(unique)
                values.update({f'forecast_{k}':v for k,v in fc['predictor_z_mae'].items()})
                values.update(copy=fc['copy_current_z_mae'],train_mean=fc['train_mean_z_mae'])
            raw[mode,seed]=values
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.with_suffix('.csv').open('w',newline='') as f:
        fields=sorted(set().union(*(v.keys() for v in raw.values())))
        w=csv.DictWriter(f,fieldnames=['mode','seed']+fields)
        w.writeheader()
        for (mode,seed),values in raw.items():
            w.writerow(dict(seed=seed,mode=mode,**values))
    per={m:np.stack([scores[m,s] for s in SEEDS]) for m in MODES}
    groups={}
    for m in MODES:
        group={k:metric([raw[m,s][k] for s in SEEDS]) for k in raw[m,SEEDS[0]]}
        group['vs_bc']=estimate(per['bc'],per[m],counts,labels)
        group['wrong_text_penalty']=metric([raw[m,s]['wrong_text']-raw[m,s]['vla'] for s in SEEDS])
        group['wrong_image_penalty']=metric([raw[m,s]['wrong_image']-raw[m,s]['vla'] for s in SEEDS])
        print(m,*[round(group[k]['mean'],5) for k in ('vla','macro','first','last','wrong_text','wrong_image')],
              group['vs_bc']['better_seeds'],np.round(group['vs_bc']['bootstrap95'],5))
        groups[m]=group
    paired={m+'_vs_'+base:estimate(per[base],per[m],counts,labels) for m,base in [
        ('jepa','static'),('jepa_ac','jepa'),('jepa_res','jepa'),('jepa_ac_res','jepa_ac'),
        ('jepa_ac_res','jepa_res'),('temporal','jepa'),('jepa','shuffled')]}
    result=dict(source=str(folder),seeds=SEEDS,episodes=len(unique),anchors=len(ids),steps=int(counts.sum()),
                episode_ids=unique.tolist(),counts=counts.tolist(),fruit_labels=labels.tolist(),
                interpretation='gain = reference error minus candidate. Shared resampling of seeds and fruit-stratified episodes, 10000 reps.',
                groups=groups,paired=paired)
    out.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    np.savez_compressed(out.with_suffix('.npz'),counts=counts,labels=labels,ids=unique,**per)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=Path('runs/fruit_compare'))
    p.add_argument('--out',type=Path,default=Path('runs/analysis/fruit'))
    a=p.parse_args()
    compute(a.folder,a.out)
