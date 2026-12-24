"""Audit the frozen training grid against its plan and all 4,800 rollouts.
Report paired comparisons with exactly the same seeds, tasks and initial-state IDs.
"""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from scripts.compare import read as read_trials
from scripts.summarize import SUITES, report
from microvla.predictive import MODES

SEEDS=(7,19,53)
REPEATS=10000
BOOTSTRAP_SEED=20261224
STARTS=list(itertools.product(SUITES,range(10),range(5)))
KEYS=('init_file_state','nullspace','settled_observation')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def summary(values):
    values=np.asarray(values,float)
    assert np.isfinite(values).all()
    return dict(mean=float(values.mean()),sd=float(values.std(ddof=1)),each=values.tolist())


def sample_ids(n,nsuite,ntask,reps=REPEATS):
    """Resample seed indices, and one shared list of tasks per suite for every seed."""
    rng=np.random.default_rng(BOOTSTRAP_SEED)
    seeds=rng.integers(n,size=(reps,n))
    tasks=rng.integers(ntask,size=(reps,nsuite,ntask))
    tasks+=ntask*np.arange(nsuite)[None,:,None]
    return seeds,tasks.reshape(reps,nsuite*ntask)


def paired(a,b,keep=None,reps=REPEATS):
    """All arguments have dimensions [training seed, suite, task, episode].
    The matched records on both sides are always resampled together. Episodes
    in a sampled task are kept together. A restricted comparison is weighted
    by the number of eligible pairs, not the number of seeds or tasks.
    """
    if a.ndim!=4 or a.shape!=b.shape:
        raise ValueError('Paired data need identical seed, suite, task and episode axes')
    n,ns,nt,_=a.shape
    if keep is None:
        keep=np.ones(a.shape,bool)
    if keep.shape!=a.shape or keep.dtype!=np.bool_ or not keep.any():
        raise ValueError('Select nonempty aligned boolean pairs')
    if not np.isin(a,[0,1]).all() or not np.isin(b,[0,1]).all():
        raise ValueError('Need binary outcomes')
    changes=b.astype(int)-a.astype(int)
    differences=(changes*keep).sum(axis=-1).reshape(n,-1)
    counts=keep.sum(axis=-1).reshape(n,-1)
    seeds,tasks=sample_ids(n,ns,nt,reps)
    loc=(seeds[:,:,None],tasks[:,None,:])
    denom=counts[loc].sum((1,2))
    num=differences[loc].sum((1,2))
    good=denom>0
    dist=num[good]/denom[good]
    if not len(dist):
        raise ValueError('All draws empty')
    return dict(n=int(keep.sum()),a_wins=int(a[keep].sum()),b_wins=int(b[keep].sum()),
                a_only=int((changes[keep]<0).sum()),b_only=int((changes[keep]>0).sum()),
                both_win=int(((a[keep]==1)&(b[keep]==1)).sum()),
                both_fail=int(((a[keep]==0)&(b[keep]==0)).sum()),
                delta=float(changes[keep].mean()),
                delta_by_seed=[float(d[m].mean()) if m.any() else None for d,m in zip(changes,keep)],
                bootstrap95=np.quantile(dist,[.025,.975]).tolist(),nonempty_draws=int(good.sum()))


def json_read(path):
    return json.loads(path.read_text())


def training(src,seed,method):
    rec=json_read(src/'summary.json')
    cfg=rec['training']
    assert cfg==json_read(src/'config.json')
    assert rec['model_sha256']==sha(src/'model.pt')
    specified=dict(steps=12000,lr=.0002,batch=32,warmup=300,init=None,split='train',
                   freeze_vision=True,temperature=.1,aux_weight=.2,gap=8,stride=4,
                   mode=method,seed=seed,device='cpu',threads=5,
                   plan=sha(Path('references/frozen-plan.md')))
    for k,v in specified.items():
        if cfg.get(k)!=v:
            raise ValueError(f'{src} {k} is not the planned value')
    assert rec['log'][-1]['step']==cfg['steps'] and rec['train_anchors']==63969
    val=rec['validation']
    assert (val['anchors'],val['valid_steps'],val['episodes'],val['pairs'])==(5022,76772,120,4782)
    assert len(val['episode_z_mae'])==120 and 0<=val['grip_accuracy']<=1
    np.testing.assert_allclose(np.mean(list(val['episode_z_mae'].values())),val['macro_episode_z_mae'])
    assert rec['trainable']-rec['auxiliary_parameters']==4927536
    return rec


def check_evaluation(path,item):
    r=report(path)
    assert r==json_read(path/'summary.json')
    p=r['protocol'].copy()
    assert p.pop('checkpoint_sha256')==item['model_sha256']
    for k,v in dict(crop=1,settle=10,execute=16,seed=7,sparse_render=True,
                    instruction='correct',size=256,device='cuda',interp='pil',
                    reset_order='sequential',gripper='sign',max_steps=600).items():
        if p.get(k)!=v:
            raise ValueError(f'{path} {k} is not the planned setting')
    rows=read_trials(path)
    assert set(rows)==set(STARTS) and len(rows)==r['overall']['episodes']==200
    ordered=[rows[k] for k in STARTS]
    for row in ordered:
        assert set(row['initial'])==set(KEYS)
    return p,ordered


def build(train_root,eval_root,out):
    train={}
    same_config={}
    common_proto=common_cfg=phrases=val_ids=None
    for seed in SEEDS:
        for mode in MODES:
            name=f's{seed}/{mode}'
            item=training(train_root/name,seed,mode)
            cfg=item['training'].copy()
            cfg.pop('mode')
            if seed not in same_config:
                same_config[seed]=cfg
            assert cfg==same_config[seed]
            base={k:v for k,v in cfg.items() if k not in ('initial','draws','seed')}
            v=set(item['validation']['episode_z_mae'])
            if common_cfg is None:
                common_cfg,val_ids=base,v
            assert common_cfg==base and val_ids==v
            train[mode,seed]=item
    assert len(set(v['initial'] for v in same_config.values()))==len(SEEDS)
    assert len(set(v['draws'] for v in same_config.values()))==len(SEEDS)
    print('Verified matched training conditions for',len(train),'checkpoints.')
    wins={}
    init={}
    raw=[]
    for mode in MODES:
        scores=[]
        signatures=[]
        for seed in SEEDS:
            item=train[mode,seed]
            name=f's{seed}/{mode}'
            p,ordered=check_evaluation(eval_root/name,item)
            language=[r['language'] for r in ordered]
            if common_proto is None:
                common_proto,phrases=p,language
            assert p==common_proto and language==phrases
            scores.append([r['success'] for r in ordered])
            signatures.append([tuple(r['initial'][k] for k in KEYS) for r in ordered])
            for trial in ordered:
                raw.append(dict(mode=mode,seed=seed,**{k:trial[k] for k in
                               ('suite','task','episode','language','success','steps','queries')},**trial['initial']))
        wins[mode]=np.array(scores,dtype=np.int8).reshape(len(SEEDS),4,10,5)
        init[mode]=np.array(signatures).reshape(len(SEEDS),4,10,5,3)
    assert len(raw)==4800
    common=np.logical_and.reduce([(x==init['bc']).all(-1) for x in init.values()])
    def compare(a,b):
        equal=init[a]==init[b]
        return dict(a=a,b=b,sign='b minus a',by_id=paired(wins[a],wins[b]),
                    by_fingerprint=paired(wins[a],wins[b],equal.all(-1)),
                    common_all_modes=paired(wins[a],wins[b],common),
                    individual_matches={k:int(equal[...,j].sum()) for j,k in enumerate(KEYS)})
    groups={}
    stats=[]
    for mode in MODES:
        each=[train[mode,s] for s in SEEDS]
        val=[q['validation'] for q in each]
        forecast={key:summary([u['future_z_mae'][key] for u in val]) for key in val[0]['future_z_mae']}
        measures={k:summary([v[k] for v in val]) for k in
                  ('z_mae','first_z_mae','macro_episode_z_mae','grip_accuracy')}
        w=wins[mode]
        per_suite={s:int(w[:,i].sum()) for i,s in enumerate(SUITES)}
        g=dict(**measures,forecast=forecast,trainable=each[0]['trainable'],
               auxiliary=each[0]['auxiliary_parameters'],seconds=summary([r['log'][-1]['elapsed'] for r in each]),
               episodes=w.size,successes=int(w.sum()),rate=float(w.mean()),by_seed=w.sum((1,2,3)).tolist(),
               by_suite=per_suite,vs_bc=compare('bc',mode))
        groups[mode]=g
        print(f"{mode:14} {g['z_mae']['mean']:.5f}  {g['successes']}/600  "
              f"{100*g['rate']:.2f}%  {g['by_seed']}  matched {g['vs_bc']['by_fingerprint']['n']}")
        for j,seed in enumerate(SEEDS):
            stats.append(dict(mode=mode,seed=seed,successes=int(w[j].sum()),episodes=200,
                **{suite:int(w[j,i].sum()) for i,suite in enumerate(SUITES)},
                **{key:v['each'][j] for key,v in measures.items()},seconds=g['seconds']['each'][j],
                model_sha256=each[j]['model_sha256'],draws=each[j]['training']['draws'],
                initial=each[j]['training']['initial']))
    extra={b+'_vs_'+a:compare(a,b) for a,b in
           [('temporal','jepa'),('jepa','jepa_ac'),('static','jepa'),('shuffled','jepa'),
            ('jepa','jepa_res'),('jepa_ac','jepa_ac_res'),('jepa_res','jepa_ac_res')]}
    obj=dict(seeds=SEEDS,train_config=common_cfg,eval_config=common_proto,train_root=str(train_root),
             eval_root=str(eval_root),episodes=len(raw),common_matched_per_mode=int(common.sum()),
             validation=dict(episodes=120,anchors=5022,valid_steps=76772,future_pairs=4782),
             bootstrap=dict(draws=REPEATS,seed=BOOTSTRAP_SEED,
             procedure='paired, resample training seeds and tasks within suites, preserve episode sets'),
             groups=groups,exploratory=extra)
    out.parent.mkdir(exist_ok=True,parents=True)
    for values,suffix in [(stats,'.csv'),(raw,'_episodes.csv')]:
        with (out.parent/(out.name+suffix)).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=values[0].keys())
            writer.writeheader()
            writer.writerows(values)
    out.with_suffix('.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-root',type=Path,default=Path('runs/frozen'))
    p.add_argument('--eval-root',type=Path,default=Path('runs/frozen_eval'))
    p.add_argument('--out',type=Path,default=Path('runs/analysis/frozen'))
    opts=p.parse_args()
    build(**vars(opts))
