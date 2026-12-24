"""Offline audit of the author's published UR5 logs. No actuation or model inference."""
import csv
from pathlib import Path
import hashlib
import json
import numpy as np
from scripts.ur5_sources import OUT,BASE,REV,ROOT


def run():
    files=json.loads((OUT/'sources.json').read_text())
    valid={r['path'] for r in files if r['path']!='dataset.json'}
    assert len(valid)==27
    for r in files:
        if r['path'] in valid:
            assert r['url']==BASE+r['path']
            assert hashlib.sha256((OUT/r['path']).read_bytes()).hexdigest()==r['sha256']
    records=[]
    shared=None
    results={}
    for size in ('XS','S','L'):
        settings=None
        summary={}
        for variant in ('purebc','aug','augacpc'):
            name=f'mic_{size}_{variant}_s0'
            folder=OUT/name
            cfg=json.loads((folder/'config.json').read_text())
            assert cfg['action_dim']==7 and cfg['action_target']=='delta'
            assert cfg['chunk_size']==48 and cfg['proprio']['dim']==7 and cfg['use_wrist']
            assert cfg['language']['params']['sequence'] and cfg['text_adapter']['type']=='gru'
            aux,aug=cfg.pop('aux'),cfg.pop('augment')
            assert aug['enabled']==(variant!='purebc')
            if aug['enabled']:
                assert aug['kinds']==['crop','jitter','warp','noise'] and not aug['wrist_kinds']
            if variant=='augacpc':
                assert len(aux)==1 and aux[0]['type']=='action_cpc'
                layer=aux[0]
                assert layer['weight']==1 and layer['params']['offset']==8 and layer['params']['temperature']==.1
            else:
                assert not aux
            if settings is None:
                settings=cfg
            assert settings==cfg
            with np.load(folder/'action_stats.npz') as z:
                assert set(z.files)=={'mean','std','data_mean','data_std'}
                for field in ('mean','std'):
                    np.testing.assert_array_equal(z[field],z['data_'+field])
                    assert z[field].shape==(7,) and np.isfinite(z[field]).all()
                assert (z['std']>0).all()
                if shared is None:
                    shared={k:z[k].tolist() for k in ('mean','std')}
                for k in shared:
                    np.testing.assert_array_equal(shared[k],z[k])
            steps=[json.loads(line) for line in (folder/'val.jsonl').read_text().splitlines()]
            assert [r['step'] for r in steps]==list(range(2500,50001,2500))
            for row in steps:
                a=np.array(row['val_per_channel_l1_norm'])
                assert len(a)==7 and np.isfinite(a).all() and (a>=0).all()
                err=row['val_l1_norm']
                if abs(float(a.mean())-err)>2.e-5:
                    raise ValueError('Disagreement between aggregate and seven channels')
                records.append(dict(folder=name,model=size,seed=0,variant=variant,
                    step=row['step'],mae=err,**{f'channel{i+1}':v for i,v in enumerate(a)}))
            summary[variant]=dict(at_25000=steps[9]['val_l1_norm'],at_50000=steps[-1]['val_l1_norm'],
                                  per_channel=steps[-1]['val_per_channel_l1_norm'])
        delta=np.array(summary['augacpc']['per_channel'])-np.array(summary['purebc']['per_channel'])
        results[size]=dict(structure={k:settings[k] for k in ('vision','fusion','head')},errors=summary,
                          normalized_cpc_with_aug_minus_bc=delta.tolist())
        print(size,*[round(v['at_50000'],6) for v in summary.values()], 'delta per channel',delta.round(5))
    out=ROOT/'runs/analysis/ur5'
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.with_suffix('.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)
    data=dict(revision=REV,source='published validation logs, no UR5 replay',log_points=len(records),
              card='absolute joint targets',config='delta',raw_action_semantics_resolved=False,
              stats=shared,groups=results)
    out.with_suffix('.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run()
