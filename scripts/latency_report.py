"""Recompute and verify timing measures directly from the per-call timing arrays."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np

WEIGHTS={'paper':'runs/atc_b128/step_001500.pt','seqgru':'weights/seqgru/model.pt',
         'big':'weights/big/ckpt_400000.pt'}
GRAPHS=('fp32','head','w8','dynamic')


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def timing(rec):
    s=np.asarray(rec['samples_ms'])
    if s.ndim!=1 or not len(s) or not (np.all(np.isfinite(s)) and np.all(s>0)):
        raise ValueError('Nonpositive/missing timing sample')
    data=dict(mean_ms=float(s.mean()),min_ms=float(s.min()),p50_ms=float(np.median(s)),
              p95_ms=float(np.quantile(s,.95)),p99_ms=float(np.quantile(s,.99)),max_ms=float(s.max()))
    for field,value in data.items():
        np.testing.assert_allclose(value,rec[field],rtol=1.e-9)
    return data


def run(source,out):
    weights={k:digest(p) for k,p in WEIGHTS.items()}
    rows=[]
    for mode,backend in [(k,b) for b in ('cuda','cpu') for k in WEIGHTS]+[(k,'ort') for k in GRAPHS]:
        path=source/(mode+'_'+backend+'.json')
        item=json.loads(path.read_text())
        assert item['n']==150 and item['warmup']==20 and item['batch']==1 and item['threads']==8
        assert item['trace_pairs']==5 and item['trace']=='runs/pilot/spatial_00_00.npz'
        if backend=='ort':
            target=digest('runs/edge/compare/'+mode+'.onnx')
            assert item['device']=='cpu' and item['engine']=='ort'
            assert item['graph_sha256']==target and item['checkpoint_sha256']==weights['seqgru']
        else:
            assert item['device']==backend and item['engine']=='torch'
            assert item['checkpoint_sha256']==weights[mode]
        assert len(item['timings'])==(2 if backend=='ort' else 3)
        for test,t in item['timings'].items():
            assert len(t['samples_ms'])==item['n']
            values=timing(t)
            rows.append(dict(mode=mode,backend=backend,test=test,n=item['n'],**values,
                torch_peak_mib=item.get('torch_peak_allocated_mib'),rss_loaded_mib=item['rss_loaded_mib'],
                rss_after_mib=t['rss_after_mib'],load_before=item['mean_load1_before'],source=str(path)))
        r=[x for x in rows if (x['mode'],x['backend'])==(mode,backend)]
        print(f'{mode:9} {backend:5}',*(f"{v['p50_ms']:.2f}/{v['p95_ms']:.2f}" for v in r),
              'p99',round(r[-1]['p99_ms'],2),'RSS',r[-1]['rss_after_mib'])
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('runs/latency'))
    p.add_argument('--out',type=Path,default=Path('runs/analysis/latency.csv'))
    run(**vars(p.parse_args()))
