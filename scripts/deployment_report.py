"""Check each conversion, evaluation, command and latency sample for the local 8-query policy.
A separate entry point verifies the existing 10k and 35k export audits without requiring 40k.
"""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from microvla.data import ROOT
from scripts.latency_report import GRAPHS,timing
from scripts.training_report import FINGERPRINTS,SUITES,digest,file,pair,read,report
from scripts.export_edge import errors
from scripts.check_tables import compare

SETTINGS=('reference','next','reverse','k4','k8')
CASES=list(itertools.product(SUITES,range(10),range(5)))


def conversion(runs,step):
    tag=f'{step:06}'
    model=runs/'atc_b128'/('step_'+tag+'.pt')
    sha=digest(model)
    ck=torch.load(model,weights_only=True,map_location='cpu')
    assert ck['recipe']['variant']=='paper' and ck['step']==step
    src=runs/'edge'/('paper_'+tag)
    d=file(src/'audit.json')
    card=file(src/'card.json')
    assert d['checkpoint_sha256']==card['checkpoint_sha256']==sha
    assert d['replan_frames']==424 and d['sample_limit_per_trace']==0 and d['source']=='runs/big'
    assert ck['recipe']==card['recipe'] and ck['action_mean']==card['mean'] and ck['action_std']==card['std']
    assert card['prompts']==40 and card['text_sha256']==digest(src/'text.npz')
    keys=[]
    for p in sorted((runs/'big').glob('*_??_??.npz')):
        n=file(p.with_suffix('.json'))['queries']
        keys.extend([[p.stem,i] for i in range(n)])
    assert d['keys']==keys
    mu,sd=[np.asarray(card[k],np.float32) for k in ('mean','std')]
    out={}
    with np.load(src/'outputs.npz',allow_pickle=False) as y:
        assert set(y.files)==set(GRAPHS)|{'torch'}
        ref=y['torch']
        assert ref.shape==(424,16,7) and np.isfinite(ref).all()
        for name in GRAPHS:
            f=src/(name+'.onnx')
            info=card['files'][f.name]
            assert info['sha256']==digest(f) and info['bytes']==f.stat().st_size
            a=y[name]
            assert a.shape==ref.shape and np.isfinite(a).all()
            values=errors(ref,a,mu,sd)
            assert values==d[name] and values['grip_decisions']==6784
            # Recount independently, including decisions close to the sign boundary.
            raw=(ref[...,6]*sd[6]+mu[6])
            changed=(raw>=0)!=(a[...,6]*sd[6]+mu[6]>=0)
            assert np.count_nonzero(changed)==values['grip_flips']
            tails=[]
            for lower,upper in ((0.,.05),(.05,.25),(.25,float('inf'))):
                mask=(np.abs(raw)>=lower)&(np.abs(raw)<upper)
                tails.append(dict(n=int(mask.sum()),flips=int((changed&mask).sum())))
            out[name]=dict(**values,bytes=info['bytes'],graph_sha256=info['sha256'],margin=tails)
    assert out['fp32']['z_max']<.001
    return dict(checkpoint_sha256=sha,step=step,methods=out),card


def verify_rollouts(root,kind,card):
    dataset={}
    stats={}
    table=[]
    baseline={}
    names=SETTINGS if kind=='commands' else GRAPHS
    for name in names:
        loc=root/('student_compare' if kind=='commands' else 'edge_eval_040000')/name
        if name=='reference':
            loc=root/'checkpoints/s040000'
        item=report(loc)
        assert item==file(loc/'summary.json') and item['overall']['episodes']==200
        rows=dataset[name]=read(loc)
        assert set(rows)==set(CASES)
        p=item['protocol'].copy()
        assert p['checkpoint_sha256']==card['checkpoint_sha256'] and p['recipe']==card['recipe']
        edit=name if name in ('reverse','next') else 'correct'
        k={'k4':4,'k8':8}.get(name,16)
        for field,val in dict(instruction=edit,execute=k,seed=7,crop=.9,interp='pil',size=256,
                              max_steps=600,settle=10,reset_order='sequential',sparse_render=True,
                              device='cuda' if kind=='commands' else 'cpu',gripper='sign').items():
            assert p.pop(field)==val
        if kind=='graphs':
            assert p.pop('graph_sha256')==card['files'][name+'.onnx']['sha256']
            assert p['text_sha256']==card['text_sha256'] and p['intra_op_threads']==2
            assert p['onnxruntime']==card['onnxruntime']
        if not baseline:
            baseline=p
        assert p==baseline
        for key in CASES:
            row=rows[key]
            s,t,i=key
            lang=dataset[names[0]][key]['language']
            new=lang
            if edit=='reverse':
                new=' '.join(lang.split()[::-1])
            if edit=='next':
                new=dataset[names[0]][s,(t+1)%10,i]['language']
            assert row['language']==lang and row['prompt']==new and (new==lang)==(edit=='correct')
            assert set(row['initial'])==set(FINGERPRINTS)
            table.append(dict(family=kind,mode=name,suite=s,task=t,episode=i,success=int(row['success']),
                              steps=row['steps'],queries=row['queries'],**row['initial']))
        stats[name]=dict(wins=item['overall']['successes'],n=len(rows),steps=item['overall']['steps'],
                         queries=item['overall']['queries'],suites=[item['per_suite'][s]['successes'] for s in SUITES])
        if name!=names[0]:
            stats[name]['paired']=q=pair(dataset[names[0]],rows)
            csvrows={(r['mode'],r['suite'],r['task'],r['episode']):
                     (r['success'],tuple(r[k] for k in FINGERPRINTS)) for r in table}
            raw,matched=compare(csvrows,names[0],name)
            assert raw['n']==200 and all(raw[k]==q['by_id'][k] for k in raw)
            assert matched['n']>0 and all(matched[k]==q['identical_initial'][k] for k in matched)
            saved=file(loc.parent/('paired' if kind=='commands' else 'changes')/(name+'.json'))
            assert saved['overall']==q['by_id'] and saved['identical_initial']==q['identical_initial']
    return stats,table


def runtimes(runs,card):
    out={}
    for key in ('paper_cpu','paper_cuda',*GRAPHS):
        v=file(runs/'timing_040000'/(key+'.json'))
        assert all(v[k]==x for k,x in dict(n=150,batch=1,warmup=20,threads=8,trace_pairs=5,
                   device='cuda' if key=='paper_cuda' else 'cpu',engine='ort' if key in GRAPHS else 'torch',
                   trace='runs/pilot/spatial_00_00.npz',checkpoint_sha256=card['checkpoint_sha256']).items())
        if key in GRAPHS:
            assert v['graph_sha256']==card['files'][key+'.onnx']['sha256']
        else:
            assert v['trainable_and_frozen_parameter_count']==10451952 and v['static_embedding_elements']==1889792
        series=v['timings']
        assert len(series)==(2 if key in GRAPHS else 3) and 'pixels_to_chunk' in series
        assert all(len(raw['samples_ms'])==150 for raw in series.values())
        out[key]={name:timing(raw) for name,raw in series.items()}
    return out


def run(runs):
    plans={}
    for name in ('edge-40k','language-40k'):
        plan=ROOT/'references'/(name+'.md')
        plans[name]=digest(plan)
        assert plans[name]==plan.with_suffix('.sha256').read_text().split()[0]
    versions={}
    for step in (10000,35000,40000):
        versions[str(step)],card=conversion(runs,step)
    graphs,edges=verify_rollouts(runs,'graphs',card)
    commands,edits=verify_rollouts(runs,'commands',card)
    speed=runtimes(runs,card)
    order=file(runs/'analysis/order_040000.json')
    assert order['sha256']==card['checkpoint_sha256'] and len(order['pairs'])==40
    ref=order['models']['local8']
    assert ref['reverse']['n']==ref['next']['n']==40
    data=dict(versions=versions,graphs=graphs,commands=commands,order=ref,latency=speed,plans=plans,
              margin_bins='Absolute denormalized gripper prediction: [0,.05), [.05,.25), [.25,infinity)',
              note='Five starting states per task, same 200 sparse reference as the training curve. CPU and GPU runs are distinct.')
    dest=runs/'analysis/deployment_040000'
    with dest.with_suffix('.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=edges[0].keys())
        w.writeheader()
        w.writerows(edges+edits)
    dest.with_suffix('.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    for name,group in (('graphs',graphs),('commands',commands)):
        print(name,[(k,x['wins'],x['suites']) for k,x in group.items()])
    print('pixels to chunk p95 ms',[(k,round(v['pixels_to_chunk']['p95_ms'],2)) for k,v in speed.items()])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'runs')
    parser.add_argument('--export-only',type=int,choices=(10000,35000,40000))
    args=parser.parse_args()
    if not __debug__:
        parser.error('Do not disable integrity checks')
    torch.set_num_threads(2)
    if args.export_only:
        stats,_=conversion(args.runs,args.export_only)
        print(stats['step'],[(k,v['grip_flips']) for k,v in stats['methods'].items()])
    else:
        run(args.runs)
