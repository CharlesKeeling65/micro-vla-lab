"""Paired closed-loop comparison and rollout audit for identical starting states."""
import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import binomtest
from scripts.summarize import report, SUITES


def read(path):
    def decode(p):
        return json.loads(p.read_text())
    rows=[decode(p) for p in path.glob('*_[0-9][0-9]_[0-9][0-9].json')]
    return {(r['suite'],r['task'],r['episode']):r for r in rows}


def bootstrap(pairs, repeats=10000):
    """Resample tasks within each suite, preserving matched starts and suite weights."""
    g=defaultdict(list)
    for row in pairs:
        g[(row[0],row[1])].append(row[-1]-row[-2])
    rng=np.random.default_rng(20261224)
    totals=np.zeros(repeats)
    counts=np.zeros(repeats)
    for s in SUITES:
        groups=[v for (suite,_),v in sorted(g.items()) if suite==s]
        if not groups:
            continue
        iid=rng.integers(0,len(groups),(repeats,len(groups)))
        totals+=np.array([sum(x) for x in groups])[iid].sum(1)
        counts+=np.array([len(x) for x in groups])[iid].sum(1)
    return np.quantile(totals/counts,[.025,.975]).tolist()


def scores(pairs):
    a,b=np.array([x[-2:] for x in pairs]).T
    loss=int(((a==1)&(b==0)).sum())
    gain=int(((a==0)&(b==1)).sum())
    return dict(n=len(pairs),a_wins=int(a.sum()),b_wins=int(b.sum()),both_fail=int(((a==0)&(b==0)).sum()),
                both_win=int((a*b).sum()),a_only=loss,b_only=gain,delta_b_minus_a=float((b-a).mean()),
                descriptive_task_bootstrap95=bootstrap(pairs),
                exploratory_p_mcnemar_exact=float(binomtest(gain,gain+loss).pvalue) if loss+gain else 1.)


def compare(left,right,out,intersection=False):
    sa,sb=report(left),report(right)
    a,b=read(left),read(right)
    pa,pb=sa['protocol'],sb['protocol']
    if pa['libero_commit']!=pb['libero_commit']:
        raise ValueError('Cannot assume same initial states with different LIBERO revisions')
    if set(a)!=set(b) and not intersection:
        raise ValueError('Episode IDs differ, specify --intersection for a planned subset comparison.')
    keys=sorted(a.keys()&b.keys())
    if not keys or any(a[k]['language']!=b[k]['language'] for k in keys):
        raise ValueError('No matching tasks or changes to the task ordering.')
    pairs=[(*k,int(a[k]['success']),int(b[k]['success'])) for k in keys]
    verified=[k for k in keys if 'initial' in a[k] and 'initial' in b[k]]
    initial={field:sum(a[k]['initial'][field]==b[k]['initial'][field] for k in verified)
             for field in ('init_file_state','nullspace','settled_observation')}
    initial.update(comparable=len(verified),missing=len(keys)-len(verified))
    for p in pa,pb:
        p['recipe'].setdefault('variant','seqgru')
    diff={k:[pa.get(k),pb.get(k)] for k in sorted(set(pa)|set(pb)) if pa.get(k)!=pb.get(k)}
    stats=dict(a=str(left),b=str(right),n_all_a=len(a),n_all_b=len(b),protocol_differences=diff,
               matching_initial_hashes=initial,
               overall=scores(pairs),per_suite={s:scores([r for r in pairs if r[0]==s]) for s in SUITES
                                               if any(r[0]==s for r in pairs)})
    exact={k for k in verified if a[k]['initial']==b[k]['initial']}
    if exact:
        stats['identical_initial']=scores([r for r in pairs if r[:3] in exact])
    out.parent.mkdir(parents=True,exist_ok=True)
    out.with_suffix('.json').write_text(json.dumps(stats,indent=2)+'\n')
    with out.with_suffix('.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['suite','task','episode','language','success_a','success_b','steps_a','steps_b','same_initial'])
        for s,i,j,x,y in pairs:
            key=s,i,j
            match=(key in exact) if ('initial' in a[key] and 'initial' in b[key]) else ''
            w.writerow([s,i,j,a[key]['language'],x,y,a[key]['steps'],b[key]['steps'],match])
    print(json.dumps(stats['overall'],indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('a',type=Path)
    p.add_argument('b',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--intersection',action='store_true')
    ns=p.parse_args()
    compare(ns.a,ns.b,ns.out,ns.intersection)
