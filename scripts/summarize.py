"""Audit completed episodes and summarize an eval directory. Partial runs are labeled."""
import argparse
from pathlib import Path
import json
import statistics
from collections import defaultdict
import math

SUITES = ('spatial', 'object', 'goal', 'ten')


def wilson(successes, total, z=1.959964):
    p = successes/total
    d = 1 + z*z/total
    center = (p + z*z/(2*total))/d
    radius = z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/d
    return [max(0.,center-radius), min(1.,center+radius)]


def aggregate(rows):
    n = len(rows)
    wins = sum(int(r['success']) for r in rows)
    return dict(episodes=n,successes=wins,success_rate=wins/n,wilson95=wilson(wins,n),
                mean_steps=statistics.mean(r['steps'] for r in rows),
                steps=sum(r['steps'] for r in rows),queries=sum(r['queries'] for r in rows))


def report(path, save=False):
    prot = json.loads((path/'protocol.json').read_text())
    rows=[]
    groups=defaultdict(list)
    seen=set()
    for p in sorted(path.glob('*_[0-9][0-9]_[0-9][0-9].json')):
        r=json.loads(p.read_text())
        s,i,j=(r[k] for k in ('suite','task','episode'))
        if (s not in SUITES or i not in range(10) or j not in range(50) or
                (s,i,j) in seen or p.stem!=f'{s}_{i:02}_{j:02}' or type(r['success'])!=bool or
                not 1<=r['steps']<=prot['max_steps'] or not (r['success'] or r['steps']==prot['max_steps']) or
                r['queries'] != math.ceil(r['steps']/prot['execute']) or
                (prot['instruction']=='correct' and r['prompt']!=r['language'])):
            raise ValueError(f'Inconsistent record {p}')
        seen.add((s,i,j))
        rows.append(r)
        groups[(s,i)].append(r)
    if not rows:
        raise ValueError('No episodes completed yet')
    per_task=[dict(suite=s,task_index=i,language=rs[0]['language'],**aggregate(rs))
              for (s,i),rs in groups.items()]
    per_suite={s:aggregate([r for r in rows if r['suite']==s]) for s in SUITES
               if any(r['suite']==s for r in rows)}
    result = dict(complete_2000=len(rows)==2000,overall=aggregate(rows),
                  per_suite=per_suite,per_task=per_task,protocol=prot)
    if save:
        tmp = path/'summary.json.tmp'
        tmp.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
        tmp.replace(path/'summary.json')
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('path',type=Path)
    ap.add_argument('--check-full',action='store_true')
    ap.add_argument('--peek',action='store_true')
    a=ap.parse_args()
    summary=report(a.path,not a.peek)
    print('All 2,000 episodes' if summary['complete_2000'] else 'Subset of benchmark')
    for s, r in [*summary['per_suite'].items(),('TOTAL',summary['overall'])]:
        print(f"{s:>9} {r['successes']:>4}/{r['episodes']:>4} {100*r['success_rate']:6.2f}%  {r['steps']} steps")
    if a.check_full and not summary['complete_2000']:
        raise SystemExit('Full benchmark not yet complete')

