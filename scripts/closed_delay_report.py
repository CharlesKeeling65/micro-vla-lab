"""Validate all delayed-control schedules and count within-task LIBERO outcomes."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import re

from scripts import closed_delay as lab
from scripts.compare import read, scores
from scripts.summarize import report
from scripts.training_report import FINGERPRINTS, pair

PAIRS = [('fresh',k) for k in lab.KINDS[1:]] + [('all','skip')]


def verify_clock(when, mode):
    """Independent oracle for a query: no lookahead and exactly 12 indexed actions."""
    q, front, wrist, state, row = when
    delayed = {'fresh':(), 'front':(0,), 'wrist':(1,), 'both':(0,1),
               'state':(2,), 'all':(0,1,2), 'skip':(0,1,2)}[mode]
    if (q < 0 or q % 12 or any(t != q-(4 if q and k in delayed else 0)
                            for k,t in enumerate((front,wrist,state))) or
            row != (4 if q and mode=='skip' else 0)):
        raise ValueError(f'Wrong time slice {mode}: {when}')


def check_line(r, mode):
    if not (len(r['schedule']) == r['queries'] and
            [v[0] for v in r['schedule']] == list(range(0,r['steps'],12))):
        raise ValueError('Schedule does not match the recorded interval')
    for query in r['schedule']:
        verify_clock(query, mode)
    if set(r['initial'])!=set(FINGERPRINTS):
        raise ValueError('Missing fingerprints')
    if (r['at_second_query'] is None)!=(r['steps']<=12):
        raise ValueError('Need the observation before introducing the lag')
    hashes = [*r['initial'].values(),r['first_chunk'],r['controls']]
    if r['steps']>12:
        hashes.append(r['at_second_query'])
    if not all(re.fullmatch('[a-f0-9]{64}',h) for h in hashes):
        raise ValueError('Incomplete fingerprint')


def paired(a,b):
    counts = pair(a,b)
    group = [k for k in sorted(a) if (a[k]['initial']==b[k]['initial'] and
             a[k]['first_chunk']==b[k]['first_chunk'] and
             a[k]['at_second_query']==b[k]['at_second_query'] and a[k]['at_second_query'] is not None)]
    counts['same_inputs_before_intervention'] = scores([(*k,int(a[k]['success']),int(b[k]['success']))
                                                          for k in group]) if group else None
    counts['same_controls'] = sum(a[k]['controls']==b[k]['controls'] for k in a)
    return counts


def analysis(root, model, out):
    if not __debug__ or lab.digest(lab.PLAN)!=lab.PLAN.with_suffix('.sha256').read_text().split()[0]:
        raise ValueError('Use the unchanged plan and keep assertions on')
    snapshot = lab.digest(model)
    expected = set(itertools.product(lab.SUITES,range(10),range(5)))
    common = None
    stats, samples, rows = {}, {}, []
    for mode in lab.KINDS:
        base = root/mode
        result = report(base)
        assert result == json.loads((base/'summary.json').read_text())
        prot = result['protocol'].copy()
        assert prot.pop('mode')==mode
        if common is None:
            common = prot
        assert common==prot
        assert all(prot[k]==v for k,v in dict(checkpoint_sha256=snapshot, training_step=25000,
              seed=7, device='cpu', renderer='Mesa EGL', plan=lab.digest(lab.PLAN), hz=20,
              crop=.9, interp='pil', size=256, gripper='sign', instruction='correct',
              execute=12, delay=4, max_steps=600, sparse_render=True, settle=10, pilot=False,
              script=lab.digest(Path(lab.__file__)), reset_order='sequential',threads=1,
              libero_commit=(lab.ROOT/'sources/libero-commit.txt').read_text().strip()).items())
        samples[mode] = observations = read(base)
        assert set(observations) == expected
        for key in sorted(observations):
            e = observations[key]
            check_line(e,mode)
            assert e['prompt'] == samples['fresh'][key]['language']
            rows.append(dict(mode=mode,suite=e['suite'],task=e['task'],episode=e['episode'],
                         success=int(e['success']),steps=e['steps'],queries=e['queries'],
                         **e['initial'],first_chunk=e['first_chunk'],at_second_query=e['at_second_query'],
                         controls=e['controls']))
        summary = stats[mode] = dict(n=200,wins=result['overall']['successes'],steps=result['overall']['steps'],
                        queries=result['overall']['queries'],by_suite=[result['per_suite'][s]['successes'] for s in lab.SUITES],
                        by_task=[sum(observations[s,t,i]['success'] for i in range(5))
                                 for s,t in itertools.product(lab.SUITES,range(10))])
        assert sum(summary['by_task'])==sum(summary['by_suite'])==summary['wins']
        print(mode,summary['wins'],summary['by_suite'])
    contrasts = {}
    for a,b in PAIRS:
        key = b+'_minus_'+a
        r = contrasts[key] = paired(samples[a],samples[b])
        normal = r['by_id']
        strict = r['same_inputs_before_intervention']
        print(key,normal['a_only'],normal['b_only'],normal['descriptive_task_bootstrap95'],
              (strict['n'],strict['delta_b_minus_a']) if strict else None)
    assert len(rows)==1400
    result = dict(episodes=len(rows),protocol=common,groups=stats,pairs=contrasts,
                  notes='Secondary simulation only. No weight updates. Same 200 nominal starts per condition.')
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.with_suffix('.csv').open('w',encoding='utf-8',newline='') as dest:
        writer=csv.DictWriter(dest,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    out.with_suffix('.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=lab.OUT)
    p.add_argument('--model',type=Path,default=lab.MODEL)
    p.add_argument('--out',type=Path,default=lab.ROOT/'runs/analysis/closed_delay')
    args=p.parse_args()
    analysis(args.root,args.model,args.out)
