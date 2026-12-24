"""Recount matched simulation outcomes from the CSVs using only Python's standard library."""
from pathlib import Path
import argparse
import csv
import itertools
import json

ROOT=Path(__file__).resolve().parents[1]
SUITES=('spatial','object','goal','ten')
FINGERPRINTS=('init_file_state','nullspace','settled_observation')


def validate(rows,expected):
    actual={}
    for row in rows:
        key=(row['mode'],int(row.get('training_seed',row.get('seed'))),row['suite'],
             int(row['task']),int(row['episode']))
        if key in actual:
            raise ValueError(f'Duplicate record {key}')
        if row['success'] not in {'True','False'}:
            raise ValueError(f'Invalid success code at {key}')
        if 'reused' in row and int(row['reused'])!=int(key[-1]<5):
            raise ValueError(f'Reused flag at {key}')
        actual[key]=(int(row['success']=='True'),tuple(row[k] for k in FINGERPRINTS))
    if set(actual)!=expected:
        raise ValueError('Unexpected, missing or incomplete trajectories')
    return actual


def compare(rows,left,right):
    counts=dict(n=0,a_only=0,b_only=0,both_win=0,both_fail=0,a_wins=0,b_wins=0)
    same=counts.copy()
    outcomes=(('both_fail','b_only'),('a_only','both_win'))
    for (mode,*key),(a,ia) in rows.items():
        if mode!=left:
            continue
        b,ib=rows[(right,*key)]
        for c in ([counts,same] if ia==ib else [counts]):
            c['n']+=1
            c[outcomes[a][b]]+=1
            c['a_wins']+=a
            c['b_wins']+=b
    return counts,same


def audit(folder,kind):
    meta=json.loads((folder/(kind+'.json')).read_text(encoding='utf-8'))
    n=50 if kind=='extended' else 5
    ranges={'first5':range(5),'added45':range(5,50),'all':range(50)} if n==50 else {'all':range(5)}
    modes=('bc','temporal','jepa') if n==50 else ('blind','blind_q','theia','theia_q')
    keys=set(itertools.product(modes,[7,19,53],SUITES,range(10),range(n)))
    assert len(keys)==meta['rows' if n==50 else 'episodes']
    with (folder/(kind+'.csv')).open(encoding='utf-8',newline='') as f:
        data=validate(csv.DictReader(f),keys)
    for tag,indices in ranges.items():
        doc=meta[tag] if n==50 else meta
        table={k:v for k,v in data.items() if k[-1] in indices}
        for mode in modes:
            by_seed=[sum(v[0] for k,v in table.items() if k[:2]==(mode,s)) for s in [7,19,53]]
            by_suite={s:sum(v[0] for k,v in table.items() if k[0]==mode and k[2]==s) for s in SUITES}
            g=doc['groups'][mode]
            assert by_seed==g['by_seed'] and by_suite==g['by_suite']
            assert sum(by_seed)==g.get('wins',g.get('successes'))
            episodes=3*40*len(indices)
            assert g.get('n',g.get('episodes'))==episodes and g['rate']==sum(by_seed)/episodes
            print(f'{kind:10} {tag:9} {mode:10} {sum(by_seed):4}/{episodes:4}  {g["rate"]:.2%}')
        for pair in doc['pairs'].values():
            both=compare(table,pair['left'],pair['right'])
            for label,recount in zip(('by_id','matched'),both):
                stored=pair[label]
                assert all(stored[k]==v for k,v in recount.items())
                assert stored['delta']==(recount['b_only']-recount['a_only'])/recount['n']
    return len(data)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    default=ROOT/('examples' if (ROOT/'examples').is_dir() else 'runs')/'analysis'
    p.add_argument('--folder',type=Path,default=default)
    args=p.parse_args()
    if not __debug__:
        p.error('Do not disable integrity checks')
    count=sum(audit(args.folder,kind) for kind in ('history','extended'))
    print('复算通过，记录条数',count,'含 1,800 条原冻结试验记录。')
