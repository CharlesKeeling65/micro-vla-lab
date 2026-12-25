"""Recount matched simulation outcomes from the CSVs using only Python's standard library."""
from pathlib import Path
import argparse
import csv
import itertools
import json
import re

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


def training(folder):
    """Recount the newest complete, audited checkpoint series, including duplicate starts."""
    files=list(folder.glob('training_??????.json'))
    final=folder/'training.json'
    if not files and not final.exists():
        return None
    path=final if final.is_file() else max(files)
    meta=json.loads(path.read_text(encoding='utf-8'))
    end=meta['through']
    assert end in (1500,*range(5000,40001,5000)) and meta['planned']==400000
    assert (path==final and end==40000) or path.stem==f'training_{end:06d}'
    expected=[1500,*range(5000,end+1,5000)]
    assert set(meta['curve'])=={f'{step:06d}' for step in expected}
    groups={}
    for step in expected:
        for kind in (['sparse','full'] if step in (25000,35000,40000) else ['sparse']):
            groups[(step,kind)]={}
    with path.with_suffix('.csv').open(encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f):
            step,kind=int(r['step']),r['render']
            key=(r['suite'],int(r['task']),int(r['episode']))
            gate=groups[(step,kind)]
            assert key not in gate and r['success'] in {'0','1'}
            sig=tuple(r[k] for k in FINGERPRINTS)
            assert all(re.fullmatch('[a-f0-9]{64}',x) for x in sig)
            steps,queries=int(r['steps']),int(r['queries'])
            assert 1<=steps<=600 and (r['success']=='1' or steps==600)
            assert queries==(steps+15)//16
            gate[key]=(int(r['success']),sig,steps,queries)
    previous={}
    total=0
    for (step,kind),items in groups.items():
        n=50 if kind=='full' else 5
        assert set(items)==set(itertools.product(SUITES,range(10),range(n)))
        ck=f'{step:06d}'
        result=meta['curve'][ck]
        assert result['step']==step
        group=result[kind]
        count=[sum(items[(s,t,i)][0] for i in range(n)) for s in SUITES for t in range(10)]
        assert group['by_task']==count and sum(count)==group['wins']
        assert group['by_suite']==[sum(count[j:j+10]) for j in range(0,40,10)]
        assert group['n']==40*n and sum(r[2] for r in items.values())==group['steps']
        assert sum(r[3] for r in items.values())==group['queries']
        total+=len(items)
        if step>=25000:
            link={'sparse':'checkpoints/s'+ck,'full':{25000:'local25',35000:'local_final',40000:'local40'}.get(step)}[kind]
            small=json.loads((folder.parent/link/'summary.json').read_text(encoding='utf-8'))
            assert small['protocol']['checkpoint_sha256']==result['sha256']
            assert small['overall']['successes']==group['wins']
            assert small['complete_2000']==(kind=='full')
        pairs=[]
        if kind in previous:
            older=previous[kind]
            pairs.append((f'{kind}{older:06d}_to_{kind}{ck}',groups[(older,kind)]))
        if kind=='full':
            pairs.append((f'sparse_to_full_{ck}',groups[(step,'sparse')]))
            if step==40000:
                pairs.append(('full025000_to_full040000',groups[(25000,'full')]))
        for label,other in pairs:
            paired=meta['pairs'][label]
            union={('a',*i):v[:2] for i,v in other.items()}
            union.update({('b',*i):items[i][:2] for i in other})
            for target,stat in zip(('by_id','identical_initial'),compare(union,'a','b')):
                assert all(paired[target][k]==v for k,v in stat.items())
            assert paired['matching']=={name:sum(items[i][1][j]==v[1][j] for i,v in other.items())
                                        for j,name in enumerate(FINGERPRINTS)}
        previous[kind]=step
    assert total==meta['record_count'] and meta['anchors']==128*end
    return end,total


def controls(folder,kind):
    """Check optional CPU-delay and endpoint-experiment rows separately from training."""
    path=folder/(kind+'.json')
    if not path.is_file():
        return
    meta=json.loads(path.read_text(encoding='utf-8'))
    delay=kind=='closed_delay'
    groups=({'delay':('fresh','front','wrist','both','state','all','skip')} if delay else
            {'graphs':('fp32','head','w8','dynamic'),'commands':('reference','next','reverse','k4','k8')})
    cases=set(itertools.product(SUITES,range(10),range(5)))
    table={family:{} for family in groups}
    with path.with_suffix('.csv').open(encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f):
            family='delay' if delay else r['family']
            name=r['mode']
            assert name in groups[family]
            k=(name,r['suite'],int(r['task']),int(r['episode']))
            actual=table[family]
            assert k not in actual and r['success'] in ('0','1')
            span=12 if delay else {'k4':4,'k8':8}.get(name,16)
            n=int(r['steps'])
            assert 0<n<=600 and (r['success']=='1' or n==600) and int(r['queries'])==(n+span-1)//span
            sig=tuple(r[x] for x in FINGERPRINTS)
            assert all(re.fullmatch('[a-f0-9]{64}',s) for s in sig)
            if delay:
                assert all(re.fullmatch('[a-f0-9]{64}',r[x]) for x in ('controls','first_chunk'))
                assert bool(re.fullmatch('[a-f0-9]{64}',r['at_second_query']))==(n>12)
            actual[k]=(int(r['success']),sig)
    for family,items in table.items():
        modes=groups[family]
        assert set(items)=={(m,*k) for m in modes for k in cases}
        for m in modes:
            record=meta['groups' if delay else family][m]
            counts=[sum(items[(m,s,t,i)][0] for i in range(5)) for s,t in itertools.product(SUITES,range(10))]
            assert record['wins']==sum(counts) and record['n']==200
            assert record['by_suite' if delay else 'suites']==[sum(counts[i:i+10]) for i in range(0,40,10)]
            if delay:
                assert record['by_task']==counts
        pairs=[(modes[0],m) for m in modes[1:]]+([('all','skip')] if delay else [])
        for a,b in pairs:
            saved=meta['pairs'][b+'_minus_'+a] if delay else meta[family][b]['paired']
            for target,count in zip(('by_id','identical_initial'),compare(items,a,b)):
                assert all(saved[target][k]==v for k,v in count.items())
        print(family,'核验记录',len(items))


def backend_pairs(folder):
    """Recount the two native-vs-ONNX tables and check the overlapping endpoints."""
    if not (folder/'deployment_040000.csv').exists():
        return
    cases=set(itertools.product(SUITES,range(10),range(5)))
    ref={}
    with (folder/'deployment_040000.csv').open(encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            if row['mode'] in ('reference','fp32'):
                k=(row['mode'],row['suite'],int(row['task']),int(row['episode']))
                assert k not in ref
                ref[k]=(int(row['success']),int(row['steps']))
    assert len(ref)==len(cases)*2
    for stem in ('native40_vs_ort','cpu40_vs_ort'):
        path=folder/(stem+'.json')
        meta=json.loads(path.read_text(encoding='utf-8'))
        saved={}
        with path.with_suffix('.csv').open(encoding='utf-8',newline='') as f:
            for r in csv.DictReader(f):
                k=(r['suite'],int(r['task']),int(r['episode']))
                assert k in cases and r['same_initial'] in ('True','False')
                same=r['same_initial']=='True'
                for side in ('a','b'):
                    assert (side,*k) not in saved and r['success_'+side] in ('0','1')
                    win,n=int(r['success_'+side]),int(r['steps_'+side])
                    assert 1<=n<=600 and (win or n==600)
                    if side=='b' or stem.startswith('native'):
                        assert ref[('fp32' if side=='b' else 'reference',*k)]==(win,n)
                    saved[(side,*k)]=(win,side=='a' or same)
        assert len(saved)==2*len(cases)==meta['n_all_a']+meta['n_all_b']
        for key,counts in zip(('overall','identical_initial'),compare(saved,'a','b')):
            if not counts['n']:
                assert key not in meta
                continue
            assert all(meta[key][k]==v for k,v in counts.items())
            assert meta[key]['delta_b_minus_a']==(counts['b_only']-counts['a_only'])/counts['n']
        for suite in SUITES:
            by_suite=compare({k:v for k,v in saved.items() if k[1]==suite},'a','b')[0]
            assert all(meta['per_suite'][suite][k]==v for k,v in by_suite.items())
        print(stem,'核验配对',len(cases),'初始指纹相同',counts['n'])


def forward(folder):
    """Recompute the didactic arithmetic independently with Python's standard library."""
    def equal(a,b,tol=2.e-6):
        assert abs(a-b)<tol,(a,b)
    for path in sorted(folder.glob('forward_??????.json')):
        data=json.loads(path.read_text())
        lang=data['language']
        assert data['steps'] in ([25000,35000],[25000,35000,40000]) and data['start']==32
        assert len(lang['tokens'])==len(lang['ids'])==19
        for x,y in zip(lang['first'],lang['unit'],strict=True):
            equal(x/lang['norm'],y)
        assert [o['step'] for o in data['observations']]==data['steps']
        for row in data['observations']:
            parent=folder.parent/row['name'].split('/')[0]
            # A single-clip exercise can be generated while the other jobs are still evaluating.
            if (parent/'summary.json').is_file():
                protocol=json.loads((parent/'summary.json').read_text())['protocol']
            else:
                protocol=json.loads((parent/'protocol.json').read_text())
            assert row['policy_sha256']==protocol['checkpoint_sha256']
            assert set(row['outputs'])==set(map(str,data['steps']))
            for label,c in row['outputs'].items():
                assert c['token']==1+7*14+7 and len(c['attention'])==8
                assert len(c['state'])==8 and len(c['prediction'])==16
                for view in range(2):
                    for i,pixel in enumerate(c['center'][view]):
                        x=(pixel/255-data['pixel_mean'][i])/data['pixel_std'][i]
                        equal(x,c['normalized'][view][i])
                    equal(c['gamma']*c['marked'][view]+c['beta'],c['film'][view])
                for q in c['attention']:
                    assert len(q)==3 and min(q)>=0
                    equal(sum(q),1)
                diffs=[]
                for t,chunk in enumerate(c['prediction']):
                    assert len(chunk)==7
                    for j,x in enumerate(chunk):
                        equal(c['standardized'][t][j]*data['std'][j]+data['mean'][j],x)
                        actual=max(-1.,min(1.,x)) if j<6 else (1 if x>=0 else -1)
                        equal(c['controls'][t][j],actual)
                        if int(label)==row['step']:
                            diffs.append(abs(x-row['reference'][t][j]))
                            equal(row['actual'][t][j],actual,.001 if j<6 else 1.e-6)
                if diffs:
                    assert max(diffs)<.001
                    equal(max(diffs),row['max_difference'])
        print(path.stem,'重算通过，固定输入与权重的组合',len(data['steps'])**2)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    default=ROOT/('examples' if (ROOT/'examples').is_dir() else 'runs')/'analysis'
    p.add_argument('--folder',type=Path,default=default)
    args=p.parse_args()
    if not __debug__:
        p.error('Do not disable integrity checks')
    count=sum(audit(args.folder,kind) for kind in ('history','extended'))
    print('复算通过，记录条数',count,'含 1,800 条原冻结试验记录。')
    for kind in ('closed_delay','deployment_040000'):
        controls(args.folder,kind)
    backend_pairs(args.folder)
    forward(args.folder)
    result=training(args.folder)
    if result:
        print('8 查询独立训练到',result[0],'步的评测已核对，共',result[1],'条记录，含重复起点。')
