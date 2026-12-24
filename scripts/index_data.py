"""Read every demonstration once and index its two in-place JPEG streams.

Rows point at bytes inside the original uncompressed TFRecords. No second copy
of the 10 GB dataset is needed. No initial state or action is copied from rollouts.
"""
from pathlib import Path
import json
import struct
from collections import Counter, defaultdict
import argparse
import numpy as np
from tfrecord import example_pb2
from microvla.data import SUITES, ROOT, shards
from microvla.model import SEQ_SHA


def file_index(path):
    with open(path,'rb') as reader:
        while header := reader.read(12):
            length = struct.unpack('<Q',header[:8])[0]
            offset = reader.tell()
            block = reader.read(length)
            if len(block) != length or len(reader.read(4)) != 4:
                raise ValueError(f'Incomplete TFRecord {path}')
            row = example_pb2.Example.FromString(block).features.feature
            def floats(key, dim):
                return np.array(row['steps/'+key].float_list.value, dtype=np.float32).reshape(-1, dim)
            def byte_strings(key):
                return row['steps/'+key].bytes_list.value
            labels = byte_strings('language_instruction')
            states, actions = floats('observation/state',8), floats('action',7)
            n = len(actions)
            if n == 0 or not (len(labels) == len(states) == n and len(set(labels)) == 1
                              and np.isfinite(states).all() and np.isfinite(actions).all()):
                raise ValueError(f'Invalid episode {path}:{offset}')
            if sum(row['steps/is_first'].int64_list.value) != 1 or sum(row['steps/is_last'].int64_list.value) != 1:
                raise ValueError('Invalid boundaries')
            pos = np.zeros((n,2,2),dtype=np.int64)
            for j,view in enumerate(['image','wrist_image']):
                images = byte_strings('observation/'+view)
                if len(images) != n:
                    raise ValueError('Mismatched image count')
                start = 0
                for i,blob in enumerate(images):
                    k = block.find(blob, start)
                    if k < 0 or not blob.startswith(b'\xff\xd8'):
                        raise ValueError(f'Invalid frame {path}:{i}')
                    pos[i,j] = (offset+k, len(blob))
                    start = k + len(blob)
            yield labels[0].decode('utf8'), states, actions, pos


def build(holdout=3, seed=2026, partial=False):
    out=ROOT/'data/index'
    out.mkdir(exist_ok=True)
    files, episodes, arrays = [],[],defaultdict(list)
    by_task=defaultdict(list)
    summary={}
    size=0
    for suite in SUITES:
        items=shards(suite)
        if not items:
            raise FileNotFoundError(suite)
        info=json.loads((items[0].parent/'dataset_info.json').read_text())
        expected=list(map(int,info['splits'][0]['shardLengths']))
        if not partial and len(expected)!=len(items):
            raise RuntimeError('Incomplete download. Use --partial to index a subset only.')
        before, first=size,len(episodes)
        for path in items:
            fi=len(files)
            files.append(str(path.relative_to(ROOT)))
            count=0
            for i,(label,states,actions,pos) in enumerate(file_index(path)):
                n=len(actions)
                ei=len(episodes)
                episodes.append(dict(uid=f'{path.name}:{i}',suite=suite, file=fi, start=size, length=n, language=label))
                by_task[(suite,label)].append(ei)
                arrays['state'].append(states)
                arrays['action'].append(actions)
                arrays['loc'].append(pos)
                arrays['episode'].append(np.full(n,ei,dtype=np.int32))
                size+=n
                count+=1
            if count != expected[int(path.name.split('tfrecord-')[1][:5])]:
                raise ValueError(f'Wrong episode count for {path}')
            print(path.name, count, 'episodes, cumulative steps',size,flush=True)
        summary[suite]=dict(episodes=len(episodes)-first,frames=size-before,
                            tasks=sum(s==suite for s,_ in by_task))
    rng=np.random.default_rng(seed)
    for indices in by_task.values():
        perm = rng.permutation(indices)
        nval = min(holdout,len(indices)-1)
        for rank, ei in enumerate(perm):
            episodes[ei]['split']='val' if rank<nval else 'train'
    tables={k:np.concatenate(v) for k,v in arrays.items()}
    for k,v in tables.items():
        np.save(out/(k+'.npy'),v)
    stats={}
    for split in ['train','val','all']:
        selected=[i for i,ep in enumerate(episodes) if split=='all' or ep['split']==split]
        a=tables['action'][np.isin(tables['episode'],selected)]
        if not len(a):
            continue
        stats[split]=dict(episodes=len(selected),frames=len(a),mean=a.mean(0,dtype='float64').tolist(),
                          std=a.std(0,dtype='float64').tolist(),gripper=np.unique(a[:,6]).tolist())
    m=dict(files=files, episodes=episodes, split_seed=seed, holdout=holdout, partial=partial)
    (out/'metadata.json').write_text(json.dumps(m,indent=1)+'\n')
    info=dict(per_suite=summary,by_split=stats,num_tasks=len(by_task),shards=len(files))
    (out/'summary.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info, indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--holdout',type=int,default=3)
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    if args.holdout < 0:
        p.error('holdout must be non-negative')
    build(holdout=args.holdout,partial=args.partial)

