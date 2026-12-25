"""Verify the time base, image order and gripper track of the task-zero simulation clips.

The extra recorded frame is the terminal observation, not another action.
No user recordings, camera APIs or motor interfaces are used.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import re

import imageio_ffmpeg
import numpy as np

from scripts.training_report import ROOT, SUITES, FULL, group, task_labels, file
from scripts.preserve import digest


def compare_frames(frames, rgb, steps):
    """Count all decoded frames. Compare every policy query against its lossless reference."""
    if rgb.shape!=((steps+15)//16,2,256,256,3) or rgb.dtype!=np.uint8:
        raise ValueError('Expected uint8 front/wrist RGB at all query times')
    n=0
    observed=[]
    for t,raw in enumerate(frames):
        n+=1
        if t%16 or t>=steps:
            continue
        decoded=np.frombuffer(raw,dtype=np.uint8).reshape(256,512,3).astype(np.int16)
        pair=rgb[t//16]
        right=float(np.abs(decoded-np.hstack(pair)).mean())
        swapped=float(np.abs(decoded-np.hstack(pair[::-1])).mean())
        if right>=8 or swapped<=right:
            raise ValueError(f'Wrong views or alignment at t={t}: MAE {right}, swapped {swapped}')
        observed.append((right,swapped))
    if n!=steps+1 or len(observed)!=len(rgb):
        raise ValueError(f'Expected {steps+1} frames and {len(rgb)} query times, found {n}, {len(observed)}')
    return np.array(observed)


def check_clip(path,row):
    p=path/row['video']
    if not re.fullmatch(r'(?:spatial|object|goal|ten)_0\d_00\.mp4',row['video']):
        raise ValueError(row['video'])
    n=row['steps']
    with np.load(p.with_suffix('.npz'),allow_pickle=False) as sample:
        rgb=sample['rgb_at_replans']
        g=sample['executed'][:,6]
    assert g.shape==(n,) and np.isin(g,[-1,1]).all()
    frames=imageio_ffmpeg.read_frames(str(p),pix_fmt='rgb24',
        input_params=['-threads','1'],output_params=['-threads','1','-fps_mode','passthrough'])
    try:
        md=next(frames)
        assert md['fps']==20 and md['size']==(512,256) and md['codec']=='h264'
        err=compare_frames(frames,rgb,n)
    finally:
        frames.close()
    return dict(name=p.stem,n=n,win=bool(row['success']),initial_grip=int(g[0]),
                switches=(np.flatnonzero(np.diff(g))+1).tolist(),
                movie_sha256=digest(p),array_sha256=digest(p.with_suffix('.npz')),
                queries=len(err),max_query_mae=err[:,0].max().item(),min_swapped_mae=err[:,1].min().item())


def audit(run,step):
    source=run/FULL[step]
    model=run/'atc_b128'/f'step_{step:06}.pt'
    summary=file(source/'summary.json')
    expected=digest(model)
    protocol=summary['protocol']
    assert protocol['recipe']['variant']=='paper'
    labels=task_labels()
    totals,rows=group(source,expected,protocol['recipe'],True,labels)
    clips=[]
    for s in SUITES:
        for i in range(10):
            item=check_clip(source,rows[s,i,0])
            item.update(language=labels[s,i,0]['language'],task_wins=totals['by_task'][len(clips)])
            clips.append(item)
    assert len(clips)==40
    stats=dict(step=step,policy_sha256=expected,frames=sum(x['n']+1 for x in clips),
               queries=sum(x['queries'] for x in clips),successes=sum(x['win'] for x in clips),
               max_query_mae=max(x['max_query_mae'] for x in clips),
               min_swapped_mae=min(x['min_swapped_mae'] for x in clips))
    return dict(**stats,clips=clips)


def write(run,record):
    folder=run/'analysis'
    folder.mkdir(parents=True,exist_ok=True)
    step=record['step']
    out=folder/f'replays_{step:06}'
    table=[f'# 第 {step:,} 步的 40 段首例录像','',
           '每个任务只留 00 号起点的双摄录像。左侧是外部相机，右侧是腕部。点任务名看视频，点数字文件看原始数据。请同时核对 50 个起点的总成功数。','',
           f"逐帧解码 {record['frames']:,} 帧，核对 {record['queries']:,} 次重规划。每秒 20 帧，额外的末帧没有新动作。首次开合是指令符号变化，不能证明物体已经被抓住。",'',
           '| 编号 | 任务与录像 | 首例 | 成功数 | 步数 | 首次开合 t | 原始数据 |',
           '|---|---|---|---:|---:|---:|---|']
    for r in record['clips']:
        prefix=f"../{FULL[step]}/{r['name']}"
        title=r['language']
        state='完成' if r['win'] else '未完成'
        first=r['switches'][0] if r['switches'] else '无变化'
        table.append(f"| {r['name'][:-3]} | [{title}]({prefix}.mp4) | {state} | {r['task_wins']}/50 | {r['n']} | {first} | [NPZ]({prefix}.npz) · [记录]({prefix}.json) |")
    out.with_suffix('.md').write_text('\n'.join(table)+'\n',encoding='utf-8')
    out.with_suffix('.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n',encoding='utf-8')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,default=ROOT/'runs')
    p.add_argument('--step',type=int,choices=sorted(FULL),required=True)
    a=p.parse_args()
    if not __debug__:
        p.error('Do not disable assertions')
    result=audit(a.runs,a.step)
    write(a.runs,result)
    print({k:v for k,v in result.items() if k!='clips'})

