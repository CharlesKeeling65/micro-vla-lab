"""Read the recorded SO-101 LeRobot v2.1 fruit data. This never opens hardware."""
from collections import Counter
import json
import argparse
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
import imageio_ffmpeg
from PIL import Image
from safetensors.torch import load_file
from microvla.vision import TheiaViT
from microvla.data import resize,transform,ROOT
from hardware.fetch_fruit import DEST,COMMIT

CACHE=ROOT/'data/so101-features'
CAMERAS=('front','wrist')
JOINTS=['shoulder_pan.pos','shoulder_lift.pos','elbow_flex.pos','wrist_flex.pos','wrist_roll.pos','gripper.pos']
TEXT=['Grab a banana and put it on the plate','Grab an apple and put it on the plate','Grab an orange and put it on the plate']
FRUITS=('banana','apple','orange')
STRIDE=4
CHUNK=16


def canonical(text):
    return TEXT.index(text.replace('Grab a orange ','Grab an orange '))


def metadata():
    info=json.loads((DEST/'meta/info.json').read_text())
    if not (info['codebase_version']=='v2.1' and info['robot_type']=='so101_follower'
            and info['fps']==30 and info['total_episodes']==200):
        raise ValueError('Different dataset format')
    for k in ('action','observation.state'):
        if info['features'][k]['names']!=JOINTS:
            raise ValueError('Unexpected joint order')
    episodes=[json.loads(row) for row in (DEST/'meta/episodes.jsonl').read_text().splitlines()]
    for i,e in enumerate(episodes):
        if e['episode_index']!=i or len(e['tasks'])!=1:
            raise ValueError(i)
        e['label']=canonical(e['tasks'][0])
        e['val']=False
    assert len(episodes)==200 and sum(e['length'] for e in episodes)==39394
    # Hold out the last fifth by ID within each fruit. We do not know session IDs.
    for c in range(3):
        rows=[e for e in episodes if e['label']==c]
        for e in rows[-(len(rows)//5):]:
            e['val']=True
    return episodes


def demo(ep):
    i=ep['episode_index']
    sample=pq.read_table(DEST/f'data/chunk-000/episode_{i:06}.parquet')
    idx=np.arange(len(sample))
    tasks=[json.loads(t)['task'] for t in (DEST/'meta/tasks.jsonl').read_text().splitlines()]
    assert len(sample)==ep['length'] and np.array_equal(sample['frame_index'].to_numpy(),idx)
    assert np.allclose(sample['timestamp'].to_numpy(),idx/30,rtol=1e-5,atol=1e-5)
    assert (sample['episode_index'].to_numpy()==i).all()
    assert all(tasks[int(k)]==ep['tasks'][0] for k in set(sample['task_index'].to_pylist()))
    state,action=[np.array(sample[k].to_pylist(),dtype=np.float32) for k in ['observation.state','action']]
    assert state.shape==action.shape==(len(idx),6)
    assert np.isfinite(state).all() and np.isfinite(action).all()
    return state,action


def video(ep,view,first_only=False):
    i=ep['episode_index']
    p=DEST/f'videos/chunk-000/observation.images.{view}/episode_{i:06}.mp4'
    frames=imageio_ffmpeg.read_frames(str(p),pix_fmt='rgb24',input_params=['-threads','2'],
                                      output_params=['-threads','1','-fps_mode','passthrough'])
    try:
        meta=next(frames)
        assert meta['size']==(640,480) and abs(meta['fps']-30)<.01
        out=[]
        count=0
        for t,buf in enumerate(frames):
            count+=1
            if t%STRIDE==0:
                img=np.frombuffer(buf,dtype=np.uint8).reshape(480,640,3)
                out.append(resize(img,interp='pil'))
            if first_only:
                break
    finally:
        frames.close()
    if not first_only and count!=ep['length']:
        raise ValueError(f'Camera alignment problem {p}, {count} vs {ep["length"]}')
    return np.array(out)


def decode(ep,first_only=False):
    state,action=demo(ep)
    images=np.stack([video(ep,v,first_only) for v in CAMERAS],axis=1)
    return images,state,action


def offsets(state,action):
    """Target = recorded position command at t+h minus observed position at t."""
    anchors=np.arange(0,len(state),STRIDE)
    rows=anchors[:,None]+np.arange(CHUNK)[None,:]
    mask=rows<len(action)
    target=action[np.minimum(rows,len(action)-1)]-state[anchors,None,:]
    target[~mask]=0.
    return state[anchors],target,mask


def theia(device):
    vision=TheiaViT()
    d=load_file(str(ROOT/'weights/theia/model.safetensors'))
    prefix='backbone.model.'
    vision.load_state_dict({k[len(prefix):]:v for k,v in d.items() if k.startswith(prefix)},strict=True)
    return vision.to(device).eval()


def cache_path(ep):
    return CACHE/f"ep{ep['episode_index']:03}.npz"


@torch.inference_mode()
def cache(device,threads,batch,begin=0,end=200):
    from concurrent.futures import ThreadPoolExecutor
    from collections import deque
    torch.set_num_threads(threads)
    rows=metadata()
    net=theia(device)
    CACHE.mkdir(exist_ok=True,parents=True)
    todo=[e for e in rows[begin:end] if not cache_path(e).exists()]
    print('Missing',len(todo),'of',end-begin,'episodes',flush=True)
    preview=ROOT/'runs/fruit'
    preview.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        queue=deque()
        todo=iter(todo)
        def enqueue():
            if (e:=next(todo,None)) is not None:
                queue.append((e,pool.submit(decode,e)))
        for _ in range(3):
            enqueue()
        while queue:
            e,future=queue.popleft()
            imgs,state,action=future.result()
            enqueue()
            s,t,m=offsets(state,action)
            assert len(s)==len(imgs)
            tokens=[]
            for offset in range(0,len(imgs),batch):
                x=transform(imgs[offset:offset+batch],device)
                v=net(x.flatten(0,1)).reshape(-1,2,197,192)
                tokens.append(v.cpu().half().numpy())
            tok=np.concatenate(tokens)
            if not np.isfinite(tok).all():
                raise ValueError('Nonfinite visual tokens')
            path=cache_path(e)
            temp=path.with_suffix('.part.npz')
            np.savez(temp,commit=COMMIT,stride=STRIDE,frame_state=s,offsets=t,mask=m,features=tok)
            temp.replace(path)
            if e['episode_index'] in (173,183,193):
                Image.fromarray(np.hstack(imgs[0])).save(preview/(FRUITS[e['label']]+'.png'))
            print(e['episode_index'],e['length'],len(s),path.name,flush=True)
    print('Validating',flush=True)
    count=0
    for e in rows[begin:end]:
        with np.load(cache_path(e),allow_pickle=False) as d:
            assert d['commit'].item()==COMMIT and d['stride']==STRIDE
            n=len(range(0,e['length'],STRIDE))
            assert d['features'].shape==(n,2,197,192)
            assert d['mask'].shape==(n,CHUNK)
            count+=n
    print('Validated',end-begin,'episodes,',count,'anchors',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--threads',type=int,default=6)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--begin',type=int,default=0)
    p.add_argument('--end',type=int,default=200)
    a=p.parse_args()
    if not (0<=a.begin<a.end<=200 and min(a.threads,a.batch)>0):
        p.error('Select positive counts and episodes 0-199 inclusive')
    cache(a.device,a.threads,a.batch,a.begin,a.end)

