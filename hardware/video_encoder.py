"""Offline video features for a controlled SO-101 experiment. No live camera or robot.

The official V-JEPA 2.1 ViT-B encoder is frozen. Each 4-frame input ends at
the action anchor, including if this means repeating an episode's first frame.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import imageio_ffmpeg
import numpy as np
from PIL import Image
import torch
from hardware.fruit_data import COMMIT,STRIDE,metadata,DEST,CAMERAS
from microvla.data import ROOT,transform
from scripts.prepare_jepa import prepare,MODEL,REPO
from scripts.prepare_sources import digest

CACHE=ROOT/'data/so101-vjepa'
PLAN=ROOT/'references/video-plan.md'
MODES=('image224','clip224','repeat224','image384','clip384')


def load(device):
    # The checked-out hub module defines an internal development URL. Use the
    # constructor only. Resolve the actual weights from the pinned local file.
    prepare(True)
    sys.path.insert(0,str(REPO))
    try:
        from src.hub.backbones import vjepa2_1_vit_base_384,_clean_backbone_key
        v,p=vjepa2_1_vit_base_384(pretrained=False)
    finally:
        sys.path.pop(0)
    raw=torch.load(MODEL,weights_only=True,mmap=True,map_location='cpu')
    for model,key,count in ((v,'ema_encoder',86833152),(p,'predictor',22874752)):
        model.load_state_dict(_clean_backbone_key(dict(raw[key])),strict=True)
        assert sum(x.numel() for x in model.parameters())==count
        print('strict',key,'keys',len(raw[key]),'parameters',count,flush=True)
    del raw,p
    return v.eval().requires_grad_(False).to(device)


def frames(ep,size,first=None):
    """Return [anchor,camera,height,width,RGB], RGB in byte range."""
    videos=[]
    for view in CAMERAS:
        file=DEST/f"videos/chunk-000/observation.images.{view}/episode_{ep['episode_index']:06}.mp4"
        gen=imageio_ffmpeg.read_frames(str(file),pix_fmt='rgb24',input_params=['-threads','2'],
                                       output_params=['-threads','1','-fps_mode','passthrough'])
        single=[]
        try:
            meta=next(gen)
            assert meta['size']==(640,480) and abs(meta['fps']-30)<.01
            n=0
            for t,buf in enumerate(gen):
                n+=1
                if t%STRIDE==0:
                    frame=Image.frombytes('RGB',(640,480),buf)
                    single.append(np.asarray(frame.resize((size,size),Image.Resampling.BILINEAR)))
                    if first and len(single)==first:
                        break
        finally:
            gen.close()
        if not first and n!=ep['length']:
            raise ValueError('Unaligned video frames')
        videos.append(single)
    return np.stack(videos,axis=1)


def history(ix,mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode.startswith('image'):
        return ix[:,None]
    if mode.startswith('repeat'):
        return ix[:,None].expand(-1,4)
    return (ix[:,None]-torch.arange(3,-1,-1)).clamp_min(0)


def make_input(buf,ix,mode,device):
    # buf has already been transformed and contains only this episode.
    block=buf[history(ix,mode)]               # [batch,time,camera,RGB,H,W]
    return block.permute(0,2,3,1,4,5).flatten(0,1).contiguous().to(device)


def forward(model,x):
    n,c,t,h,w=x.shape
    assert c==3 and h==w and h in (224,384) and t in (1,4)
    tokens=model(x)
    assert tokens.shape==(n,max(1,t//2)*(h//16)**2,768)
    return tokens.mean(1).reshape(n//2,2,768)


def cfg(mode,device):
    assert mode in MODES
    return dict(mode=mode,view_size=int(mode[-3:]),cameras=CAMERAS,stride=STRIDE,
                revision=(ROOT/'sources/vjepa2-commit.txt').read_text().strip(),
                weights=(ROOT/'sources/vjepa2-weight.sha256').read_text().split()[0],
                data=COMMIT,torch=str(torch.__version__),device=device,plan=digest(PLAN),
                image='full frame PIL bilinear and ImageNet normalization',storage='float32',
                source=digest(Path(__file__)))


def path(root,mode,ep):
    return root/mode/f"e{ep['episode_index']:03}.npz"


def protocol(mode,device):
    return json.dumps(cfg(mode,device),sort_keys=True)


def verify(p,ep,spec):
    with np.load(p,allow_pickle=False) as z:
        assert z['protocol'].item()==spec and int(z['id'])==ep['episode_index']
        assert int(z['length'])==ep['length']
        a=z['pooled']
        assert a.shape==(len(range(0,ep['length'],STRIDE)),2,768)
        assert a.dtype==np.float32 and np.isfinite(a).all()
        return dict(episode=ep['episode_index'],size=len(a),seconds=float(z['elapsed']),sha256=digest(p))


@torch.inference_mode()
def extract(a):
    torch.set_num_threads(a.threads)
    assert digest(PLAN)==PLAN.with_suffix('.sha256').read_text().split()[0]
    rows=metadata()
    missing={}
    for mode in a.modes:
        (a.out/mode).mkdir(parents=True,exist_ok=True)
        spec=protocol(mode,a.device)
        report=[]
        for ep in rows[a.begin:a.end]:
            p=path(a.out,mode,ep)
            if p.exists():
                report.append(verify(p,ep,spec))
            elif a.verify:
                raise FileNotFoundError(p)
            else:
                missing.setdefault(ep['episode_index'],[]).append(mode)
        if a.verify:
            assert len(report)==len(rows) and sum(r['size'] for r in report)==9923
            meta=dict(spec=json.loads(spec),records=report,anchors=sum(r['size'] for r in report),
                      seconds=sum(r['seconds'] for r in report))
            (a.out/mode/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
            print('Verified',mode,len(report),meta['anchors'],round(meta['seconds'],2),flush=True)
    if not missing:
        return
    v=load(a.device)
    print(len(missing),'episodes remaining, modes',a.modes,'batch',a.batch,'threads',a.threads,flush=True)
    for i,modes in missing.items():
        ep=rows[i]
        for size in sorted(set(int(mode[-3:]) for mode in modes)):
            start=time.perf_counter()
            images=frames(ep,size)
            buf=transform(images)
            elapsed=time.perf_counter()-start
            del images
            groups=torch.arange(len(buf)).split(a.batch)
            for mode in modes:
                if int(mode[-3:])!=size:
                    continue
                start=time.perf_counter()
                embedding=[]
                for ix in groups:
                    x=make_input(buf,ix,mode,a.device)
                    embedding.append(forward(v,x).cpu())
                pooled=torch.cat(embedding).numpy()
                cost=time.perf_counter()-start
                assert np.isfinite(pooled).all()
                dst=path(a.out,mode,ep)
                tmp=dst.with_suffix(f'.{os.getpid()}.part.npz')
                np.savez(tmp,pooled=pooled,id=i,protocol=protocol(mode,a.device),elapsed=cost,
                         length=ep['length'],decode_seconds=elapsed,batch=a.batch,threads=a.threads)
                tmp.replace(dst)
                print(i,mode,len(buf),'anchors',round(cost,2),'s',flush=True)
            del buf


@torch.inference_mode()
def bench(a):
    torch.set_num_threads(a.threads)
    v=load(a.device)
    result={}
    ep=metadata()[193]
    for mode in a.modes:
        buf=transform(frames(ep,int(mode[-3:]),first=5))
        x=make_input(buf,torch.tensor([4]),mode,a.device)
        def sync():
            if a.device=='cuda':
                torch.cuda.synchronize()
        for _ in range(3):
            y=forward(v,x)
        sync()
        if a.device=='cuda':
            torch.cuda.reset_peak_memory_stats()
        samples=[]
        for j in range(a.n):
            start=time.perf_counter()
            h=forward(v,x)
            sync()
            samples.append((time.perf_counter()-start)*1000)
        assert torch.isfinite(y).all() and torch.allclose(y,h)
        result[mode]=dict(views=2,frames=x.shape[2],image_size=x.shape[-1],
                          parameters=sum(z.numel() for z in v.parameters()),device=a.device,
                          gpu_name=torch.cuda.get_device_name() if a.device=='cuda' else None,
                          peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if a.device=='cuda' else None,
                          median_ms=float(np.median(samples)),p95_ms=float(np.percentile(samples,95)),
                          samples_ms=samples,protocol=cfg(mode,a.device))
        print(mode,'p50 ms',result[mode]['median_ms'],'p95 ms',result[mode]['p95_ms'],
              'peak MiB',result[mode]['peak_allocated_mib'],flush=True)
        del x,buf,y,h
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--threads',type=int,default=12)
    parser.add_argument('--modes',choices=MODES,nargs='+',default=MODES)
    parser.add_argument('--begin',type=int,default=0)
    parser.add_argument('--end',type=int,default=200)
    parser.add_argument('--batch',type=int,default=2)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--bench',action='store_true')
    parser.add_argument('--n',type=int,default=30)
    args=parser.parse_args()
    if not 0<=args.begin<args.end<=200 or args.threads<1 or args.batch<1 or args.n<1:
        parser.error('Invalid index, thread or batch argument.')
    if args.bench:
        if args.verify:
            parser.error('Select one operation.')
        args.out=args.out or ROOT/f'runs/analysis/video_{args.device}.json'
        bench(args)
    else:
        args.out=args.out or CACHE
        extract(args)
