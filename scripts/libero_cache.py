"""One image pass shared by low-budget LIBERO BC, InfoNCE and JEPA studies.
This is a frozen-vision extension and never substitutes for raw-image ATC training.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from microvla.indexed import Index
from microvla.data import ROOT,resize,transform
from microvla.train import initialize
from microvla.predictive import spatial_target,POOL_DIM

DEST=ROOT/'data/libero-features'
STRIDE=4
BLOCK=1024


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def provenance(ids):
    return dict(stride=STRIDE,images='full,upright,PIL-bilinear224,ImageNet',
                index=digest(ROOT/'data/index/metadata.json'),
                vision=digest(ROOT/'weights/theia/model.safetensors'),
                count=len(ids),ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                token_shape=[len(ids),2,197,192],pooled_shape=[len(ids),POOL_DIM],
                storage='fp16 tokens, derived fp32 quadrant means')


def anchors(idx):
    return np.array([i for e in idx.episodes for i in range(e['start'],e['start']+e['length'],STRIDE)],
                    dtype=np.int64)


class Frames(Dataset):
    def __init__(self,idx,ids):
        self.idx,self.ids=idx,ids
    def __len__(self):
        return len(self.ids)
    def __getitem__(self,i):
        return np.stack([resize(img,interp='pil') for img in self.idx.frames(self.ids[i])])


def write_card(meta):
    card=DEST/'card.json'
    tmp=card.with_suffix('.part')
    tmp.write_text(json.dumps(meta,indent=2)+'\n')
    tmp.replace(card)


def load_cache(idx,verify=False):
    ids=anchors(idx)
    card=json.loads((DEST/'card.json').read_text())
    if card.get('meta')!=provenance(ids) or not card.get('complete'):
        raise ValueError('Incomplete or mismatched frozen feature cache')
    if verify:
        for name,expected in card['sha256'].items():
            if digest(DEST/name)!=expected:
                raise ValueError('Damaged '+name)
    tok=np.load(DEST/'tokens.npy',mmap_mode='r',allow_pickle=False)
    pooled=np.load(DEST/'pooled.npy',mmap_mode='r',allow_pickle=False)
    assert tok.dtype==np.float16 and list(tok.shape)==card['meta']['token_shape']
    assert pooled.dtype==np.float32 and list(pooled.shape)==card['meta']['pooled_shape']
    return ids,tok,pooled,card


@torch.inference_mode()
def build(args):
    torch.set_num_threads(args.threads)
    idx=Index()
    ids=anchors(idx)
    meta=provenance(ids)
    DEST.mkdir(exist_ok=True)
    card=DEST/'card.json'
    names=['tokens.npy','pooled.npy']
    if card.exists():
        status=json.loads(card.read_text())
        if status['meta']!=meta:
            raise ValueError('Existing cache differs in frame IDs, weights or image processing')
        if status.get('complete'):
            load_cache(idx,True)
            print('Verified both cache hashes',meta['count'])
            return
    else:
        if args.verify:
            raise FileNotFoundError(card)
        status=dict(meta=meta,done=0,complete=False)
        write_card(status)
    if args.verify:
        raise ValueError('Run cache creation first')
    start=status['done']
    print('Start at',start,'of',len(ids),'anchors',flush=True)
    mode='r+' if start else 'w+'
    feat,pooled=[np.lib.format.open_memmap(DEST/name,mode=mode,dtype=dt,shape=tuple(shape))
                 for name,dt,shape in zip(names,(np.float16,np.float32),(meta['token_shape'],meta['pooled_shape']))]
    vit=initialize(idx).vision.vit.to(args.device).eval()
    dataloader=DataLoader(Frames(idx,ids[start:]),batch_size=args.batch,num_workers=args.workers)
    pos=start
    tic=time.monotonic()
    for pair in dataloader:
        x=transform(pair.to(args.device),device=args.device)
        cur=vit(x.flatten(0,1)).reshape(-1,2,197,192).cpu().half()
        if not torch.isfinite(cur).all():
            raise ValueError('Non-finite tokens')
        end=pos+len(cur)
        feat[pos:end]=cur.numpy()
        pooled[pos:end]=spatial_target(cur).numpy()
        pos=end
        if pos-status['done']>=BLOCK or pos==len(ids):
            feat.flush()
            pooled.flush()
            status['done']=pos
            write_card(status)
            print('anchors',pos,'per second',round((pos-start)/(time.monotonic()-tic),2),flush=True)
    assert pos==len(ids)
    status.update(complete=True,sha256={n:digest(DEST/n) for n in names})
    write_card(status)
    print('Verified shapes and hashed files',status,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--verify',action='store_true')
    build(p.parse_args())
