"""Zero-copy JPEG index and reproducible anchor / positive sampling for LIBERO."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .data import ROOT, decode, resize


class Index:
    def __init__(self, directory=ROOT/'data/index'):
        directory = Path(directory)
        meta = json.loads((directory/'metadata.json').read_text())
        self.summary = json.loads((directory/'summary.json').read_text())
        self.paths = [ROOT/f for f in meta['files']]
        self.episodes = meta['episodes']
        self.labels = sorted({ep['language'] for ep in self.episodes})
        self.label_ids = [self.labels.index(ep['language']) for ep in self.episodes]
        self.maps = {}
        self.loc, self.state, self.action, self.episode = (
            np.load(directory/(name+'.npy'),mmap_mode='r',allow_pickle=False)
            for name in ('loc','state','action','episode'))

    def frames(self, i):
        fi = self.episodes[self.episode[i]]['file']
        if fi not in self.maps:
            self.maps[fi] = np.memmap(self.paths[fi],dtype=np.uint8,mode='r')
        buf = self.maps[fi]
        return tuple(decode(buf[o:o+n]) for o,n in self.loc[i])

    def select(self, split, suite=None, task=None):
        if split not in ('train','val','all'):
            raise ValueError(split)
        ids = [k for k,e in enumerate(self.episodes)
               if (split == 'all' or e['split']==split)
               and (suite is None or e['suite']==suite)
               and (task is None or e['language']==task)]
        return np.flatnonzero(np.isin(self.episode,ids))

    def target(self, i, chunk=16):
        ep = self.episodes[self.episode[i]]
        available = min(ep['start'] + ep['length'] - i, chunk)
        valid = np.arange(chunk) < available
        target = np.zeros((chunk,7), dtype=np.float32)
        target[valid] = self.action[i:i+available]
        return target,valid

    def second(self, i, rng, window):
        ep = self.episodes[self.episode[i]]
        lo = max(ep['start'], i-window)
        hi = min(ep['start']+ep['length']-1, i+window)
        if hi <= lo:
            raise ValueError('No temporal pair at this frame')
        # Sample uniformly over all other frame indices in the interval.
        k = int(rng.integers(lo,hi))
        return k + int(k >= i)


def jitter(img, rng):
    # The paper specifies a crop area range but not the aspect-ratio range,
    # interpolation, jitter amplitude or order. Use a square, then contrast/brightness.
    h,w = img.shape[:2]
    side = round(min(h,w)*np.sqrt(rng.uniform(.85,1.)))
    row, col = int(rng.integers(h-side+1)), int(rng.integers(w-side+1))
    cut = resize(img[row:row+side, col:col+side], interp='pil')
    a,b = rng.uniform(.8,1.2,2)
    return np.clip(((cut.astype('float32')-127.5)*a + 127.5)*b,0,255).astype('uint8')


MODES = {
    # pair type, augment scene, augment wrist
    'bc':('none',False,False),
    'bc_aug':('none',True,False),
    'same':('same',False,False),
    'simclr':('same',True,True),
    'tcn':('temporal',False,False),
    'atc':('temporal',True,False),
}


class Examples(Dataset):
    """Example j always chooses the same anchor for a given split and seed."""
    def __init__(self, index, total, mode='bc', split='train', seed=0, window=8,
                 suite=None, task=None, start=0, anchors=None):
        self.idx = index
        self.frame_ids = index.select(split,suite,task) if anchors is None else np.asarray(anchors)
        if not len(self.frame_ids):
            raise ValueError('No frames for this filter')
        self.total, self.seed, self.start = total, seed, start
        self.window = window
        self.pair, self.aug_scene, self.aug_wrist = MODES[mode]

    def __len__(self):
        return self.total

    def __getitem__(self, j):
        rng = np.random.default_rng([self.seed,j+self.start])
        i = int(rng.choice(self.frame_ids))
        t = [i]
        if self.pair == 'temporal':
            t.append(self.idx.second(i,rng,self.window))
        elif self.pair == 'same':
            t.append(i)
        target, mask = self.idx.target(i)
        images = []
        for k in t:
            a,w = self.idx.frames(k)
            a = jitter(a,rng) if self.aug_scene else resize(a,interp='pil')
            w = jitter(w,rng) if self.aug_wrist else resize(w,interp='pil')
            images.append((a,w))
        return dict(images=np.array(images),state=self.idx.state[t],target=target,
                    mask=mask,label=self.idx.label_ids[self.idx.episode[i]],time=np.array(t))

