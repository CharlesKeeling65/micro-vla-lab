"""Recover forward choices from public weights using demonstrations, never eval episodes."""
from pathlib import Path
import argparse
import itertools
import json
import time
from dataclasses import asdict, replace
import torch
import numpy as np
from microvla.data import sample_demos, resize, transform
from microvla.model import Recipe, static_recipe, load_policy

class Probe:
    def __init__(self, device='cuda', episodes=4, frames=4, shard=0, seed=18, variant="seqgru"):
        self.device = device
        self.net = load_policy(device, recipe=static_recipe("big") if variant=="big" else None)
        self.defaults = asdict(self.net.recipe)
        self.enc = {}
        self.vec = {}
        raw, texts, states, targets, keys = sample_demos(episodes, frames, shard, seed)
        self.raw, self.texts, self.keys = raw, texts, keys
        self.states = torch.tensor(states, device=device)
        self.y = self.net.normalize(torch.tensor(targets, device=device))
        self.index = {v:i for i,v in enumerate(sorted(set(texts)))}
        self.ids = torch.tensor([self.index[t] for t in texts],device=device)
        print('samples',len(self.y),'zero baseline',self.y.abs().mean().item(),
              'mean abs/dim',self.y.abs().mean((0,1)).cpu().numpy(),flush=True)

    def get_tokens(self, rot=0, wristrot=None, crop=1., norm='imagenet', interp='linear'):
        if wristrot is None:
            wristrot = rot
        key = (rot, wristrot, crop, norm, interp)
        if key not in self.enc:
            imgs = np.array([[resize(a, crop, rot, interp), resize(w, 1., wristrot, interp)]
                             for a,w in self.raw])
            x = transform(imgs,self.device,norm)
            self.enc[key] = torch.cat([self.net.images(m[:,0], m[:,1]) for m in x.split(24)])
        return self.enc[key]

    def embeddings(self, r):
        key = r.special, r.text_scale, r.text_readout, r.text_norm
        if key not in self.vec:
            self.vec[key] = self.net.text_adapter(list(self.index), r)[self.ids]
        return self.vec[key]

    def evaluate(self, verbose=False, **config):
        opt = {k:config.pop(k) for k in ('rot','wristrot','crop','normimg','interp') if k in config}
        if 'normimg' in opt:
            opt['norm'] = opt.pop('normimg')
        r = Recipe(**{**self.defaults, **config})
        self.net.recipe = r
        tokens = self.get_tokens(**opt)
        vec = self.embeddings(r)
        features = self.net.features(tokens, vec, self.states)
        yhat = self.net.head(features, r)
        loss = (yhat - self.y).abs().mean()
        if verbose:
            p, y = self.net.denormalize(yhat), self.net.denormalize(self.y)
            print('token/text/z rms',*[t.square().mean().sqrt().item() for t in (tokens,vec,features)],
                  'MAE',round(loss.item(),4),'per dim',(yhat - self.y).abs().mean((0,1)).cpu().numpy())
            print('grip sign', (p[:,:,6]*y[:,:,6]>0).float().mean().item(), 'mean gripper deviation',
                  (p[:,:,6].abs()-1).abs().mean().item())
            print('pred/true raw\n',torch.stack((p[:4,0],y[:4,0]),dim=1).cpu().numpy().round(3))
        return loss.item()

    def sweep(self, base, opts, top=4):
        t = time.monotonic()
        res = []
        for vs in itertools.product(*opts.values()):
            local = dict(zip(opts, vs))
            loss = self.evaluate(**{**base, **local})
            res.append((loss,local))
        res.sort(key=lambda v:v[0])
        print(len(res),'in',round(time.monotonic()-t,2), 's', [tuple([round(l,5),v]) for l,v in res[:top]],flush=True)
        return {**base, **res[0][1]}

@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device',default='cuda')
    p.add_argument('--variant',choices=['big','seqgru'],default='seqgru')
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--episodes',type=int,default=4)
    p.add_argument('--frames',type=int,default=4)
    p.add_argument('--base',default='{}')
    p.add_argument('--grid',action='append')
    p.add_argument('--out')
    a=p.parse_args()
    pr=Probe(a.device,a.episodes,a.frames,a.shard,variant=a.variant)
    base=json.loads(a.base)
    print('start',base)
    pr.evaluate(verbose=True,**base)
    if a.grid:
        for g in a.grid:
            base=pr.sweep(base,json.loads(g))
        print('selected',json.dumps(base))
        pr.evaluate(verbose=True,**base)
    if a.out:
        Path(a.out).write_text(json.dumps(base,indent=2))

if __name__=='__main__':
    main()

