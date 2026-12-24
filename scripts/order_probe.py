"""How word order changes the text embedding and the first action chunk.
The only variable within one comparison is the string. No simulated or real commands.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from microvla.model import load_policy, static_recipe
from microvla.train import load_trained
from microvla.edge import preprocess, digest
from scripts.summarize import SUITES


def read_starts(folder):
    images=[]
    states=[]
    phrases=[]
    ids=[]
    for suite in SUITES:
        for tid in range(10):
            file=folder/f'{suite}_{tid:02}_00.npz'
            with np.load(file,allow_pickle=False) as data:
                a,w,x=preprocess(data['rgb_at_replans'][0],data['states'][0])
                images.append([a[0],w[0]])
                states.append(x[0])
                phrases.append(data['text'].item())
                ids.append(file.stem)
    return torch.from_numpy(np.array(images)),torch.from_numpy(np.array(states)),phrases,ids


@torch.inference_mode()
def probe(model,images,states,phrases,ids):
    model.eval()
    targets={
        'reverse':[' '.join(reversed(t.split())) for t in phrases],
        'next':[phrases[i//10*10+(i+1)%10] for i in range(len(phrases))],
    }
    def tokens(text):
        return model.text_adapter.tokenizer.encode(text,add_special_tokens=model.recipe.special).ids
    def embed(t):
        return model.embed(t)
    visual=torch.cat([model.images(x[:,0],x[:,1]) for x in images.split(4)])
    def act(emb):
        return model.denormalize(model.head(model.features(visual,emb,states),model.recipe))
    orig=embed(phrases)
    ctrl=act(orig)
    out={}
    rows=[]
    for mode,other in targets.items():
        second=embed(other)
        b=act(second)
        token_match=[sorted(tokens(a))==sorted(tokens(z)) for a,z in zip(phrases,other)]
        delta=(orig-second).abs().amax(dim=1)
        dist=(ctrl-b).abs()
        flips=((ctrl[:,:,6]>=0)!=(b[:,:,6]>=0)).sum(dim=1)
        out[mode]=dict(n=len(ids),same_token_multiset=int(sum(token_match)),max_abs_text=delta.max().item(),
                       median_max_abs_text=delta.median().item(),mean_abs_action=dist.mean().item(),
                       max_abs_action=dist.max().item(),gripper_flips=int(flips.sum()))
        for j,(name,x,y) in enumerate(zip(ids,phrases,other)):
            rows.append([mode,name,x,y,token_match[j],delta[j].item(),dist[j].mean().item(),
                         dist[j].max().item(),flips[j].item()])
    roles=['put the black bowl on the white plate','put the white plate on the black bowl']
    x,y=embed(roles)
    out['role_pair']=dict(text=roles,same_token_multiset=sorted(tokens(roles[0]))==sorted(tokens(roles[1])),
                          max_abs_text=float((x-y).abs().max()))
    return rows,out


def run(args):
    torch.set_num_threads(args.threads)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    images,states,phrases,ids=read_starts(args.starts)
    report=dict(source=str(args.starts),checkpoint=str(args.checkpoint),
                sha256=digest(args.checkpoint),pairs=ids,models={})
    with args.out.with_suffix('.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['model','edit','id','original','edited','same_token_multiset','max_abs_text',
                         'mean_abs_action','max_abs_action','grip_flips'])
        for name in ('seqgru','big','local8'):
            if name=='local8':
                model=load_trained(args.checkpoint,'cpu')
            else:
                model=load_policy('cpu',static_recipe('big') if name=='big' else None)
            rows,info=probe(model,images,states,phrases,ids)
            writer.writerows([[name,*row] for row in rows])
            report['models'][name]=info
            print(name,info,flush=True)
            del model
    args.out.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--starts',type=Path,default=Path('runs/big'))
    p.add_argument('--checkpoint',type=Path,default=Path('runs/atc_b128/step_001500.pt'))
    p.add_argument('--threads',type=int,default=5)
    p.add_argument('--out',type=Path,default=Path('runs/analysis/word_order'))
    run(p.parse_args())
