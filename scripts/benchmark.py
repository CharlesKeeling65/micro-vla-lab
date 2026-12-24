"""Batch-one latency for synthetic forward and recorded camera-to-command replay.
One fresh process per configuration. No rendering, disk I/O, camera acquisition, or robot communication is timed.
"""
import argparse
import json
import os
import platform
from pathlib import Path
import time
import numpy as np
import psutil
from microvla.edge import Edge,preprocess,digest


def run(args):
    if args.engine=='ort' and (args.device!='cpu' or not args.graph):
        raise ValueError('The portable graph needs --device cpu and --graph')
    if args.out.exists():
        raise FileExistsError('Preserve previous time measurements, select another destination')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with np.load(args.trace,allow_pickle=False) as trace:
        images=trace['rgb_at_replans']
        states=trace['states'][::16].copy()
        text=trace['text'].item()
    if len(states)!=len(images):
        raise ValueError('Expected one replan per 16 states')
    cmd=psutil.Process()
    synchronize=lambda:None
    def stat():
        return round(cmd.memory_info().rss/2**20,2)
    rec=dict(engine=args.engine,device=args.device,trace=str(args.trace),threads=args.threads,trace_pairs=len(images),
             seconds_since_epoch=time.time(),python=platform.python_version(),numpy=np.__version__,
             cpu=next(line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                      if line.startswith('model name')),available_logical=len(os.sched_getaffinity(0)),
             warmup=args.warmup,n=args.n,mean_load1_before=os.getloadavg()[0],batch=1)
    rng=np.random.default_rng(238)
    scene,wrist=[rng.standard_normal((1,3,224,224),dtype='float32') for _ in range(2)]
    state=rng.standard_normal((1,8),dtype='float32')
    def post(x):
        clipped=x.clip(-1,1)
        clipped[:,6]=np.where(clipped[:,6]>=0,1.,-1.)
        return clipped
    if args.engine=='ort':
        import onnxruntime as ort
        rec.update(runtime=ort.__version__,model=str(args.graph),graph_sha256=digest(args.graph),rss_before_mib=stat())
        model=Edge(args.graph,args.threads)
        emb=model.embed(text)
        rec.update(checkpoint_sha256=model.card['checkpoint_sha256'])
        def synthetic(i):
            return model.normalized(scene,emb,wrist,state)
        def replay(i):
            t=i%len(images)
            return post(model.predict(images[t],text,states[t]))
        scenarios={'synthetic_cached_text':synthetic,'pixels_to_chunk':replay}
    else:
        import torch
        from microvla.model import load_policy,static_recipe,SEQ_SHA,BIG_SHA
        from microvla.train import load_trained
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        torch.manual_seed(0)
        if args.device=='cuda':
            synchronize=torch.cuda.synchronize
            rec['gpu']=torch.cuda.get_device_name(0)
            torch.cuda.reset_peak_memory_stats()
        rec.update(runtime=str(torch.__version__),rss_before_mib=stat())
        if args.checkpoint:
            model=load_trained(args.checkpoint,args.device)
            sha=digest(args.checkpoint)
        else:
            model=load_policy(args.device,static_recipe('big') if args.big else None)
            sha=BIG_SHA if args.big else SEQ_SHA
        rec.update(model=str(args.checkpoint or model.recipe.variant),checkpoint_sha256=sha,
                   trainable_and_frozen_parameter_count=sum(p.numel() for p in model.parameters()),
                   static_embedding_elements=model.text_adapter.table.numel())
        scene,wrist,state=[torch.from_numpy(a).to(args.device) for a in (scene,wrist,state)]
        with torch.inference_mode():
            emb=model.embed([text])
        @torch.inference_mode()
        def synthetic(i):
            return model(scene,emb,wrist,state)
        @torch.inference_mode()
        def with_text(i):
            return model(scene,[text],wrist,state)
        @torch.inference_mode()
        def replay(i):
            t=i%len(images)
            a,w,s=[torch.from_numpy(z).to(args.device) for z in preprocess(images[t],states[t])]
            act=model.denormalize(model(a,emb,w,s))[0].cpu().numpy()
            return post(act)
        scenarios={'synthetic_cached_text':synthetic,'synthetic_raw_text':with_text,'pixels_to_chunk':replay}
    rec['rss_loaded_mib']=stat()
    rec['timings']={}
    for name,f in scenarios.items():
        for i in range(args.warmup):
            f(i)
        synchronize()
        times=[]
        for i in range(args.n):
            t=time.perf_counter_ns()
            value=f(i)
            synchronize()
            times.append((time.perf_counter_ns()-t)/1e6)
        if name=='pixels_to_chunk' and (value.shape!=(16,7) or not np.isfinite(value).all()):
            raise ValueError('Invalid output')
        data=dict(mean_ms=float(np.mean(times)),min_ms=min(times),p50_ms=float(np.median(times)),
                  p95_ms=float(np.quantile(times,.95)),p99_ms=float(np.quantile(times,.99)),
                  max_ms=max(times),rss_after_mib=stat())
        print(name,data,flush=True)
        rec['timings'][name]={**data,'samples_ms':times}
    if args.device=='cuda':
        rec['torch_peak_allocated_mib']=torch.cuda.max_memory_allocated()/2**20
        rec['torch_peak_reserved_mib']=torch.cuda.max_memory_reserved()/2**20
    rec['load1_after']=os.getloadavg()[0]
    args.out.write_text(json.dumps(rec,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine',choices=['torch','ort'],default='torch')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--n',type=int,default=150)
    p.add_argument('--warmup',type=int,default=20)
    p.add_argument('--trace',type=Path,default=Path('runs/pilot/spatial_00_00.npz'))
    p.add_argument('--out',required=True,type=Path)
    model=p.add_mutually_exclusive_group()
    model.add_argument('--graph',type=Path)
    model.add_argument('--checkpoint',type=Path)
    model.add_argument('--big',action='store_true')
    args=p.parse_args()
    if min(args.threads,args.n)<1 or args.warmup<0:
        p.error('Invalid counts')
    run(args)
