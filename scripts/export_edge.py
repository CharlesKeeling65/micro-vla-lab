"""Export a portable CPU policy for a fixed prompt set and audit numerical error on LIBERO traces."""
from dataclasses import asdict
from pathlib import Path
from collections import Counter
import argparse
import json
import numpy as np
import torch
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from microvla.edge import Edge,digest,preprocess
from microvla.model import load_policy, SEQ_SHA
from microvla.train import load_trained


def weight_storage(fp,path):
    """Store constant matrices as per-output signed bytes, then decode to FP32.

    This tests model distribution size only. ONNX Runtime may constant-fold
    the weights at session creation. Arithmetic and activations stay FP32.
    """
    from onnx import helper, numpy_helper
    net=onnx.load(str(fp))
    graph=net.graph
    params={p.name:p for p in graph.initializer}
    saved={}
    for node in graph.node:
        if node.op_type not in ('MatMul','Gemm') or node.input[1] not in params:
            continue
        name=node.input[1]
        if name in saved:
            continue
        w=numpy_helper.to_array(params[name])
        if w.ndim!=2:
            continue
        axis=0 if any(x.name=='transB' and x.i for x in node.attribute) else 1
        scale=np.maximum(np.abs(w).max(axis=1-axis)/np.float32(127),np.float32(1e-10))
        codes=np.rint(w/np.expand_dims(scale,1-axis)).clip(-127,127).astype(np.int8)
        saved[name]=[axis,scale,codes]
    for name,(axis,scale,codes) in saved.items():
        graph.initializer.remove(params[name])
        operands=[]
        for suffix,a in [('.int8',codes),('.scale',scale),('.zero',np.zeros_like(scale,dtype=np.int8))]:
            operand=name+suffix
            graph.initializer.append(numpy_helper.from_array(a,name=operand))
            operands.append(operand)
        graph.node.insert(0,helper.make_node('DequantizeLinear',operands,[name],axis=axis,name=name+'.decode'))
    onnx.save(net,str(path))


def alternatives(fp):
    names=[n.name for n in onnx.load(str(fp)).graph.node if n.name.startswith('/head/') and
           n.op_type in ('Gemm','MatMul')]
    if len(names)!=12:
        raise ValueError('Unexpected number of action head matrix operations')
    partial=fp.with_name('head.onnx')
    quantize_dynamic(str(fp),str(partial),weight_type=QuantType.QInt8,reduce_range=True,per_channel=True,
                     op_types_to_quantize=['MatMul','Gemm'],nodes_to_quantize=[],
                     nodes_to_exclude=[n.name for n in onnx.load(str(fp)).graph.node
                                       if not n.name.startswith('/head/') and n.op_type in ('Gemm','MatMul')]
                     +[n.name+'_MatMul' for n in onnx.load(str(fp)).graph.node
                       if not n.name.startswith('/head/') and n.op_type=='Gemm'],
                     extra_options={'MatMulConstBOnly':True})
    store=fp.with_name('w8.onnx')
    weight_storage(fp,store)
    return partial,store


def export(m,sha,out,prompts):
    out.mkdir(exist_ok=True,parents=True)
    # Match rollout: one sentence at a time, once at the start of an episode.
    with torch.no_grad():
        features=torch.cat([m.embed([k]) for k in prompts])
    np.savez(out/'text.npz',labels=np.array(prompts),features=features.numpy())
    fp=out/'fp32.onnx'
    qt=out/'dynamic.onnx'
    x=torch.zeros(1,3,224,224)
    y=torch.zeros(1,8)
    prev=torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        torch.onnx.export(m,(x,features[0:1],x.clone(),y),str(fp),opset_version=17,dynamo=False,
                          input_names=['scene','text','wrist','state'],output_names=['z'])
    finally:
        torch.backends.mha.set_fastpath_enabled(prev)
    # AVX512, no VNNI on the Xeon 6148. Reduce the signed range to limit saturation.
    quantize_dynamic(str(fp),str(qt),weight_type=QuantType.QInt8,reduce_range=True,per_channel=True,
                     op_types_to_quantize=['MatMul','Gemm'],extra_options={'MatMulConstBOnly':True})
    files={}
    for path in (fp,qt,*alternatives(fp)):
        graph=onnx.load(str(path))
        onnx.checker.check_model(graph)
        ops=Counter(n.op_type for n in graph.graph.node)
        if path==qt and not ops.get('MatMulInteger'):
            raise ValueError('Graph not quantized')
        if path.stem=='head' and ops.get('MatMulInteger')!=12:
            raise ValueError(f"Expected 12 action-head matrices, found {ops.get('MatMulInteger')}")
        files[path.name]=dict(sha256=digest(path),bytes=path.stat().st_size,ops=ops)
    card=dict(checkpoint_sha256=sha,recipe=asdict(m.recipe),mean=m.action_mean.tolist(),std=m.action_std.tolist(),
              prompts=len(prompts),files=files,text_bytes=(out/'text.npz').stat().st_size,text_sha256=digest(out/'text.npz'),
              torch=str(torch.__version__),onnx=onnx.__version__,onnxruntime=ort.__version__,opset=17,
              normalization='ImageNet',crop='agentview .9 side, wrist 1.0, upright RGB, PIL bilinear',
              quantization='dynamic: constant MatMul/Gemm, dynamic activations, per-channel QInt8 reduce_range. '
                           'head: same only on 12 action-head matrices. w8: byte storage of matrix weights with FP32 arithmetic.')
    (out/'card.json').write_text(json.dumps(card,indent=2)+'\n')
    print('bytes',[(p,d['bytes']) for p,d in files.items()],flush=True)


def traces(folder,samples=0):
    for path in sorted(Path(folder).glob('*_[0-9][0-9]_[0-9][0-9].npz')):
        with np.load(path,allow_pickle=False) as row:
            # Each recorded camera pair is from a replan, not every physics step.
            views=row['rgb_at_replans']
            text=row['text'].item()
            states=row['states']
            if len(views)!=(len(states)+15)//16:
                raise ValueError('Expected a 16-step execution interval')
            ids=np.arange(len(views)) if samples==0 else np.unique(np.linspace(0,len(views)-1,samples,dtype=int))
            for i in ids:
                yield path.stem,int(i),text,views[i],states[16*i]


def errors(ref,pred,mean,std):
    z=np.abs(ref-pred)
    acts=ref*std+mean
    est=pred*std+mean
    error=np.abs(acts-est)
    flip=(acts[...,6]>=0)!=(est[...,6]>=0)
    return dict(z_mae=float(z.mean()),z_max=float(z.max()),z_p99=float(np.quantile(z,.99)),
                action_mae=float(error.mean()),action_max=float(error.max()),
                action_mae_per_channel=error.mean((0,1)).tolist(),grip_decisions=int(flip.size),
                grip_flips=int(flip.sum()),grip_flip_rate=float(flip.mean()),
                first_grip_flips=int(flip[:,0].sum()),grip_strong_flips=int((flip&(np.abs(acts[...,6])>.25)).sum()))


@torch.inference_mode()
def audit(m,sha,out,folder,samples,threads):
    runtimes={Path(k).stem:Edge(out/k,threads) for k in json.loads((out/'card.json').read_text())['files']}
    if runtimes['fp32'].card['checkpoint_sha256']!=sha:
        raise ValueError('Checkpoint changed')
    ref,keys=[],[]
    values={k:[] for k in runtimes}
    for path,i,prompt,rgb,state in traces(folder,samples):
        keys.append([path,i])
        a,w,s=preprocess(rgb,state)
        inp=torch.from_numpy(a),[prompt],torch.from_numpy(w),torch.from_numpy(s)
        ref.append(m(*inp).numpy()[0])
        for k,r in runtimes.items():
            values[k].append(r.normalized(a,r.embed(prompt),w,s)[0])
    if len(ref)==0:
        raise ValueError('No recorded replan frames')
    ref=np.stack(ref)
    result=dict(source=str(folder),replan_frames=len(keys),checkpoint_sha256=sha,
                sample_limit_per_trace=samples,compare_to='PyTorch CPU FP32 normalized and raw denormalized, no clipping',
                timings_excluded=True,keys=keys)
    for k,values_k in values.items():
        result[k]=errors(ref,np.stack(values_k),m.action_mean.numpy(),m.action_std.numpy())
        print(k,result[k],flush=True)
    (out/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    np.savez_compressed(out/'outputs.npz',torch=ref,**values)
    if result['fp32']['z_max']>.001:
        raise ValueError('FP32 equivalence check failed')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('runs/edge/seqgru'))
    p.add_argument('--checkpoint',type=Path,help='Optional trained 8-query policy, defaults to seqGRU.')
    p.add_argument('--traces',type=Path,default=Path('runs/big'))
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--samples',type=int,default=0,help='0 uses every recorded replan')
    p.add_argument('--audit-only',action='store_true')
    p.add_argument('--export-only',action='store_true')
    a=p.parse_args()
    if a.samples<0 or (a.audit_only and a.export_only):
        p.error('Invalid options')
    torch.set_num_threads(a.threads)
    m=load_trained(a.checkpoint) if a.checkpoint else load_policy()
    sha=digest(a.checkpoint) if a.checkpoint else SEQ_SHA
    if not a.audit_only:
        if (a.out/'card.json').exists():
            raise FileExistsError('Choose an empty export folder or use --audit-only')
        prompts=sorted({t['language'] for t in json.loads((a.traces/'summary.json').read_text())['per_task']})
        export(m,sha,a.out,prompts)
    if not a.export_only:
        audit(m,sha,a.out,a.traces,a.samples,a.threads)


if __name__=='__main__':
    main()
