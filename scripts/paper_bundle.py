"""Package an independently trained eight-query model for CPU-only replay.

The fixed dual-camera inputs were recorded earlier using the later seqGRU
policy. New expected outputs come only from the specified eight-query checkpoint.
"""
import argparse
import io
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from microvla.data import ROOT
from microvla.edge import preprocess,digest
from microvla.train import load_trained
from scripts.edge_bundle import DEST,build,check

DESCRIPTION="""# MicroVLA 课程 · 本机 8 查询第 {step:,} 步

这个包用于离线仿真输入的数值核验。课程依据用户提供的四页 MicroVLA 论文独立实现了模型。此次从预训练 Theia 和固定的 POTION 词向量出发，在本机的 4 个 LIBERO 套件上训练。该权重是本地研究记录。和论文中 400,000 步的主模型在实现、训练细节、评测设置上存在差别，不能据此声称复现原文分数。

## 在解压目录中运行

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python check.py
.venv/bin/python edge.py fp32.onnx example.npz
.venv/bin/python edge.py w8.onnx example.npz
```

输出为 16×7 仿真控制量。每次读取两张已经摆正的 uint8 RGB、一条原始英文和一个 8 维仿真状态。桌面中心保留 90% 边长，腕部保留全幅，再各缩放到 224×224。图内含视觉、融合和动作头。POTION 没有驻留在图内，只携带 40 条任务对应的 64 维均值。新措辞必须先做独立编码和重验，当前版本直接拒绝。优先用 FP32。W8 仅将部分权重低位存储，运行时做反量化，体积小也可能更慢。

录制输入来自后续公开 seqGRU 的黑碗轨迹，恰好有 5 次重规划。本例在这些观测上重新运行了当前 8 查询模型，example.npz 的 predictions 是重新计算的参考动作。原录像未由这个学生控制。check.py 检查文件、PyTorch 对照与未知指令处理，测试两个图均可推理。运行过程中不需要 PyTorch、CUDA、MuJoCo 或网络，不访问串口或机械臂。动作单位专属于 LIBERO，不能驱动真实设备。

## 来源

- 研究线索见 [论文](https://openreview.net/forum?id=hpx4c5nDsy)，本地权重的指纹、学习计划、额外图转换对照见 card.json、training.json 和 conversion.json。
- [Theia](https://huggingface.co/{theia})、[POTION](https://huggingface.co/{potion})、[OpenVLA 处理版](https://huggingface.co/datasets/openvla/modified_libero_rlds)、[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)。本包仅供个人本地核对，重新发布或使用时请核对各源的条款。
"""


def payload(d):
    return (json.dumps(d,indent=2,allow_nan=False)+'\n').encode()


@torch.inference_mode()
def contents(model,exported,step):
    torch.set_num_threads(3)
    trained=torch.load(model,map_location='cpu',weights_only=True)
    assert trained['step']==step and trained['recipe']['variant']=='paper'
    net=load_trained(model)
    card=json.loads((exported/'card.json').read_text())
    audit=json.loads((exported/'audit.json').read_text())
    assert card['checkpoint_sha256']==audit['checkpoint_sha256']==digest(model)
    assert card['prompts']==40 and card['recipe']['variant']=='paper'
    assert audit['replan_frames']==424 and audit['fp32']['z_max']<1.e-3
    origin=ROOT/'runs/pilot/spatial_00_00.npz'
    with np.load(origin,allow_pickle=False) as f:
        text=f['text'].item()
        obs=f['rgb_at_replans']
        states=f['states']
        assert len(obs)==len(states[::16])==5
        reference=[]
        for views,state in zip(obs,states[::16]):
            x,w,s=preprocess(views,state)
            z=net(torch.from_numpy(x),[text],torch.from_numpy(w),torch.from_numpy(s))
            reference.append(net.denormalize(z)[0].numpy())
    example=io.BytesIO()
    np.savez_compressed(example,text=text,rgb_at_replans=obs,states=states,
                         predictions=np.stack(reference),input_sha=digest(origin))
    src={k:(exported/k).read_bytes() for k in ('fp32.onnx','w8.onnx','text.npz')}
    src['example.npz']=example.getvalue()
    src.update({k:(DEST/k).read_bytes() for k in ('requirements.txt','check.py')})
    src['edge.py']=(ROOT/'microvla/edge.py').read_bytes()
    card['files']={k:v for k,v in card['files'].items() if k in src}
    for file,info in card['files'].items():
        assert hashlib.sha256(src[file]).hexdigest()==info['sha256']
    assert hashlib.sha256(src['text.npz']).hexdigest()==card['text_sha256']
    card.update(training_step=step,independent_reimplementation=True,
                label='8 queries, static text features, local checkpoint')
    src['card.json']=payload(card)
    lock=json.loads((ROOT/'sources/weights.lock.json').read_text())
    src['training.json']=payload(dict(step=step,recipe=trained['recipe'],settings=trained['training'],
        upstream={k:{f:lock[k][f] for f in ('repo','sha')} for k in ('theia','potion')}))
    src['conversion.json']=payload({k:v for k,v in audit.items() if k not in ('head','dynamic','keys')})
    src['README.md']=DESCRIPTION.format(step=step,theia=lock['theia']['repo'],potion=lock['potion']['repo']).encode()
    src['manifest.json']=payload({k:hashlib.sha256(v).hexdigest() for k,v in src.items()})
    return src


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--step',type=int,default=10000)
    p.add_argument('--python',type=Path,default=ROOT/'.local/edge-venv/bin/python')
    p.add_argument('--check',action='store_true')
    o=p.parse_args()
    step=f'{o.step:06}'
    dst=DEST/f'paper8-{step}-cpu.zip'
    src=contents(ROOT/f'runs/atc_b128/step_{step}.pt',ROOT/f'runs/edge/paper_{step}',o.step)
    if not o.check:
        build(src,dst)
    check(src,o.python,dst)
