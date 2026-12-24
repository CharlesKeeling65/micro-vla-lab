"""Read-only project check. Run from project root, after sourcing env.sh."""
from pathlib import Path
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import importlib.metadata as meta
import hashlib
import torch
import psutil

ROOT=Path(__file__).resolve().parents[1]


def check(cuda=False,assets=False):
    expected=('numpy','torch','torchvision','mujoco','robosuite','onnx','onnxruntime','pyarrow')
    data=dict(python=sys.version.split()[0],uv=subprocess.check_output(['uv','--version'],text=True).strip(),
              packages={name:meta.version(name) for name in expected},platform=platform.platform(),
              cpu=next(line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                       if line.startswith('model name')),physical_cores=psutil.cpu_count(logical=False),
              logical_cores=os.cpu_count(),ram_gib=round(psutil.virtual_memory().total/2**30,2),
              free_gib=round(shutil.disk_usage(ROOT).free/2**30,1),cuda_build=torch.version.cuda,
              cuda_available=torch.cuda.is_available(),
              in_project_env=Path(sys.prefix).resolve()==(ROOT/'.venv').resolve())
    if not data['in_project_env']:
        raise RuntimeError('Activate the project first: source env.sh')
    if data['cuda_available']:
        p=torch.cuda.get_device_properties(0)
        data['gpu']=dict(name=p.name,capability=f'{p.major}.{p.minor}',total_mib=p.total_memory//2**20)
        x=torch.ones(16,16,device='cuda',requires_grad=True)
        (x@x).square().mean().backward()
        data['gpu']['finite_gradient']=bool(torch.isfinite(x.grad).all())
        assert data['gpu']['finite_gradient']
    elif cuda:
        raise RuntimeError('GPU requested but unavailable. Check local driver and device permissions.')
    data['git']={}
    for name,lock in [('LIBERO','libero-commit.txt'),('SO-ARM100','so101-commit.txt')]:
        rev=subprocess.check_output(['git','-C',str(ROOT/'vendor'/name),'rev-parse','HEAD'],text=True).strip()
        if rev!=(ROOT/'sources'/lock).read_text().strip():
            raise ValueError('Source revision differs: '+name)
        data['git'][name]=rev
    data['local_files']={}
    for label,path in [('seqgru','weights/seqgru/model.pt'),
                       ('libero_config','.local/libero/config.yaml'),('index','data/index/metadata.json'),
                       ('theia','weights/theia/model.safetensors'),('big','weights/big/ckpt_400000.pt'),
                       ('fruit','data/so101-fruit/meta/info.json'),('portable','runs/edge/compare/card.json')]:
        data['local_files'][label]=(ROOT/path).is_file()
    if assets:
        assert all(data['local_files'][k] for k in ('seqgru','libero_config','index','theia','big'))
        sizes=json.loads((ROOT/'data/index/summary.json').read_text())
        assert sizes['shards']==96 and sizes['by_split']['all']['frames']==273465
        data['indexed_frames']=sizes['by_split']['all']['frames']
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-cuda',action='store_true')
    parser.add_argument('--assets',action='store_true',help='Require full LIBERO index, weights and paper')
    args=parser.parse_args()
    print(json.dumps(check(args.require_cuda,args.assets),indent=2))

