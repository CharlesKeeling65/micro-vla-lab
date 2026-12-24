"""Re-create local source links and pinned weight files. No root privileges."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import yaml

ROOT=Path(__file__).resolve().parents[1]
LOCK=json.loads((ROOT/'sources/weights.lock.json').read_text())


def head(repo):
    return subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()


def repository(slug, lock, offline):
    revision=(ROOT/'sources'/lock).read_text().strip()
    name=slug.split('/')[-1]
    path=ROOT/'vendor'/name
    shared=Path.home()/'.x-repo/github.com'/slug
    path.parent.mkdir(exist_ok=True)
    if path.is_symlink() and not path.exists():
        raise FileNotFoundError(f'{path} points to a missing directory. Restore the shared repository or move this stale link first.')
    if not path.exists():
        if shared.exists() and head(shared)==revision:
            path.symlink_to(shared,target_is_directory=True)
        elif shared.exists() and subprocess.call(['git','-C',str(shared),'cat-file','-e',revision])==0:
            subprocess.run(['git','clone','--local','--no-checkout',str(shared),str(path)],check=True)
            subprocess.run(['git','-C',str(path),'checkout','--detach',revision],check=True)
        elif offline:
            raise FileNotFoundError(f'Missing {slug} at {revision}')
        else:
            subprocess.run(['git','clone','--no-checkout','https://github.com/'+slug+'.git',str(path)],check=True)
            subprocess.run(['git','-C',str(path),'checkout','--detach',revision],check=True)
    if head(path)!=revision:
        raise RuntimeError(f'Expected {revision} in {path}, found {head(path)}. Keep the existing checkout and create a dedicated copy at this revision.')
    print(name,revision)


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def fetch(name,offline):
    card=LOCK[name]
    for filename,info in card['files'].items():
        if Path(filename).is_absolute() or '..' in Path(filename).parts:
            raise ValueError(filename)
        path=ROOT/'weights'/name/filename
        if not path.is_file():
            if offline:
                raise FileNotFoundError(path)
            path.parent.mkdir(parents=True,exist_ok=True)
            url='https://huggingface.co/{repo}/resolve/{sha}/'.format(**card)+filename
            temp=Path(str(path)+'.part')
            subprocess.run(['curl','-fSL','--retry','4','--max-time','1800',url,'-o',str(temp)],check=True)
            if digest(temp)!=info['sha256']:
                raise RuntimeError(f'Integrity check failed for {temp}')
            temp.replace(path)
        if path.stat().st_size!=info['size'] or digest(path)!=info['sha256']:
            raise RuntimeError(f'Integrity check failed for {path}. Preserve this file elsewhere before trying again.')
    print(name,card['sha'],len(card['files']),'verified files')


def configure():
    lib=ROOT/'vendor/LIBERO/libero/libero'
    cfg={'benchmark_root':lib,'bddl_files':lib/'bddl_files','init_states':lib/'init_files',
         'assets':lib/'assets','datasets':ROOT/'data'}
    (ROOT/'data').mkdir(exist_ok=True)
    if not all(p.is_dir() for p in cfg.values()):
        raise FileNotFoundError('LIBERO asset directories missing')
    path=ROOT/'.local/libero/config.yaml'
    path.parent.mkdir(exist_ok=True,parents=True)
    content=yaml.safe_dump({k:str(v) for k,v in cfg.items()},sort_keys=False)
    if not path.exists() or content!=path.read_text():
        tmp=path.with_suffix('.tmp')
        tmp.write_text(content)
        tmp.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline',action='store_true',help='Only verify local data')
    parser.add_argument('--all',action='store_true',help='Also prepare the 137M control and pretrained vision weights')
    parser.add_argument('--train',action='store_true')
    parser.add_argument('--big',action='store_true')
    args=parser.parse_args()
    repository('Lifelong-Robot-Learning/LIBERO','libero-commit.txt',args.offline)
    repository('TheRobotStudio/SO-ARM100','so101-commit.txt',args.offline)
    configure()
    for name in ['potion','seqgru']+(['theia'] if args.all or args.train else [])+(['big'] if args.all or args.big else []):
        fetch(name,args.offline)
    if args.all or args.big:
        argsfile=ROOT/'weights/big/args.json'
        if not argsfile.exists():
            import torch
            d=torch.load(ROOT/'weights/big/ckpt_400000.pt',weights_only=True,map_location='cpu',mmap=True)
            argsfile.write_text(json.dumps(d['args'],indent=2)+'\n')


if __name__=='__main__':
    main()
