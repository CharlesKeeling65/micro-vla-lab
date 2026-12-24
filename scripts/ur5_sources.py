"""Fetch publicly readable author experiment logs at one fixed revision, without signing in."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'sources'
OUT=SOURCE/'ur5'
REV='afa6446606c80067aa96622bbe5c5f9769bb537a'
BASE='https://huggingface.co/Ngseo/microvla-mic-ur5/resolve/'+REV+'/'


def retrieve(path):
    if path=='dataset.json':
        url='https://huggingface.co/api/datasets/Ngseo/mic_data_lerobot'
    else:
        url=BASE+path
    p=OUT/path
    p.parent.mkdir(exist_ok=True,parents=True)
    if not p.exists():
        tmp=p.with_suffix(p.suffix+'.part')
        proc=subprocess.run(['curl','-q','-fsSL','--max-time','90','--retry','2',url,'-o',str(tmp)])
        if proc.returncode:
            print('Unavailable',path)
            return None
        if path.endswith('.json'):
            json.loads(tmp.read_text())
        if path.endswith('.jsonl'):
            assert all(isinstance(json.loads(x),dict) for x in tmp.read_text().splitlines())
        tmp.replace(p)
    return dict(path=path,url=url,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size)


def main():
    meta=json.loads((SOURCE/'microvla-mic-ur5.json').read_text())
    assert meta['sha']==REV and meta['gated'] is False
    files=[item['rfilename'] for item in meta['siblings']
           if item['rfilename'].endswith(('/val.jsonl','/config.json','/action_stats.npz'))]
    assert len(files)==27 and all('..' not in f and f.startswith('mic_') for f in files)
    with ThreadPoolExecutor(max_workers=4) as pool:
        result=list(pool.map(retrieve,files+['dataset.json']))
    valid=[r for r in result if r]
    print(len(valid),'of',len(result),'files available')
    (OUT/'sources.json').write_text(json.dumps(valid,indent=2)+'\n')


if __name__=='__main__':
    main()
