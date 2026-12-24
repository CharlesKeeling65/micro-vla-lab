"""Fetch an Apache-2.0 two-view, joint-space SO-101 dataset for offline exercises."""
import argparse
import concurrent.futures
import json
import threading
import time
import requests
from pathlib import Path
from scripts.fetch_data import verify

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'data/so101-fruit'
SOURCE='aaronsu11/so101_fruit'
COMMIT='872af48c8442e6c4e8ef968691670dc390c03458'
LOCK=ROOT/'sources/so101/so101_fruit/tree.json'
_thread=threading.local()


def retrieve(url,target,info):
    target.parent.mkdir(exist_ok=True,parents=True)
    if target.is_file() and verify(target,info):
        return
    if not hasattr(_thread,'http'):
        _thread.http=requests.Session()
    part=Path(str(target)+'.http.part')
    for k in range(9):
        try:
            with _thread.http.get(url,stream=True,timeout=(25,75)) as response:
                if response.status_code in (401,403,404):
                    raise PermissionError(f'{response.status_code} {target.name}')
                response.raise_for_status()
                with part.open('wb') as f:
                    for block in response.iter_content(262144):
                        f.write(block)
            if not verify(part,info):
                raise ValueError('Size or digest mismatch for '+str(part))
            part.replace(target)
            print(target.relative_to(ROOT),flush=True)
            return
        except (requests.RequestException,ValueError) as exc:
            print(type(exc).__name__,target.name,'attempt',k+1,flush=True)
            if k==8:
                raise
            time.sleep(min(30,2**k))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--offline',action='store_true')
    a=p.parse_args()
    rows=[f for f in json.loads(LOCK.read_text()) if f['type']=='file'
          and not Path(f['path']).name.startswith('.') and f['path']!='meta/episodes_stats.jsonl']
    print(len(rows),'files,',sum(f['size'] for f in rows),'bytes')
    def fetch(row):
        name=row['path']
        if '..' in Path(name).parts or name.startswith('/'):
            raise ValueError(name)
        if a.offline:
            if not verify(DEST/name,row):
                raise ValueError(name)
        else:
            retrieve(f'https://huggingface.co/datasets/{SOURCE}/resolve/{COMMIT}/{name}',DEST/name,row)
    # Download per-episode state, scene and wrist video next to one another.
    rows.sort(key=lambda x:(Path(x['path']).stem if 'episode_' in x['path'] else '',x['path']))
    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(fetch,rows))
    print('Verified',len(rows),'files from',SOURCE,COMMIT)


if __name__=='__main__':
    main()
