"""Build a local, minimal CPU replay bundle and test unpacking with a separate uv environment."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'hardware/portable'
ARCHIVE=DEST/'seqgru-cpu.zip'
FILES={'fp32.onnx':'runs/edge/compare/fp32.onnx','w8.onnx':'runs/edge/compare/w8.onnx',
       'text.npz':'runs/edge/compare/text.npz','edge.py':'microvla/edge.py',
       'example.npz':'runs/pilot/spatial_00_00.npz','check.py':'hardware/portable/check.py',
       'requirements.txt':'hardware/portable/requirements.txt','UPSTREAM.md':'weights/seqgru/README.md'}


def contents():
    source={name:(ROOT/path).read_bytes() for name,path in FILES.items()}
    card=json.loads((ROOT/'runs/edge/compare/card.json').read_text())
    card['files']={k:v for k,v in card['files'].items() if k in source}
    assert len(card['files'])==2
    for f,record in card['files'].items():
        assert hashlib.sha256(source[f]).hexdigest()==record['sha256']
    source['card.json']=(json.dumps(card,indent=2)+'\n').encode()
    text=(DEST/'README.md').read_text().replace('[seqgru-cpu.zip](seqgru-cpu.zip)','seqgru-cpu.zip')
    source['README.md']=text.encode()
    manifest={k:hashlib.sha256(v).hexdigest() for k,v in source.items()}
    source['manifest.json']=(json.dumps(manifest,indent=2)+'\n').encode()
    return source


def build(source,archive=ARCHIVE):
    path=archive.with_suffix('.tmp')
    with zipfile.ZipFile(path,'w') as z:
        for name,data in sorted(source.items()):
            item=zipfile.ZipInfo(archive.stem+'/'+name,date_time=(2026,12,24,0,0,0))
            item.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(item,data)
    path.replace(archive)
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix('.sha256').write_text(digest+'  '+archive.name+'\n')
    print(archive.name,archive.stat().st_size,digest,flush=True)


def check(source,python,archive=ARCHIVE):
    expected=archive.with_suffix('.sha256').read_text().split()[0]
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=expected:
        raise ValueError('Invalid archive')
    with tempfile.TemporaryDirectory(dir=ROOT/'.local') as work:
        dest=Path(work)/archive.stem
        dest.mkdir()
        with zipfile.ZipFile(archive) as z:
            assert set(z.namelist())=={archive.stem+'/'+k for k in source}
            for name,original in source.items():
                b=z.read(archive.stem+'/'+name)
                if original!=b:
                    raise ValueError('Bundle differs from local source '+name)
                (dest/name).write_bytes(b)
        python=python.absolute()
        if not python.is_file():
            python=Path(sys.executable)
            print('Using current Python',python)
        code="""import importlib.util,sys,runpy
sys.path.insert(0,'.')
print('Torch present:',importlib.util.find_spec('torch') is not None)
runpy.run_path('check.py',run_name='__main__')
assert 'torch' not in sys.modules and 'mujoco' not in sys.modules
"""
        subprocess.run([str(python),'-I','-c',code],cwd=dest,check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--python',type=Path,default=ROOT/'.local/edge-venv/bin/python')
    p.add_argument('--check',action='store_true',help='Keep archive unchanged')
    a=p.parse_args()
    source=contents()
    if not a.check:
        build(source)
    check(source,a.python)
