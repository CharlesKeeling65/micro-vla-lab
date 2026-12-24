"""Distribute the C-only simulation self-test without local toolchains/firmware."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'hardware/esp32_replay'
FILES=['README.md','CMakeLists.txt','platformio.ini','sdkconfig.defaults','partitions.csv',
       'sdkconfig.s3_idf','emulate.py','env.sh','requirements.lock',
       'host/check.c','src/idf_main.c','src/main.cpp','src/pick.c','src/CMakeLists.txt',
       'include/fixture.h','include/model_data.h','include/pick.h','include/selfcheck.h']


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def build(dest):
    tmp=dest.with_suffix('.temp.zip')
    with ZipFile(tmp,'w') as z:
        for name in sorted(FILES):
            header=ZipInfo(SRC.name+'/'+name,(2026,12,24,0,0,0))
            header.compress_type=ZIP_DEFLATED
            header.external_attr=0o100644 << 16
            z.writestr(header,(SRC/name).read_bytes())
    verify(tmp)
    tmp.replace(dest)


def verify(dest):
    meta=json.loads((ROOT/'runs/contact/c-physics.json').read_text())
    emu=json.loads((ROOT/'runs/contact/s3-qemu.json').read_text())
    with tempfile.TemporaryDirectory() as work:
        with ZipFile(dest) as z:
            assert sorted(z.namelist())==sorted(SRC.name+'/'+f for f in FILES)
            z.extractall(work)
        cwd=Path(work)/SRC.name
        assert all((cwd/f).read_bytes()==(SRC/f).read_bytes() for f in FILES)
        assert sha(cwd/'include/fixture.h')==meta['fixture_sha256']
        assert sha(cwd/'include/model_data.h')==meta['weights_sha256']
        assert sha(ROOT/'runs/contact/pick.pt')==meta['model_sha256']
        assert sha(ROOT/'runs/contact/student-frame.png')==meta['frame_sha256']
        assert len(emu['results'])==2 and max(r['max_abs_error'] for r in emu['results'])<1e-5
        for f,r in emu['images'].items():
            assert sha(SRC/'.pio/build/s3_idf'/f)==r['sha256']
        subprocess.run(['cc','-std=c99','-O2','-ffp-contract=off','-Wall','-Wextra','-Werror',
                        '-Iinclude','src/pick.c','host/check.c','-lm','-o','check_fixture'],
                       cwd=cwd,check=True)
        result=subprocess.check_output(['./check_fixture'],cwd=cwd,text=True)
        print(result)
        errors=re.findall(r'case=([01]) status=0 max_abs_err=([.e0-9+-]+)',result)
        assert [k for k,_ in errors]==['0','1'] and max(float(v) for _,v in errors)<1e-5
        assert 'accumulator_bytes=32' in result
    print(len(FILES),'files verified. SHA256',sha(dest),dest.stat().st_size,'bytes')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--output',type=Path,default=SRC.with_suffix('.zip'))
    p=parser.parse_args()
    (verify if p.check else build)(p.output)
