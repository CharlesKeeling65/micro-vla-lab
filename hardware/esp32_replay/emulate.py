"""Run the built self-test on a disposable, offline ESP32-S3 QEMU image.

Starts only a local VM with an ephemeral virtual flash. No board, external bus or
network passthrough. The serial-output stream is collected from the child process.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading

SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[1]
BOARD='esp32-s3-devkitc-1'
ENV='s3_idf'


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def flash(out):
    # Fixed ESP-IDF factory partition, see partitions.csv. No Arduino OTA data.
    build=SRC/'.pio/build'/ENV
    components=[(0,build/'bootloader.bin',0x8000),(0x8000,build/'partitions.bin',0x9000),
                (0x10000,build/'firmware.bin',0x310000)]
    image=bytearray(b'\xff'*(8<<20))
    meta={}
    for start,path,limit in components:
        content=path.read_bytes()
        if not 0<len(content)<=limit-start:
            raise ValueError(path)
        image[start:start+len(content)]=content
        meta[path.name]=dict(start=hex(start),bytes=len(content),sha256=sha(path))
    out.write_bytes(image)
    return meta


def run(args):
    env=os.environ.copy()
    env['LD_LIBRARY_PATH']=str(args.libs)+':'+env.get('LD_LIBRARY_PATH','')
    version=subprocess.check_output([str(args.qemu),'--version'],env=env,text=True).splitlines()[0]
    lines=[]
    with tempfile.TemporaryDirectory(prefix='so101-replay-') as folder:
        virtual=Path(folder)/'flash.bin'
        components=flash(virtual)
        cmd=[str(args.qemu),'-machine','esp32s3','-nographic','-serial','stdio',
             '-monitor','none','-nic','none',
             '-drive',f'file={virtual},if=mtd,format=raw']
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,env=env)
        timer=threading.Timer(45.,proc.kill)
        timer.start()
        try:
            for raw in proc.stdout:
                line=raw.decode(errors='replace').strip()
                print(line,flush=True)
                lines.append(line)
                if 'case=1 status=' in line or len(lines)>200:
                    break
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    results=re.findall(r'case=([01]) status=(\d+) max_abs_err=([.0-9]+)', '\n'.join(lines))
    if [int(k) for k,_,_ in results]!=[0,1] or any(int(rc)!=0 or float(err)>1e-5 for _,rc,err in results):
        raise RuntimeError(f'QEMU exited {proc.returncode}, expected both numerical checks passing')
    data=dict(board=BOARD,framework=ENV,emulator=version,emulator_hash=sha(args.qemu),images=components,
              results=[dict(command=int(k),max_abs_error=float(err)) for k,_,err in results],
              physical_board_tested=False,timing_interpretation='Simulated timer readings, not device latency')
    args.report.write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--qemu',type=Path,default=ROOT/'.local/s3-emulator/qemu/bin/qemu-system-xtensa')
    p.add_argument('--libs',type=Path,default=ROOT/'.local/qemu-deps/usr/lib/x86_64-linux-gnu')
    p.add_argument('--report',type=Path,default=ROOT/'runs/contact/s3-qemu.json')
    run(p.parse_args())
