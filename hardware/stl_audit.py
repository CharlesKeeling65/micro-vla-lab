"""Validate pinned SO-101 STL files and make separate local, license-included print kits."""
import argparse
import csv
import hashlib
from pathlib import Path
import struct
import subprocess
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
ARM=ROOT/'vendor/SO-ARM100'
STL=ARM/'STL'
PIN=(ROOT/'sources/so101-commit.txt').read_text().strip()


def inspect(p):
    blob=p.read_bytes()
    triangles=struct.unpack_from('<I',blob,80)[0]
    if 84+50*triangles==len(blob):
        fmt=np.dtype([('normal','<f4',3),('vertices','<f4',(3,3)),('flags','<u2')])
        v=np.frombuffer(blob,dtype=fmt,offset=84)['vertices'].reshape(-1,3)
        kind='binary'
    else:
        v=np.array([r.split()[1:] for r in blob.decode('ascii').splitlines() if r.strip().startswith('vertex ')],float)
        if len(v)%3:
            raise ValueError('Incomplete triangle')
        triangles=len(v)//3
        kind='ascii'
    if not len(v) or not np.isfinite(v).all():
        raise ValueError(p)
    bounds=(v.max(0)-v.min(0)).astype(float)
    return dict(file=p.relative_to(STL).as_posix(),format=kind,triangles=triangles,
                x_mm=round(bounds[0],3),y_mm=round(bounds[1],3),z_mm=round(bounds[2],3),
                bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest())


def pack(out,name,parts):
    dest=out/(name+'.zip')
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        z.write(ARM/'LICENSE','LICENSE')
        z.writestr('SOURCE.txt',f'TheRobotStudio SO-ARM100, unmodified public STL files\nhttps://github.com/TheRobotStudio/SO-ARM100/tree/{PIN}/STL\nDimensions interpreted as mm. Inspect in slicer before use.\n')
        for p in parts:
            assert 'Assembly' not in p.name
            z.write(p,p.relative_to(STL).as_posix())
    with zipfile.ZipFile(dest) as z:
        assert not z.testzip()
        assert all(z.read(p.relative_to(STL).as_posix())==p.read_bytes() for p in parts)


def split_mini(path,out):
    """Separate pre-arranged plates only at verified empty strips. Keep every facet unchanged."""
    raw=path.read_bytes()
    fmt=np.dtype([('normal','<f4',3),('vertices','<f4',(3,3)),('attr','<u2')])
    triangles=np.frombuffer(raw,dtype=fmt,offset=84)
    assert struct.unpack_from('<I',raw,80)[0]==len(triangles)
    v=triangles['vertices']
    # The pinned source has X and Y gaps wider than 45 mm between plate groups.
    group=(v[:,:,0]>195).astype(int)+2*(v[:,:,1]>-20).astype(int)
    if not (group==group[:,:1]).all():
        raise ValueError('Would cut a triangle')
    dst=out/('mini_'+path.parent.name.lower())
    dst.mkdir(exist_ok=True)
    result=[]
    included=0
    for k in sorted(np.unique(group)):
        take=group[:,0]==k
        piece=triangles[take]
        plate=dst/f'plate_{k+1}.stl'
        note=b'SO-101 study: one separated plate, no geometry edits, see SOURCE.txt'
        plate.write_bytes(note.ljust(80,b' ')+struct.pack('<I',len(piece))+piece.tobytes())
        if np.fromfile(plate,dtype=fmt,offset=84).tobytes()!=piece.tobytes():
            raise ValueError('Geometry changed')
        # Check the actual bounds in mm, preserving orientation, no scaling.
        bounds=np.ptp(piece['vertices'].reshape(-1,3),axis=0)
        if (bounds>180).any():
            raise ValueError(f'Bed exceeded: {plate} {bounds}')
        result.append(dict(arm=path.parent.name,file=plate.name,triangles=len(piece),
                           x_mm=round(float(bounds[0]),3),y_mm=round(float(bounds[1]),3),
                           z_mm=round(float(bounds[2]),3),sha256=hashlib.sha256(plate.read_bytes()).hexdigest()))
        included+=len(piece)
    assert included==len(triangles)
    with (dst/'plates.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    (dst/'SOURCE.txt').write_text(
        f'TheRobotStudio SO-ARM100, https://github.com/TheRobotStudio/SO-ARM100/blob/{PIN}/STL/{path.relative_to(STL).as_posix()}\n'
        'MODIFIED for this course: split at empty X and Y gaps into separate plates. Facet bytes unchanged.\n'
        'Load each plate in a separate slicer project. Enable auto-center, keep the Z orientation, mm at 100%.\n'
        'Check the bed, clearance for supports and brim, board version and all pieces before printing. No physical validation.\n')
    (dst/'LICENSE').write_bytes((ARM/'LICENSE').read_bytes())
    with zipfile.ZipFile(dst.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for f in [dst/r['file'] for r in result]+[dst/k for k in ('plates.csv','LICENSE','SOURCE.txt')]:
            z.write(f,f.name)
    with zipfile.ZipFile(dst.with_suffix('.zip')) as z:
        assert z.testzip() is None
    print('Separated',len(result),'plates. Preserved',included,'triangles in',dst.name)


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--kits',action='store_true')
    a=args.parse_args()
    if subprocess.check_output(['git','-C',str(ARM),'rev-parse','HEAD'],text=True).strip()!=PIN:
        raise ValueError('STL source changed')
    if subprocess.check_output(['git','-C',str(ARM),'status','--porcelain','--','STL/Gauges','STL/SO101','LICENSE']):
        raise ValueError('Modified STL source')
    out=ROOT/'hardware/print'
    out.mkdir(exist_ok=True)
    files=sorted(p for folder in ['Gauges','SO101'] for p in (STL/folder).rglob('*') if p.suffix.lower()=='.stl')
    result=[inspect(p) for p in files]
    with (out/'manifest.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    gauges=[p for p in files if p.parent.name=='Gauges']
    plates=[p for p in files if p.parent.name in ('Leader','Follower')]
    assert len(gauges)==4 and len(plates)==6
    if a.kits:
        pack(out,'gauges',gauges)
        for p in plates:
            pack(out,p.stem,[p])
            if p.name.startswith('BambuLabA1mini'):
                split_mini(p,out)
    print('Checked files',len(files),'revision',PIN)
    for r in result:
        if (STL/r['file']) in plates:
            print(r['file'],r['x_mm'],r['y_mm'],r['z_mm'])


if __name__=='__main__':
    main()
