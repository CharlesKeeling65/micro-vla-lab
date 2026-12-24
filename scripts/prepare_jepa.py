"""Optional V-JEPA 2.1 encoder. Verify or restore Meta's public checkpoint and source."""
import argparse
from pathlib import Path
import subprocess
from scripts.prepare_sources import repository,digest,ROOT

URL='https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt'
MODEL=ROOT/'weights/vjepa21/model.pt'
REPO=ROOT/'vendor/vjepa2'


def prepare(offline):
    repository('facebookresearch/vjepa2','vjepa2-commit.txt',offline)
    expected=(ROOT/'sources/vjepa2-weight.sha256').read_text().split()[0]
    if not MODEL.is_file():
        if offline:
            raise FileNotFoundError(MODEL)
        MODEL.parent.mkdir(parents=True,exist_ok=True)
        tmp=MODEL.with_suffix('.pt.part')
        subprocess.run(['curl','-q','-fsSL','--retry','4','--max-time','1800',URL,'-o',str(tmp)],check=True)
        if digest(tmp)!=expected:
            raise ValueError('Different source file. Inspect the new revision separately.')
        tmp.replace(MODEL)
    if digest(MODEL)!=expected:
        raise ValueError('Checkpoint mismatch')
    print('Verified',MODEL,expected)
    return expected


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline',action='store_true')
    prepare(parser.parse_args().offline)
