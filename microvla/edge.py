"""Small CPU runtime for 40 known LIBERO commands. Requires NumPy, Pillow, ONNX Runtime.
The graph omits text encoding. Text features are fixed before export.
No PyTorch or simulator is needed for replay. No actuator interface.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import onnxruntime as ort
from PIL import Image


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def preprocess(rgb, state, crop=.9):
    """Two upright RGB views, NOT raw robosuite buffers. Shapes [2,H,W,3], [8]."""
    if rgb.ndim!=4 or rgb.shape[0]!=2 or rgb.shape[-1]!=3 or rgb.dtype!=np.uint8:
        raise ValueError('Expected two upright uint8 RGB views.')
    if not 0<crop<=1:
        raise ValueError('Invalid crop side ratio')
    h,w=rgb.shape[1:3]
    hh,ww=round(h*crop),round(w*crop)
    i,j=(h-hh)//2,(w-ww)//2
    pairs=[rgb[0,i:i+hh,j:j+ww],rgb[1]]
    x=np.stack([np.asarray(Image.fromarray(im).resize((224,224),Image.Resampling.BILINEAR)) for im in pairs])
    x=(x.astype('float32')/255-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    x=x.transpose(0,3,1,2).copy()
    obs=np.asarray(state,dtype='float32')
    if obs.shape!=(8,) or not np.isfinite(obs).all():
        raise ValueError('Invalid simulator state')
    return x[:1],x[1:],obs[None]


class Edge:
    """Single-batch inference in FP32 or with selected constant matrix multiplications quantized."""
    def __init__(self,path,threads=4):
        path=Path(path)
        self.card=json.loads((path.parent/'card.json').read_text())
        info=self.card['files'][path.name]
        if digest(path)!=info['sha256'] or digest(path.parent/'text.npz')!=self.card['text_sha256']:
            raise ValueError('Graph or prompt table changed after export')
        settings=ort.SessionOptions()
        settings.intra_op_num_threads=threads
        settings.inter_op_num_threads=1
        settings.add_session_config_entry('session.intra_op.allow_spinning','0')
        self.session=ort.InferenceSession(str(path),settings,providers=['CPUExecutionProvider'])
        with np.load(path.parent/'text.npz',allow_pickle=False) as table:
            self.embeddings={k:x[None] for k,x in zip(table['labels'].tolist(),table['features'])}
        self.mean=np.array(self.card['mean'],np.float32)
        self.std=np.array(self.card['std'],np.float32)

    def embed(self,prompt):
        if prompt not in self.embeddings:
            raise ValueError('Instruction not in the exported list. No prediction.')
        return self.embeddings[prompt]

    def normalized(self,scene,text,wrist,state):
        z=self.session.run(['z'],dict(scene=scene,text=text,wrist=wrist,state=state))[0]
        if z.shape!=(1,16,7) or not np.isfinite(z).all():
            raise RuntimeError('Unexpected policy output')
        return z

    def predict(self,rgb,prompt,state,crop=.9):
        a,w,s=preprocess(rgb,state,crop)
        return self.normalized(a,self.embed(prompt),w,s)[0]*self.std+self.mean


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('graph',type=Path)
    ap.add_argument('trace',type=Path)
    ap.add_argument('--threads',type=int,default=4)
    args=ap.parse_args()
    agent=Edge(args.graph,args.threads)
    with np.load(args.trace,allow_pickle=False) as f:
        cmd=f['text'].item()
        actions=agent.predict(f['rgb_at_replans'][0],cmd,f['states'][0])
    print('LIBERO only.',cmd,actions.shape,actions[0])

