"""Pure CPU replay. This file is included alongside edge.py in the local exercise ZIP."""
from pathlib import Path
import json
import numpy as np
from edge import Edge, digest

folder=Path(__file__).resolve().parent


def run():
    manifest=json.loads((folder/'manifest.json').read_text())
    for name,sha in manifest.items():
        if digest(folder/name)!=sha:
            raise ValueError('Changed file: '+name)
    with np.load(folder/'example.npz',allow_pickle=False) as trace:
        text=trace['text'].item()
        inputs=trace['rgb_at_replans']
        states=trace['states'][::16]
        expected=trace['predictions']
    assert len(inputs)==len(states)==5
    for mode in ['fp32','w8']:
        agent=Edge(folder/(mode+'.onnx'))
        assert len(agent.embeddings)==40
        values=np.stack([agent.predict(rgb,text,state) for rgb,state in zip(inputs,states)])
        assert values.shape==expected.shape==(5,16,7)
        err=np.abs(values-expected)
        flips=int(np.sum((values[:,:,6]>=0)!=(expected[:,:,6]>=0)))
        print(mode,'shape',values.shape,'mean |delta|',f'{err.mean():.7f}',
              'max |delta|',f'{err.max():.7f}','sign changes',flips,'/ 80')
        if mode=='fp32' and (err.max()>.001 or flips):
            raise ValueError('FP32 replay mismatch')
        if mode=='w8' and err.mean()>.05:
            raise ValueError('W8 discrepancy requires investigation')
        try:
            agent.embed('unknown task')
        except ValueError:
            pass
        else:
            raise ValueError('Unsupported text was accepted')
    print('CPU replay complete. No robot connected.')


if __name__=='__main__':
    run()
