"""Small, transparent RLDS reader. Uses no TensorFlow, keeps episode boundaries."""
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
import torch
from tfrecord import example_pb2
from tfrecord.reader import tfrecord_iterator

ROOT = Path(__file__).resolve().parents[1]
SUITES = ('spatial','object','goal','ten')
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
cv2.setNumThreads(1)


def shards(suite):
    if suite not in SUITES:
        raise ValueError(suite)
    name = '10' if suite == 'ten' else suite
    root = ROOT/'data/rlds'/('libero_'+name+'_no_noops')/'1.0.0'
    return sorted(p for p in root.glob('*.tfrecord-*-of-*') if not p.name.endswith('.part'))


@dataclass
class Episode:
    uid: str
    language: str
    state: np.ndarray
    action: np.ndarray
    agent: list
    wrist: list

    def chunk(self, t, length=16):
        if t < 0 or t + length > len(self.action):
            raise IndexError('This action chunk crosses the episode boundary.')
        return self.action[t:t+length]

    def frames(self, t):
        return tuple(decode(v[t]) for v in (self.agent, self.wrist))


def decode(blob):
    img = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError('Cannot decode image')
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_shard(path):
    for i, datum in enumerate(tfrecord_iterator(str(path), None)):
        feature = example_pb2.Example.FromString(bytes(datum)).features.feature
        def blobs(key):
            return list(feature['steps/'+key].bytes_list.value)
        def floats(key, width):
            values = feature['steps/'+key].float_list.value
            return np.asarray(values, dtype=np.float32).reshape(-1, width)
        labels = blobs('language_instruction')
        states = floats('observation/state', 8)
        actions = floats('action', 7)
        agent = blobs('observation/image')
        wrist = blobs('observation/wrist_image')
        if len(set(labels)) != 1 or len({len(x) for x in (states, actions, labels, agent, wrist)}) != 1:
            raise ValueError(f'Inconsistent episode {path} #{i}')
        if not (np.isfinite(states).all() and np.isfinite(actions).all()):
            raise ValueError('Non-finite demonstration')
        yield Episode(f'{path.name}:{i}', labels[0].decode('utf8'), states, actions, agent, wrist)


def resize(img, crop=1., rotation=0, interp='linear'):
    if not 0 < crop <= 1 or img.ndim != 3 or img.shape[-1] != 3 or img.dtype != np.uint8:
        raise ValueError('Expected HWC uint8 RGB, 0 < crop <= 1.')
    if rotation == 180:
        img = img[::-1, ::-1]
    elif rotation == 'v':
        img = img[::-1]
    elif rotation == 'h':
        img = img[:, ::-1]
    elif rotation != 0:
        raise ValueError(rotation)
    h, w = img.shape[:2]
    dh, dw = int(round(h*crop)), int(round(w*crop))
    i, j = (h-dh)//2, (w-dw)//2
    im = np.ascontiguousarray(img[i:i+dh, j:j+dw])
    if interp == 'pil':
        from PIL import Image
        return np.array(Image.fromarray(im).resize((224,224), Image.Resampling.BILINEAR))
    return cv2.resize(im, (224, 224), interpolation={'linear':cv2.INTER_LINEAR,
        'area':cv2.INTER_AREA, 'cubic':cv2.INTER_CUBIC}[interp])


def transform(rgb, device='cpu', norm='imagenet'):
    # Input batch shape: B x 2 x 224 x 224 x 3
    x = torch.as_tensor(rgb, device=device).permute(0, 1, 4, 2, 3).float()/255.
    if norm == 'imagenet':
        x = (x - x.new_tensor(MEAN)[:,None,None]) / x.new_tensor(STD)[:,None,None]
    elif norm == 'half':
        x = x*2 - 1
    elif norm != 'none':
        raise ValueError(norm)
    return x.contiguous()


def sample_demos(episodes=4, frames=4, shard=0, seed=18, suites=SUITES):
    """Random frames from the first episodes in each specified shard, for calibration."""
    rng = np.random.default_rng(seed)
    images, texts, states, targets, keys = [], [], [], [], []
    for suite in suites:
        files = shards(suite)
        if not files:
            raise FileNotFoundError('Run python scripts/fetch_data.py first')
        for i, ep in enumerate(read_shard(files[shard])):
            if i >= episodes:
                break
            for t in sorted(rng.choice(len(ep.action)-15, frames, replace=False)):
                images.append(ep.frames(t))
                texts.append(ep.language)
                states.append(ep.state[t])
                targets.append(ep.chunk(t))
                keys.append((ep.uid,int(t)))
    return np.array(images), texts, np.stack(states), np.stack(targets), keys

