"""Replay time shifts against recorded SO-101 commands. No training or hardware access."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from hardware.fruit_data import CAMERAS, CHUNK, STRIDE, COMMIT, demo, metadata
from hardware.motion_probe import MotionHead, MODES, observations
from hardware.video_probe import D, Head, SEEDS
from microvla.data import ROOT
from scripts.fruit_report import estimate, metric
from scripts.prepare_sources import digest


PLAN = ROOT/'references/sensor-delay.md'
DELAYS = (4, 8, 12)
SHIFTS = ('front', 'wrist', 'both', 'state', 'all', 'skip')
ROWS = 4


def timeline(ids, mask):
    """Position of each anchor within an episode. Return only equally scorable windows."""
    if ids.ndim != 1 or mask.shape != (len(ids), CHUNK) or not len(ids) or mask.dtype != torch.bool:
        raise ValueError('Need [N] IDs and a [N,16] boolean mask')
    if (ids[1:] < ids[:-1]).any() or (mask[:, 1:] & ~mask[:, :-1]).any() or not mask[:, 0].all():
        raise ValueError('Unsorted episode IDs or invalid tail padding')
    pos = torch.arange(len(ids))
    first = torch.cat((torch.ones(1, dtype=torch.bool), ids[1:] != ids[:-1]))
    offset = pos - torch.where(first, pos, 0).cummax(0).values
    keep = (offset * STRIDE >= 24) & mask[:, :ROWS].all(dim=1)
    anchors = pos[keep]
    if not len(anchors):
        raise ValueError('No shared anchors')
    for gap in DELAYS:
        source = anchors - gap//STRIDE
        if not torch.equal(ids[source], ids[anchors]) or not mask[source, gap:gap+ROWS].all():
            raise ValueError('A delayed window crosses an episode boundary')
    return anchors, offset * STRIDE


def cameras(z, t, old, side):
    """The two independently encoded views are contiguous in this project's cache."""
    if z.ndim != 2 or z.shape[1] != D or tuple(CAMERAS) != ('front','wrist'):
        raise ValueError('Unexpected camera layout')
    if side not in SHIFTS:
        raise ValueError('Unknown intervention')
    front = t if side in ('wrist','state') else old
    wrist = t if side in ('front','state') else old
    return torch.cat((z[front, :D//2], z[wrist, D//2:]), dim=1)


def restore(delta, observed, first):
    """Delta refers to the observed position. Do not supply unavailable current positions."""
    if first not in (0, *DELAYS) or delta.shape != (len(observed), CHUNK, 6) or observed.shape[1:] != (6,):
        raise ValueError('Expected a valid starting row and a six-joint policy')
    return delta[:, first:first+ROWS].double() + observed[:, None].double()


def read_weights(run, mode, use_motion, seed, d, test):
    folder = run/('motion/b160' if use_motion else 'video_probe')/f's{seed}'/mode
    info = json.loads((folder/'summary.json').read_text())
    for name in ('model.pt','heldout.npz'):
        assert digest(folder/name) == info['artifacts'][name]
    cfg = info['config']
    assert (cfg['seed'], cfg['mode'], cfg['steps']) == (seed, mode, 3000)
    pkg = torch.load(folder/'model.pt', weights_only=True, map_location='cpu')
    assert (pkg['seed'], pkg['mode'], pkg['steps']) == (seed, mode, 3000)
    required = {mode, 'states', 'delta'} | ({'motion'} if use_motion else set())
    assert set(pkg['stats']) == required
    for k in required:
        for a,b in zip(pkg['stats'][k], d['stats'][k], strict=True):
            torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
    head = MotionHead() if use_motion else Head()
    head.load_state_dict(pkg['head'],strict=True)
    with np.load(folder/'heldout.npz', allow_pickle=False) as f:
        for k,field in [('ids','ep'),('mask','mask'),('truth','delta')]:
            np.testing.assert_array_equal(f[k], d[field][test].numpy())
        saved = torch.from_numpy(f['correct'])
    return head.eval(), pkg['stats']['delta'], saved, info['artifacts']['model.pt']


def intervention(dim, gap):
    if dim not in SHIFTS or gap not in DELAYS:
        raise ValueError('Invalid delay condition')
    return dim in ('state','all','skip'), gap if dim == 'skip' else 0


@torch.inference_mode()
def measure(run, out):
    if not __debug__ or digest(PLAN) != PLAN.with_suffix('.sha256').read_text().split()[0]:
        raise ValueError('Use normal Python with the original plan')
    d = observations(160, MODES)
    test = torch.where(d['val'])[0]
    ids, states, tasks, mask = (d[k][test] for k in ('ep','states','labels','mask'))
    s, motion = d['states_z'][test], d['motion'][test]
    anchors, frames = timeline(ids, mask)
    ep = ids[anchors].numpy()
    unique, counts = np.unique(ep, return_counts=True)
    assert len(unique) == 40
    meta = metadata()
    fruit = np.array([meta[i]['label'] for i in unique])
    assert list(np.bincount(fruit)) == [27,6,7]
    labels = torch.empty((len(anchors), ROWS, 6), dtype=torch.float64)
    # Independent labels from the original parquet rows, never from the shifted feature cache.
    for i in unique:
        ix = torch.from_numpy(np.flatnonzero(ep == i))
        indexes = frames[anchors[ix]][:,None] + torch.arange(ROWS)
        state, target = demo(meta[i])
        torch.testing.assert_close(states[anchors[ix]],torch.from_numpy(state)[indexes[:,0]],rtol=0,atol=0)
        labels[ix] = torch.from_numpy(target)[indexes].double()
    torch.testing.assert_close(restore(d['delta'][test][anchors], states[anchors], 0), labels, rtol=1e-6,atol=2e-5)
    scale = d['stats']['delta'][1].double()
    assert torch.isfinite(labels).all() and (scale > 0).all()
    def errors(p):
        x = ((p-labels).abs()/scale).mean((1,2)).numpy()
        assert np.isfinite(x).all()
        return np.array([x[ep == i].mean() for i in unique])

    names = ['fresh'] + [f'{condition}_{gap}' for gap in DELAYS for condition in SHIFTS]
    report, raw, weights, checks = {}, {}, {}, {}
    rows = []
    for use_motion in (False,True):
        for mode in MODES:
            key = mode + ('_q' if use_motion else '')
            table = {n:[] for n in names}
            weights[key] = []
            max_err = 0.
            z = d[mode+'_z'][test]
            for seed in SEEDS:
                head, (mu, sd), reference, sha = read_weights(run, mode, use_motion, seed, d, test)
                weights[key].append(sha)
                def predict(feat, state_index):
                    # The task stays constant within the episode.
                    args = feat,s[state_index],tasks[state_index]
                    y = head(*args, motion[state_index]) if use_motion else head(*args)[0]
                    return y*sd+mu

                def check_prediction(y, target):
                    nonlocal max_err
                    diff = float(((y-target)/sd).abs().max())
                    max_err = max(max_err, diff)
                    assert diff < 2e-4, (key, seed, diff)

                fresh = predict(z, torch.arange(len(test)))
                check_prediction(fresh, reference)
                table['fresh'].append(errors(restore(fresh[anchors], states[anchors], 0)))
                for gap in DELAYS:
                    old = anchors-gap//STRIDE
                    assert torch.equal(tasks[old],tasks[anchors])
                    delayed = None
                    for condition in SHIFTS:
                        stale_state, first_row = intervention(condition, gap)
                        si = old if stale_state else anchors
                        if condition != 'skip':
                            y = predict(cameras(z,anchors,old,condition),si)
                            if condition == 'all':
                                check_prediction(y, reference[old])
                                delayed = y
                            if mode == 'blind' and not stale_state:
                                check_prediction(y, reference[anchors])
                        else:
                            assert delayed is not None
                            y = delayed
                        table[f'{condition}_{gap}'].append(errors(restore(y, states[si], first_row)))
            values = {k:np.stack(v) for k,v in table.items()}
            raw[key] = np.stack([values[k] for k in names])
            checks[key] = max_err
            def paired(x,y):
                diff = estimate(x,y,counts,fruit)
                return dict(change=diff['gain']['mean'], ci=diff['bootstrap95'])
            group = {}
            for name,x in values.items():
                by_seed = (x*counts).sum(1)/counts.sum()
                summary = dict(**metric(by_seed), vs_fresh=paired(x,values['fresh']))
                if name.startswith('skip_'):
                    summary['vs_old'] = paired(x,values[name.replace('skip_','all_')])
                if mode == 'blind' and name.split('_')[0] in ('front','wrist','both'):
                    np.testing.assert_allclose(x,values['fresh'],atol=1e-6,rtol=0)
                group[name] = summary
                rows.append(dict(model=key, condition=name, anchors=len(anchors), commands=ROWS*len(anchors),
                                 **{f's{s}':v for s,v in zip(SEEDS,by_seed)}, mean=summary['mean'],
                                 change=summary['vs_fresh']['change'], low=summary['vs_fresh']['ci'][0],
                                 high=summary['vs_fresh']['ci'][1]))
            report[key] = group
            print(key, *(f"{group[k]['mean']:.5f}" for k in ['fresh',*(f'{s}_8' for s in SHIFTS)]),flush=True)

    result = dict(source=COMMIT, plan=digest(PLAN), seeds=list(SEEDS), conditions=names, delays=list(DELAYS),
                  valid_episodes=len(unique), eligible=len(anchors), targets=len(anchors)*ROWS, fps=30,
                  scale=scale.tolist(), weights=weights, max_replay_z=checks, groups=report,
                  notes='Offline labels, first four rows, only common anchors. Change = delayed minus fresh.')
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez(out.with_suffix('.npz'), ids=unique, counts=counts, fruit=fruit, seeds=SEEDS, names=names, **raw)
    with out.with_suffix('.csv').open('w',encoding='utf-8',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    out.with_suffix('.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    print('Common anchors',len(anchors),'target rows with overlap',len(anchors)*ROWS,'max replay z',max(checks.values()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'runs/analysis/sensor_delay')
    p.add_argument('--threads',type=int,default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    measure(ROOT/'runs', args.out)
