"""Replay saved controls in LIBERO and evaluate each conjunct at every video frame.

No learned policy or camera matching is involved. Requires the pinned LIBERO
environment and selected full-render NPZ files, but no weights or GPU.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from microvla.sim import task_env, reset_task, state_vector
from scripts.evaluate import step_no_pixels

ROOT = Path(__file__).resolve().parents[1]
SELECTION = {25000: ('local25', (8, 9)), 40000: ('local40', (0, 6, 8, 9))}
NAMES = {
    'in alphabet_soup_1 basket_1_contain_region': '字母汤罐头在篮内',
    'in tomato_sauce_1 basket_1_contain_region': '番茄酱在篮内',
    'on porcelain_mug_1 plate_1': '白杯在盘上',
    'on chocolate_pudding_1 living_room_table_plate_right_region': '布丁在盘右的指定区域',
    'on moka_pot_1 flat_stove_1_cook_region': '摩卡壶 1 在炉上',
    'on moka_pot_2 flat_stove_1_cook_region': '摩卡壶 2 在炉上',
    'turnon flat_stove_1': '炉子已打开',
    'in white_yellow_mug_1 microwave_1_heating_region': '黄白杯在炉内',
    'close microwave_1': '微波炉门已关',
}


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def replay(path, record):
    task = int(record['task'])
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    env, states, prompt = task_env('ten', task, 7, 256)
    try:
        with np.load(path, allow_pickle=False) as trace:
            sent = trace['executed']
            observed = trace['states']
            assert prompt == trace['text'].item()
            assert len(sent) == len(observed) == int(record['steps'])
        obs = reset_task(env, states[0], 10)
        assert digest(states[0]) == record['init_file_state']
        assert digest(env.robots[0].controller.initial_joint) == record['nullspace']
        goals = env.env.parsed_problem['goal_state']
        predicates = [' '.join(g).lower() for g in goals]
        labels = [NAMES[g] for g in predicates]

        def flags():
            return [bool(env.env._eval_predicate(g)) for g in goals]

        trajectory = [flags()]
        drift = 0.
        for t, a in enumerate(sent):
            before = state_vector(obs)
            drift = max(drift, float(np.max(np.abs(before-observed[t]))))
            np.testing.assert_array_equal(before, observed[t], err_msg=f'{path.name}, t={t}')
            obs, _, done, _ = step_no_pixels(env, a.tolist(), obs)
            trajectory.append(flags())
            assert all(trajectory[-1]) == bool(done) == (t+1 == len(sent) and record['success'] == '1')
        changes = [dict(t=i, flags=f) for i, f in enumerate(trajectory) if i==0 or f!=trajectory[i-1]]
        print(path.stem, len(sent), predicates, changes, flush=True)
        return dict(n=len(sent), max_abs_state=drift, predicates=predicates, labels=labels, changes=changes)
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    default = ROOT/('examples' if (ROOT/'examples').is_dir() else 'runs')
    p.add_argument('--root', type=Path, default=default)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    if not __debug__:
        p.error('Enable integrity checks')
    with (args.root/'analysis/training.csv').open(newline='', encoding='utf-8') as f:
        records = {(int(r['step']),int(r['task'])):r for r in csv.DictReader(f)
                   if r['render']=='full' and r['suite']=='ten' and r['episode']=='0'}
    output = {}
    for step,(folder,tasks) in SELECTION.items():
        for t in tasks:
            name = f'{folder}/ten_{t:02}_00'
            output[name] = replay(args.root/(name+'.npz'),records[step,t])
    path = args.out or args.root/'analysis/subgoals.json'
    path.write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
