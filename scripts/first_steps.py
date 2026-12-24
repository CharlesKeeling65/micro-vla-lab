"""无需显卡，从公开的仿真快照复核每组 2,000 个仿真回合和一次动作块。"""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'examples'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arrays', action='store_true', help='用 NumPy 读取双摄仿真时间序列')
    args = p.parse_args()
    tested = ['full', 'seq_nocrop', 'big', 'big_nocrop']
    tested.extend(k for k in ('local25','local_final','local40') if (ROOT/k/'summary.json').exists())
    for model in tested:
        summary = json.loads((ROOT / model / 'summary.json').read_text())
        tasks = summary['per_task']
        assert {(t['suite'], t['task_index']) for t in tasks} == {
            (suite, i) for suite in ('spatial', 'object', 'goal', 'ten') for i in range(10)}
        assert all(t['episodes'] == 50 and 0 <= t['successes'] <= 50 for t in tasks)
        successes = sum(t['successes'] for t in tasks)
        assert summary['complete_2000'] and summary['overall']['successes'] == successes
        assert math.isclose(summary['overall']['success_rate'], successes / 2000)
        print(f'{model:12}  {successes}/2000  {successes/2000:.2%}')
    clip = ROOT / 'pilot/spatial_00_00.json'
    info = json.loads(clip.read_text())
    print(info['prompt'])
    step = 42
    block, row = divmod(step, 16)
    assert info['steps'] == 80 and info['success']
    print(f'索引 {step} 取第 {block + 1} 块第 {row + 1} 行。最近一次观察在 t={block*16}。')
    if args.arrays:
        import numpy as np
        with np.load(clip.with_suffix('.npz'), allow_pickle=False) as arrays:
            chunks = arrays['predictions']
            sent = arrays['executed']
            assert chunks.shape == (5, 16, 7) and sent.shape == (80, 7)
            assert arrays['rgb_at_replans'].shape == (5, 2, 256, 256, 3)
            assert arrays['text'].item() == info['prompt']
            raw = chunks.reshape(-1, 7)
            np.testing.assert_allclose(sent[:, :6], np.clip(raw[:, :6], -1, 1), atol=1e-6)
            np.testing.assert_array_equal(sent[:, 6], np.where(raw[:, 6] >= 0, 1, -1))
            turns = np.flatnonzero(np.diff(sent[:, -1])) + 1
            assert step in turns and sent[step, -1] == 1
            print('原始预测', chunks[block, row])
            print('实际发送', sent[step])
            print('夹爪符号切换', turns)
            print('闭合指令与成功抓住物体是两个需要分别验证的事件。')


if __name__ == '__main__':
    main()
