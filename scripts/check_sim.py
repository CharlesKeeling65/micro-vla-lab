"""One uncoupled simulator check, no policy needed."""
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv

if __name__ == '__main__':
    t = time.monotonic()
    b = benchmark.get_benchmark_dict()['libero_spatial']()
    with torch.serialization.safe_globals([np.core.multiarray._reconstruct, np.ndarray, np.dtype,
                                           np.dtypes.Float64DType, np.dtypes.Float32DType]):
        states = b.get_task_init_states(3)
    print('shape', states.shape, b.get_task(3))
    env = OffScreenRenderEnv(bddl_file_name=b.get_task_bddl_file_path(3), camera_heights=256,
                             camera_widths=256, hard_reset=False)
    try:
        env.seed(7)
        env.reset()
        obs = env.set_init_state(states[0])
        from OpenGL import GL
        print(GL.glGetString(GL.GL_RENDERER))
        print('Env init took', time.monotonic()-t)
        t = time.monotonic()
        for _ in range(20):
            obs, rew, done, info = env.step([0.,0.,0.,0.,0.,0.,-1.])
        print('20 steps took', time.monotonic()-t, obs.keys())
        Path('runs').mkdir(exist_ok=True)
        for k,v in obs.items():
            if k.endswith('image'):
                Image.fromarray(v).save('runs/env_'+k+'.png')
            if ('eef' in k or 'gripper' in k) and not k.endswith('image'):
                print(k,v)
    finally:
        env.close()
