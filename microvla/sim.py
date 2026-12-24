"""LIBERO-only adapter. Commands here are OSC_POSE inputs, never servo targets."""
import numpy as np
import torch
from .data import resize, transform

CAMERAS = ('agentview_image', 'robot0_eye_in_hand_image')


def task_env(suite, index, seed=7, size=256):
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    bench = benchmark.get_benchmark_dict()['libero_'+('10' if suite == 'ten' else suite)]()
    # Pin the official LIBERO repository and scope the NumPy allow-list to its
    # initial state arrays. Never switch the global torch.load default.
    safe = [np.core.multiarray._reconstruct, np.ndarray, np.dtype,
            np.dtypes.Float64DType, np.dtypes.Float32DType]
    with torch.serialization.safe_globals(safe):
        states = bench.get_task_init_states(index)
    assert len(states) >= 50 and np.isfinite(states).all()
    env = OffScreenRenderEnv(bddl_file_name=bench.get_task_bddl_file_path(index),
                             camera_heights=size, camera_widths=size, hard_reset=False,
                             control_freq=20, horizon=1000)
    env.seed(seed)
    return env, states, bench.get_task(index).language


def state_vector(obs):
    quat = obs['robot0_eef_quat']  # xyzw
    w = float(np.clip(quat[3], -1., 1.))
    den = np.sqrt(1. - w*w)
    aa = quat[:3] * (2.*np.arccos(w)/den) if den > 1e-8 else np.zeros(3)
    return np.concatenate([obs['robot0_eef_pos'], aa, obs['robot0_gripper_qpos']]).astype('float32')


def cameras(obs):
    # The released OpenVLA JPEGs are rotated by 180 degrees relative to
    # robosuite's raw RGB arrays in this version.
    return tuple(np.ascontiguousarray(obs[k][::-1, ::-1]) for k in CAMERAS)


def policy_input(obs, device, crop=0.9, interp='linear'):
    a,w = cameras(obs)
    rgb = np.array([[resize(a, crop, interp=interp), resize(w, interp=interp)]])
    pair = transform(rgb, device)
    state = torch.as_tensor(state_vector(obs)[None], device=device)
    return pair[:, 0], pair[:, 1], state


def command(pred, gripper='sign'):
    if pred.shape != (7,) or not np.isfinite(pred).all():
        raise ValueError('Invalid simulator action')
    ctrl = np.clip(pred, -1., 1.)
    if gripper == 'sign':
        ctrl[6] = 1. if ctrl[6] >= 0 else -1.
    elif gripper != 'raw':
        raise ValueError(gripper)
    return ctrl.tolist()


def reset_task(env, state, settle=10):
    env.reset()
    obs = env.set_init_state(state)
    for _ in range(settle):
        obs, _, _, _ = env.step([0., 0., 0., 0., 0., 0., -1.])
    return obs

