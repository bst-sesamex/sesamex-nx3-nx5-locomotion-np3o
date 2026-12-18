"""Closed-loop Go2 rollouts of the NP3O actor on CPU (MuJoCo + mujoco_menagerie unitree_go2) to collect
realistic [1,225] observation windows. Isaac Gym (GPU) is not available here.
Mirrors the repo env: dt 0.005 x decimation 4 (50 Hz policy), PD kp=40 kd=1, action_scale 0.25 (hips x0.5),
low-pass 0.2*last + 0.8*cur, obs = [ang_vel*0.25, gravity, cmd*(2,2,0.25), dof_pos-default, dof_vel*0.05, last_action].
usage: rollout_mujoco.py <menagerie/unitree_go2/scene.xml> <ckpt> <out.npz> <seed> <n_episodes> <steps>"""
import sys
import numpy as np, mujoco, torch
from np3o_net import load

xml, ckpt, out, seed, n_ep, steps = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
rng = np.random.default_rng(seed)
net = load(ckpt)
m = mujoco.MjModel.from_xml_path(xml)
m.opt.timestep = 0.005
m.dof_damping[6:] = 0.0
m.dof_frictionloss[6:] = 0.0
d = mujoco.MjData(m)
PERM = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]  # menagerie (FL,FR,RL,RR) <-> policy (FR,FL,RR,RL), self-inverse
DEFAULT = np.array([-0.1, 0.8, -1.5, 0.1, 0.8, -1.5, -0.1, 1.0, -1.5, 0.1, 1.0, -1.5])  # policy order
HIP = [0, 3, 6, 9]
TLIM = np.array([23.7, 23.7, 45.43] * 4)
KP, KD = 40.0, 1.0
all_obs, all_act, ep_id, fell = [], [], [], 0

for ep in range(n_ep):
    mujoco.mj_resetData(m, d)
    q0 = np.zeros(12); q0[:] = DEFAULT[PERM]
    d.qpos[:3] = [0, 0, 0.34]; d.qpos[3:7] = [1, 0, 0, 0]; d.qpos[7:] = q0
    mujoco.mj_forward(m, d)
    last = np.zeros(12); hist = None
    cmd = np.zeros(3); fr = []
    for t in range(steps):
        if t % int(rng.integers(100, 200)) == 0:
            cmd = np.array([rng.uniform(-0.5, 1.0), rng.uniform(-0.4, 0.4), rng.uniform(-1.0, 1.0)])
            if rng.random() < 0.15: cmd[:] = 0
        R = d.xmat[1].reshape(3, 3)
        grav = R.T @ np.array([0, 0, -1.0])
        wb = d.qvel[3:6]
        qp = d.qpos[7:][PERM]; qv = d.qvel[6:][PERM]
        frame = np.concatenate([wb * 0.25, grav, cmd * np.array([2.0, 2.0, 0.25]),
                                qp - DEFAULT, qv * 0.05, last]).astype(np.float32)
        frame = np.clip(frame, -100, 100)
        hist = [frame] * 5 if hist is None else hist[1:] + [frame]
        win = np.concatenate(hist)[None].astype(np.float32)
        with torch.no_grad():
            a = net(torch.from_numpy(win))[0].numpy()
        all_obs.append(win[0]); all_act.append(a); ep_id.append(ep)
        filt = 0.2 * last + 0.8 * a
        tgt = DEFAULT + 0.25 * filt
        tgt[HIP] = DEFAULT[HIP] + 0.125 * filt[HIP]
        last = a.copy()
        if rng.random() < 0.01:  # random push
            d.qvel[0:2] += rng.uniform(-0.5, 0.5, 2)
        for _ in range(4):
            qp = d.qpos[7:][PERM]; qv = d.qvel[6:][PERM]
            tau = np.clip(KP * (tgt - qp) - KD * qv, -TLIM, TLIM)
            ctrl = np.zeros(12); ctrl[PERM] = tau
            d.ctrl[:] = ctrl
            mujoco.mj_step(m, d)
        if d.qpos[2] < 0.15 or grav[2] > -0.4:
            fell += 1; break
    print(f"ep {ep} steps {t + 1} z={d.qpos[2]:.2f}", flush=True)
all_obs = np.array(all_obs, np.float32); all_act = np.array(all_act, np.float32)
np.savez(out, obs=all_obs, act=all_act, ep=np.array(ep_id))
print("frames", len(all_obs), "falls", fell, "obs range", all_obs.min(), all_obs.max())
