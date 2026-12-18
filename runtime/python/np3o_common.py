"""Shared CPU pre/post-processing for the NP3O Go2 locomotion policy (numpy only).

Model I/O (C1200 package, see the .meta):
  obs_hist INT16 DWH [225] (pitch 240 elements), dequant scale from .meta (2^-12), 5 frames x 45, oldest first
  action   INT16 WHD [12]  (pitch 16)  -> PyBSNN returns dequantised float32
Frame layout (45, all values already multiplied by the training obs scales, Unitree joint order FR,FL,RR,RL):
  [0:3]   base angular velocity (body frame, rad/s) * 0.25
  [3:6]   projected gravity (unit vector, body frame)
  [6:9]   command (vx, vy, wz) * (2.0, 2.0, 0.25)
  [9:21]  joint pos - default joint pos (rad)         * 1.0
  [21:33] joint vel (rad/s)                           * 0.05
  [33:45] previous raw policy action (before scaling/filter)
Window = frames t-4..t concatenated (4 history frames + the current one). At start-up the history is filled with
the first frame (same as the training env on reset). Observation clip: +-100 (training) and the int16 grid (+-8).
Post: raw action a -> filtered = 0.2*a_prev + 0.8*a -> target = default + 0.25*filtered (hips: 0.125).
"""
import glob
import json
import os
from collections import deque

import numpy as np

NP, NH, NA = 45, 5, 12
OBS_SCALE = dict(lin_vel=2.0, ang_vel=0.25, dof_pos=1.0, dof_vel=0.05)
CLIP_OBS = 100.0
ACTION_SCALE = 0.25
HIP_SCALE_REDUCTION = 0.5
FILTER_LAST = 0.2  # training env enables use_filter: filtered = 0.2*last_action + 0.8*action
# default joint angles, Unitree order FR, FL, RR, RL x (hip, thigh, calf)
DEFAULT_POS = np.array([-0.1, 0.8, -1.5, 0.1, 0.8, -1.5, -0.1, 1.0, -1.5, 0.1, 1.0, -1.5], np.float32)
HIP_IDX = [0, 3, 6, 9]
CONTROL_HZ = 50


def read_meta(model_dir):
    meta = glob.glob(os.path.join(model_dir, "*.meta"))
    if not meta:
        raise FileNotFoundError(f"no .meta in {model_dir}")
    with open(meta[0], "r", encoding="utf-8") as f:
        info = json.load(f)
    tin = {t["tensor_name"]: t for k, t in info["in_tensors"].items() if k.startswith("tensor_")}
    tout = {t["tensor_name"]: t for k, t in info["out_tensors"].items() if k.startswith("tensor_")}
    return tin, tout


def quantize_int16(x, scale):
    """Same rounding as the C++ runtime: clip(floor(x / s + 0.5), -32768, 32767)."""
    return np.clip(np.floor(x / scale + 0.5), -32768, 32767).astype(np.int16)


def make_frame(ang_vel, gravity, cmd, q, dq, last_action):
    """Build one 45-d frame from raw robot signals (q, dq in Unitree order FR,FL,RR,RL; cmd = vx, vy, wz)."""
    f = np.concatenate([
        np.asarray(ang_vel, np.float32) * OBS_SCALE["ang_vel"],
        np.asarray(gravity, np.float32),
        np.asarray(cmd, np.float32) * np.array([OBS_SCALE["lin_vel"], OBS_SCALE["lin_vel"], OBS_SCALE["ang_vel"]], np.float32),
        (np.asarray(q, np.float32) - DEFAULT_POS) * OBS_SCALE["dof_pos"],
        np.asarray(dq, np.float32) * OBS_SCALE["dof_vel"],
        np.asarray(last_action, np.float32)]).astype(np.float32)
    return np.clip(f, -CLIP_OBS, CLIP_OBS)


class HistoryBuffer:
    """5-frame sliding window; first push fills all slots (training-env reset behaviour)."""

    def __init__(self):
        self.q = deque(maxlen=NH)

    def push(self, frame):
        if not self.q:
            self.q.extend([frame] * NH)
        else:
            self.q.append(frame)
        return np.concatenate(self.q).astype(np.float32)  # [225]


def action_to_target(a, last_a):
    """Raw policy action -> joint position target (rad, Unitree order). last_a = previous raw action."""
    filt = FILTER_LAST * np.asarray(last_a, np.float32) + (1 - FILTER_LAST) * np.asarray(a, np.float32)
    scale = np.full(NA, ACTION_SCALE, np.float32)
    scale[HIP_IDX] *= HIP_SCALE_REDUCTION
    return DEFAULT_POS + scale * filt


class Np3oCpu:
    """Packs a float window into the board input buffer and decodes the output."""

    def __init__(self, model_dir):
        self.tin, self.tout = read_meta(model_dir)
        t = self.tin["obs_hist"]
        if t["dtype"] != "INT16":
            raise RuntimeError(f"unexpected obs_hist dtype {t['dtype']}")
        self.scale = float(t["dequant_scale"][0])
        self.pitch = int(t["Dim"]["pitch"][0])  # elements

    def prep(self, window):
        buf = np.zeros(self.pitch, np.int16)
        buf[:NP * NH] = quantize_int16(np.asarray(window, np.float32).reshape(-1), self.scale)
        return np.ascontiguousarray(buf).view(np.uint8)

    @staticmethod
    def post(out):
        return np.asarray(out, np.float32).reshape(-1)[:NA]
