"""NP3O Go2 locomotion policy demo with PyBSNN.

Usage (on board): python3 pybsnn_demo.py [model_dir] [windows.txt] [output.jpg]
Defaults: ../../model/<chip>/np3o-go2-policy-<chip> (auto-detected: a1000 or c1200),
../../test_data/sample_windows.txt (one 225-float window per line = 5 frames x 45 recorded from a
closed-loop Go2 rollout), pybsnn_result.jpg.
CPU: float window -> int16 grid (scale from .meta); action -> joint target (see np3o_common.py).
Prints the first window's raw action and joint target, the median inference time, and plots the 12 action curves.
"""
import os
import sys
import time

import cv2
import numpy as np
from pybsnn import BSNNLite

from np3o_common import NA, NP, Np3oCpu, action_to_target


def detect_chip():
    """自动检测板端芯片型号（a1000 或 c1200）。"""
    for path in ("/proc/device-tree/model", "/proc/device-tree/compatible", "/etc/os-release"):
        try:
            with open(path, "rb") as f:
                text = f.read().decode("utf-8", errors="ignore").lower()
            if "a1000" in text:
                return "a1000"
            if "c1200" in text:
                return "c1200"
        except OSError:
            pass
    return "c1200"


def draw(actions, title):
    h, w = 360, 960
    img = np.full((h, w, 3), 255, np.uint8)
    lo, hi = float(actions.min()) - 0.2, float(actions.max()) + 0.2
    rng = np.random.RandomState(3)
    for j in range(NA):
        col = tuple(int(c) for c in rng.randint(0, 200, 3))
        ys = h - 30 - (actions[:, j] - lo) / (hi - lo) * (h - 60)
        xs = np.linspace(10, w - 10, len(actions))
        cv2.polylines(img, [np.stack([xs, ys], 1).astype(np.int32).reshape(-1, 1, 2)], False, col, 1, cv2.LINE_AA)
    cv2.putText(img, title, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    td = os.path.join(here, "../../test_data")
    chip = detect_chip()
    model_dir = (
        sys.argv[1]
        if len(sys.argv) > 1
        else os.path.join(here, f"../../model/{chip}/np3o-go2-policy-{chip}")
    )
    win_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(td, "sample_windows.txt")
    out_path = sys.argv[3] if len(sys.argv) > 3 else os.path.join(here, "pybsnn_result.jpg")

    wins = np.loadtxt(win_path, dtype=np.float32, ndmin=2)
    assert wins.shape[1] == NP * 5, wins.shape
    cpu = Np3oCpu(model_dir)
    model = BSNNLite(model_dir)
    model.inference([cpu.prep(wins[0])])  # warm-up
    acts, t_inf = [], []
    for w in wins:
        x = cpu.prep(w)
        t0 = time.perf_counter()
        out = model.inference([x])
        t_inf.append((time.perf_counter() - t0) * 1e3)
        acts.append(cpu.post(out[0]))
    acts = np.stack(acts)
    np.set_printoptions(precision=4, suppress=True, linewidth=160)
    last_a = wins[0][(5 - 1) * NP + 33:(5 - 1) * NP + 45]  # previous action is stored in the newest frame
    print("window 0 raw action   :", acts[0])
    print("window 0 joint target :", action_to_target(acts[0], last_a), "(rad, order FR,FL,RR,RL x hip,thigh,calf)")
    print(f"{len(wins)} windows, python inference median {np.median(t_inf):.3f} ms")
    chip_label = "A1000" if "a1000" in model_dir.lower() else "C1200"
    cv2.imwrite(out_path, draw(acts, f"NP3O Go2 policy on {chip_label}: {len(wins)} windows x 12 raw actions"))
    print("result:", out_path)


if __name__ == "__main__":
    main()
