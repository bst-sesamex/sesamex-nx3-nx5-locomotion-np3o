"""Held-out evaluation of the NP3O Go2 policy: float ONNX vs the compiled C1200 package.

Data: eval_set.npz from conversion/prepare_data.py (obs [N,225] closed-loop observation windows from MuJoCo rollouts
with RNG seed 200; the calibration windows come from seed 100 rollouts, so the sets are disjoint).
There is no ground-truth action: the reference is the float actor (the RL policy itself), so the metrics are
board-vs-float action errors. Task-level metrics (walking success, velocity tracking) are NOT measured.

Sub-commands
  float   (host, onnxruntime)  float actions, and float actions with the input snapped to the int16 grid (isolates the
                               input quantisation)
  board   (board, pybsnn)      actions of the compiled C1200 package (same CPU pre/post as runtime/python)
  compare (any)                metrics from the saved .npy files -> results_heldout.json

  python3 eval_heldout.py float   --data eval_set.npz --onnx model.onnx --out OUT
  python3 eval_heldout.py board   --data eval_set.npz --model-dir ../model/c1200/np3o-go2-policy-c1200 --out OUT
  python3 eval_heldout.py compare --out OUT
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../runtime/python"))
from np3o_common import ACTION_SCALE, FILTER_LAST, HIP_IDX, quantize_int16  # noqa: E402


def cmd_float(a):
    import onnxruntime as ort
    X = np.load(a.data)["obs"].astype(np.float32)
    s = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    f, q = [], []
    for w in X:
        f.append(s.run(None, {"obs_hist": w[None]})[0][0])
        wq = (quantize_int16(w, a.scale).astype(np.float32) * a.scale)
        q.append(s.run(None, {"obs_hist": wq[None]})[0][0])
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "actions_float.npy"), np.stack(f))
    np.save(os.path.join(a.out, "actions_fq_input.npy"), np.stack(q))
    print("saved float / fq_input actions", np.stack(f).shape)


def cmd_board(a):
    from pybsnn import BSNNLite
    from np3o_common import Np3oCpu
    X = np.load(a.data)["obs"].astype(np.float32)
    cpu, model = Np3oCpu(a.model_dir), BSNNLite(a.model_dir)
    acts, t = [], []
    for w in X:
        x = cpu.prep(w)
        t0 = time.perf_counter()
        out = model.inference([x])
        t.append((time.perf_counter() - t0) * 1e3)
        acts.append(cpu.post(out[0]))
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "actions_board.npy"), np.stack(acts).astype(np.float32))
    print(f"saved board actions {np.stack(acts).shape}; python inference median {np.median(t[3:]):.3f} ms")


def metrics(ref, x):
    e = np.abs(ref - x)
    cos = (ref * x).sum(1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(x, axis=1) + 1e-12)
    # joint position target error in rad: target = default + scale * (0.2*last + 0.8*a); hips x0.5
    sc = np.full(12, ACTION_SCALE * (1 - FILTER_LAST), np.float32)
    sc[HIP_IDX] *= 0.5
    te = e * sc
    return {"mean_abs": float(e.mean()), "max_abs": float(e.max()), "p99_abs": float(np.percentile(e, 99)),
            "cos_mean": float(cos.mean()), "cos_min": float(cos.min()),
            "mean_abs_per_joint": [float(v) for v in e.mean(0)],
            "target_mean_abs_rad": float(te.mean()), "target_max_abs_rad": float(te.max()),
            "ref_abs_mean": float(np.abs(ref).mean()), "ref_abs_max": float(np.abs(ref).max()),
            "n": int(len(ref))}


def cmd_compare(a):
    f = np.load(os.path.join(a.out, "actions_float.npy"))
    res = {}
    for k in ("fq_input", "board"):
        p = os.path.join(a.out, f"actions_{k}.npy")
        if os.path.isfile(p):
            res[f"{k}_vs_float"] = metrics(f, np.load(p))
    if os.path.isfile(os.path.join(a.out, "actions_board.npy")) and os.path.isfile(os.path.join(a.out, "actions_fq_input.npy")):
        res["board_vs_fq_input"] = metrics(np.load(os.path.join(a.out, "actions_fq_input.npy")),
                                            np.load(os.path.join(a.out, "actions_board.npy")))
    with open(os.path.join(a.out, "results_heldout.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    for k, v in res.items():
        print(k, {m: round(x, 6) for m, x in v.items() if not isinstance(x, list)})


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("float"); a.add_argument("--data", required=True); a.add_argument("--onnx", required=True)
    a.add_argument("--out", required=True); a.add_argument("--scale", type=float, default=2.0 ** -12)
    b = sp.add_parser("board"); b.add_argument("--data", required=True); b.add_argument("--model-dir", required=True)
    b.add_argument("--out", required=True)
    c = sp.add_parser("compare"); c.add_argument("--out", required=True)
    args = p.parse_args()
    {"float": cmd_float, "board": cmd_board, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
