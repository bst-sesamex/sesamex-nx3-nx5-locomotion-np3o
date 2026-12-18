"""Build calibration / held-out sets from the closed-loop rollouts (rollout_mujoco.py).
usage: python prepare_data.py <calib_raw.npz> <eval_raw.npz> <out_dir>
 calib: every 30th window of the calib rollouts (seed 100), first 200  -> <out_dir>/calibration_npy/obs_hist/NNNN.npy [1,225]
 eval : every 6th window of the eval rollouts (seed 200), first 1000  -> <out_dir>/eval_set.npz (obs [N,225], act = float actor output)
The two rollout sets use different RNG seeds (different episodes), so calibration and evaluation are disjoint."""
import os, sys
import numpy as np
c, e, out = np.load(sys.argv[1]), np.load(sys.argv[2]), sys.argv[3]
d = os.path.join(out, "calibration_npy", "obs_hist"); os.makedirs(d, exist_ok=True)
for k, i in enumerate(np.arange(0, len(c["obs"]), 30)[:200]):
    np.save(os.path.join(d, f"{k:04d}.npy"), c["obs"][i][None].astype(np.float32))
ei = np.arange(0, len(e["obs"]), 6)[:1000]
np.savez(os.path.join(out, "eval_set.npz"), obs=e["obs"][ei], act=e["act"][ei])
print("calib 200, eval", len(ei))
