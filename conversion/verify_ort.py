"""ORT (exported ONNX) vs the ORIGINAL repo MlpBarlowTwinsActor (PyTorch) on real closed-loop observation windows.
usage: python verify_ort.py <repo_dir> <ckpt> <model.onnx> <windows.npz>   (npz key 'obs' [N,225])"""
import sys, types
import numpy as np, torch, onnxruntime as ort

repo, ckpt, onnx_path, npz = sys.argv[1:5]
sys.modules["torchvision"] = types.ModuleType("torchvision")  # only depth_backbone imports it
sys.path.insert(0, repo)
from modules.actor_critic import MlpBarlowTwinsActor
ref = MlpBarlowTwinsActor(num_prop=45, num_hist=5, num_actions=12, actor_dims=[512, 256, 128],
                          mlp_encoder_dims=[128, 64], activation=torch.nn.ELU(), latent_dim=16,
                          obs_encoder_dims=[128, 64])
sd = torch.load(ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
p = "actor_teacher_backbone."
ref.load_state_dict({k[len(p):]: v for k, v in sd.items() if k.startswith(p)})
ref.eval()
X = np.load(npz)["obs"].astype(np.float32)
s = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
d = []
for w in X:
    fr = torch.from_numpy(w).reshape(5, 45)
    hist = torch.zeros(1, 10, 45)
    hist[0, 6:] = fr[:4]          # repo: hist_full = cat(hist[:,1:], obs)[:,5:] -> hist[6:10] + obs
    with torch.no_grad():
        a = ref(fr[4:5].clone(), hist).numpy()[0]
    b = s.run(None, {"obs_hist": w[None]})[0][0]
    d.append(np.abs(a - b))
d = np.array(d)
print(f"N={len(X)} max abs diff {d.max():.3e}, mean {d.mean():.3e}")
