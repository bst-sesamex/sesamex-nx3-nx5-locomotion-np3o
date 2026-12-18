"""Export the NP3O Go2 actor to ONNX and check it against the ORIGINAL repo class.
usage: python export_onnx.py <repo_dir> <ckpt> <out.onnx>"""
import sys, types
import numpy as np, torch, onnx, onnxruntime as ort
from np3o_net import load

repo, ckpt, out = sys.argv[1:4]
m = load(ckpt)
x = torch.randn(1, 225)
torch.onnx.export(m, x, out, opset_version=17, input_names=["obs_hist"], output_names=["action"],
                  do_constant_folding=True, dynamo=False)
onnx.checker.check_model(onnx.load(out))

# original repo class (torchvision stub: only depth_backbone needs it)
sys.modules["torchvision"] = types.ModuleType("torchvision")
sys.path.insert(0, repo)
try:
    from modules.actor_critic import MlpBarlowTwinsActor
    ref = MlpBarlowTwinsActor(num_prop=45, num_hist=5, num_actions=12, actor_dims=[512, 256, 128],
                              mlp_encoder_dims=[128, 64], activation=torch.nn.ELU(), latent_dim=16,
                              obs_encoder_dims=[128, 64])
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
    p = "actor_teacher_backbone."
    ref.load_state_dict({k[len(p):]: v for k, v in sd.items() if k.startswith(p)}); ref.eval()
    sess = ort.InferenceSession(out)
    md = mo = 0
    for _ in range(50):
        f = torch.randn(1, 10, 45)  # 10 history frames as the repo feeds
        cur = torch.randn(1, 45)
        with torch.no_grad():
            a = ref(cur, f)
        # repo: hist_full = cat(hist[:,1:], obs)[:,5:] -> frames f[6..9] + cur
        inp = torch.cat([f[:, 6:], cur.unsqueeze(1)], 1).reshape(1, 225)
        b = sess.run(None, {"obs_hist": inp.numpy()})[0]
        md = max(md, float(np.abs(a.numpy() - b).max()))
    print("ORT vs original repo class, 50 random: max abs diff", md)
except Exception as e:
    print("repo-class compare failed:", repr(e))
