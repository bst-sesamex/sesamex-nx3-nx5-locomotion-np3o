"""Deployable inference graph of LocomotionWithNP3O (Go2, ActorCriticBarlowTwins.actor_teacher_backbone).

Input  obs_hist [1,225] = 5 consecutive proprio frames (oldest..newest) x 45, raw (env-scaled) values.
Output action   [1,12]  = raw policy action (Unitree joint order FR,FL,RR,RL).

Same math as MlpBarlowTwinsActor.forward (eval mode): per-frame EmpiricalNormalization,
mlp_encoder over the 5 frames, latent_layer/vel_layer heads, actor MLP over
[vel(3), z(16), normalised current frame(45)].
"""
import torch
import torch.nn as nn

NP, NH = 45, 5


class Np3oActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(1, NP * NH))
        self.register_buffer("std", torch.ones(1, NP * NH))
        self.mlp_encoder = nn.Sequential(
            nn.Linear(NP * NH, 128), nn.BatchNorm1d(128), nn.ELU(),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ELU())
        self.latent_layer = nn.Sequential(
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ELU(), nn.Linear(32, 16))
        self.vel_layer = nn.Linear(64, 3)
        self.actor = nn.Sequential(
            nn.Linear(64, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 12))

    def forward(self, obs_hist):
        x = (obs_hist - self.mean) / self.std  # mean/std tiled to [1,225]; std already includes eps 0.01
        h = self.mlp_encoder(x)
        z = self.latent_layer(h)
        vel = self.vel_layer(h)
        cur = x[:, (NH - 1) * NP:]
        return self.actor(torch.cat([vel, z, cur], dim=1))


def load(ckpt):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
    p = "actor_teacher_backbone."
    m = Np3oActor()
    new = {k[len(p):]: v for k, v in sd.items() if k.startswith(p)}
    new["mean"] = new.pop("obs_normalizer._mean")
    new["std"] = new.pop("obs_normalizer._std")
    new.pop("obs_normalizer._var")
    keep = {k: v for k, v in new.items() if k in m.state_dict()}
    keep["mean"] = keep["mean"].repeat(1, NH)
    keep["std"] = keep["std"].repeat(1, NH) + 0.01
    m.load_state_dict(keep)
    m.eval()
    # fold eval-mode BatchNorm into the preceding Linear (exact)
    from torch.nn.utils.fusion import fuse_linear_bn_eval
    for seq in (m.mlp_encoder, m.latent_layer):
        mods = list(seq)
        out = []
        i = 0
        while i < len(mods):
            if isinstance(mods[i], nn.Linear) and i + 1 < len(mods) and isinstance(mods[i + 1], nn.BatchNorm1d):
                out.append(fuse_linear_bn_eval(mods[i], mods[i + 1])); i += 2
            else:
                out.append(mods[i]); i += 1
        seq.__init__(*out)
    return m
