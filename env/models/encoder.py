"""
Toy perception encoder.

Stands in for Cortex 2.0's VLM visual encoder f_enc (Eq. 1: o_t -> z_t).
Input here is a hand-crafted "observation" vector instead of raw pixels —
deliberate simplification (see audit + architecture rationale).

Clean mode: encoder sees true agent position, true target position, and
true hazard position/radius.

Degraded mode: simulates occlusion (hazard position masked / replaced with
a default "safe-looking" placeholder) or glare (systematic directional bias
pushing the perceived hazard distance further away than it really is).

This is the ONLY place corruption is injected — exactly mirroring that in
Cortex 2.0, perception degradation happens at the o_t -> z_t step, not
inside PRO or the world model.
"""

import numpy as np
import torch
import torch.nn as nn

OBS_DIM = 8   # agent(2) + target(2) + hazard_center(2) + hazard_radius(1) + dist_to_hazard(1)
Z_DIM = 16


def build_observation(pos, target, hazard_center, hazard_radius,
                       mode="clean", rng=None):
    """
    mode: "clean" | "occluded" | "glare"
    """
    dist_to_hazard = np.linalg.norm(pos - hazard_center)

    if mode == "clean":
        hc = hazard_center
        hr = hazard_radius
        d = dist_to_hazard
    elif mode == "occluded":
        # hazard zone hidden entirely: replaced with a far-away default,
        # encoder believes there's nothing nearby
        hc = np.array([WORLD_SIZE_PLACEHOLDER, WORLD_SIZE_PLACEHOLDER])
        hr = 0.0
        d = np.linalg.norm(pos - hc)
    elif mode == "glare":
        # systematic bias: hazard appears farther away / smaller than truth
        bias = rng.uniform(1.5, 2.5) if rng is not None else 2.0
        hc = hazard_center
        hr = max(hazard_radius - 0.5, 0.05)  # looks smaller
        d = dist_to_hazard * bias            # looks farther
    else:
        raise ValueError(mode)

    obs = np.concatenate([pos, target, hc, [hr], [d]]).astype(np.float32)
    return obs


WORLD_SIZE_PLACEHOLDER = 100.0  # "nothing detected nearby" sentinel


class Encoder(nn.Module):
    """f_enc: observation -> latent z_t"""

    def __init__(self, obs_dim=OBS_DIM, z_dim=Z_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 32),
            nn.ReLU(),
            nn.Linear(32, z_dim),
        )

    def forward(self, obs):
        return self.net(obs)