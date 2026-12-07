"""Policy network (SPEC Section 6.1). Inputs are normalized observations."""

from __future__ import annotations

import torch
from torch import nn

from scs.config import EnvConfig, TrainConfig
from scs.envs.friction_push import obs_dim, obs_layout


def mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for a, b in zip(sizes[:-2], sizes[1:-1], strict=True):
        layers += [nn.Linear(a, b), nn.GELU()]
    layers.append(nn.Linear(sizes[-2], sizes[-1]))
    return nn.Sequential(*layers)


def input_dim(env_cfg: EnvConfig, input_mode: str) -> int:
    return obs_dim(env_cfg) + (input_mode == "oracle_mu")


def policy_input(
    obs: torch.Tensor, mu: torch.Tensor, input_mode: str, env_cfg: EnvConfig
) -> torch.Tensor:
    """Apply the input variant to normalized state observations (and normalized true mu [B]).

    Zeroing a normalized field sets it to its training mean, which for an MLP is the same as
    dropping it.
    """
    if input_mode == "full":
        return obs
    if input_mode == "oracle_mu":
        return torch.cat([obs, mu.unsqueeze(-1)], dim=-1)
    field = {"no_probe": "probe_context", "no_color": "color_rgb"}[input_mode]
    out = obs.clone()
    out[:, obs_layout(env_cfg)[field]] = 0.0
    return out


class Policy(nn.Module):
    """obs -> MLP (GELU) -> Linear -> LayerNorm (no affine) = f(o) -> MLP -> chunk [K, 2]."""

    def __init__(self, in_dim: int, chunk_len: int, cfg: TrainConfig):
        super().__init__()
        self.chunk_len = chunk_len
        self.encoder = mlp([in_dim, *cfg.encoder_hidden, cfg.feat_dim])
        self.norm = nn.LayerNorm(cfg.feat_dim, elementwise_affine=False)
        self.head = mlp([cfg.feat_dim, *cfg.head_hidden, chunk_len * 2])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.norm(self.encoder(x))
        return f, self.head(f).view(-1, self.chunk_len, 2)
