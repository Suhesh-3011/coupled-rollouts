"""Lightweight 1D-CNN Conditional Flow-Matching Policy for low-dim PushT.

Exposes the initial Gaussian noise `z` explicitly at inference time so two
policies can be evaluated with coupled (shared) latent noise in closed loop.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


@dataclass
class NormStats:
    obs_min: np.ndarray
    obs_max: np.ndarray
    act_min: np.ndarray
    act_max: np.ndarray

    def norm_obs(self, obs: np.ndarray) -> np.ndarray:
        return 2.0 * (obs - self.obs_min) / (self.obs_max - self.obs_min + 1e-6) - 1.0

    def norm_act(self, act: np.ndarray) -> np.ndarray:
        return 2.0 * (act - self.act_min) / (self.act_max - self.act_min + 1e-6) - 1.0

    def unnorm_act(self, act_norm: np.ndarray) -> np.ndarray:
        return 0.5 * (act_norm + 1.0) * (self.act_max - self.act_min + 1e-6) + self.act_min

    def to_dict(self) -> dict:
        return {
            "obs_min": self.obs_min.tolist(),
            "obs_max": self.obs_max.tolist(),
            "act_min": self.act_min.tolist(),
            "act_max": self.act_max.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "NormStats":
        return cls(
            obs_min=np.asarray(d["obs_min"], dtype=np.float32),
            obs_max=np.asarray(d["obs_max"], dtype=np.float32),
            act_min=np.asarray(d["act_min"], dtype=np.float32),
            act_max=np.asarray(d["act_max"], dtype=np.float32),
        )


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
        )
        args = t[:, None] * freqs[None, :] * 100.0
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class FiLMResBlock1D(nn.Module):
    def __init__(self, channels: int, cond_dim: int, kernel_size: int = 3):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad)
        self.gn1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad)
        self.gn2 = nn.GroupNorm(8, channels)
        self.film = nn.Linear(cond_dim, 2 * channels)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        scale, shift = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + scale[:, :, None]) + shift[:, :, None]
        h = self.act(self.gn2(self.conv2(h)))
        return x + h


class FlowMatchingPolicy(nn.Module):
    """Conditional Flow-Matching velocity network v_theta(x_t, t, obs)."""

    def __init__(
        self,
        obs_dim: int = 18,
        act_dim: int = 2,
        obs_horizon: int = 2,
        pred_horizon: int = 16,
        hidden_dim: int = 128,
        n_blocks: int = 4,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon

        time_dim = 64
        cond_dim = hidden_dim
        self.time_emb = nn.Sequential(
            SinusoidalTimeEmb(time_dim),
            nn.Linear(time_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.obs_enc = nn.Sequential(
            nn.Linear(obs_dim * obs_horizon, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )
        self.in_proj = nn.Conv1d(act_dim, hidden_dim, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList(
            [FiLMResBlock1D(hidden_dim, cond_dim) for _ in range(n_blocks)]
        )
        self.out_proj = nn.Sequential(
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, act_dim, kernel_size=3, padding=1),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, obs_flat: torch.Tensor) -> torch.Tensor:
        """Predict velocity field v(x_t, t | obs).

        Args:
            x_t: (B, pred_horizon, act_dim)
            t: (B,) in [0, 1]
            obs_flat: (B, obs_horizon * obs_dim)
        """
        cond = self.time_emb(t) + self.obs_enc(obs_flat)
        h = self.in_proj(x_t.transpose(1, 2))
        for blk in self.blocks:
            h = blk(h, cond)
        return self.out_proj(h).transpose(1, 2)

    @torch.no_grad()
    def sample_chunk(
        self,
        obs_flat: torch.Tensor,
        z: Optional[torch.Tensor] = None,
        n_steps: int = 10,
    ) -> torch.Tensor:
        """Integrate dx/dt = v_theta(x, t | obs) from t=0 to t=1 via midpoint ODE.

        Args:
            obs_flat: (B, obs_horizon * obs_dim)
            z: optional initial Gaussian noise (B, pred_horizon, act_dim).
               Passing the same z to two policies couples their action generation.
            n_steps: number of ODE integration steps.
        """
        B = obs_flat.shape[0]
        device = obs_flat.device
        if z is None:
            x = torch.randn(B, self.pred_horizon, self.act_dim, device=device)
        else:
            x = z.to(device=device, dtype=obs_flat.dtype).clone()

        dt = 1.0 / n_steps
        for i in range(n_steps):
            t0 = torch.full((B,), i * dt, device=device, dtype=obs_flat.dtype)
            v0 = self.forward(x, t0, obs_flat)
            t_mid = torch.full((B,), (i + 0.5) * dt, device=device, dtype=obs_flat.dtype)
            v_mid = self.forward(x + 0.5 * dt * v0, t_mid, obs_flat)
            x = x + dt * v_mid
        return x


def load_checkpoint(path: str, device: str = "cpu") -> tuple[FlowMatchingPolicy, NormStats, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = FlowMatchingPolicy(
        obs_dim=cfg["obs_dim"],
        act_dim=cfg["act_dim"],
        obs_horizon=cfg["obs_horizon"],
        pred_horizon=cfg["pred_horizon"],
        hidden_dim=cfg["hidden_dim"],
        n_blocks=cfg["n_blocks"],
    ).to(device)
    model.load_state_dict(ckpt["ema_state_dict"])
    model.eval()
    stats = NormStats.from_dict(ckpt["norm_stats"])
    return model, stats, cfg
