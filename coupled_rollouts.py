"""Helper utilities for Coupled Rollouts evaluation of generative robot policies.

Provides:
  1. CoupledNoiseStream: Stateless deterministic per-(episode, chunk) Gaussian noise generator
     supporting both single-prior ODE policies (Flow Matching, DDIM) and full-path multi-step
     stochastic policies (DDPM).
  2. estimate_normalized_eps0: Offline zero-rollout diagnostic tilde_eps0 = eps_0 / eps_indep
     on cached initial observations to estimate whether closed-loop coupling will remain active.
  3. empirical_bernstein_sequential_test: Anytime-valid predictable plug-in Empirical-Bernstein
     test (Waudby-Smith & Ramdas, 2024) on bounded paired differences X_A - X_B in [-1, 1].
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np


class CoupledNoiseStream:
    """Deterministic per-chunk Gaussian noise stream keyed by (stream_seed, chunk_idx).

    Pass the same `stream_seed` to candidate policies A and B (alongside matched initial
    scene states `s_0`) for Fully Coupled evaluation; pass distinct `stream_seed` values
    for Scene-Paired Common Random Numbers (CRN).
    """

    def __init__(self, stream_seed: int):
        if stream_seed < 0:
            raise ValueError("stream_seed must be non-negative.")
        self.stream_seed = int(stream_seed)

    def sample_chunk_noise(self, chunk_idx: int, batch_size: int, sample_shape: tuple[int, ...]) -> np.ndarray:
        """Draw float32 standard normal tensor of shape `(batch_size, *sample_shape)`.

        For ODE Flow Matching / DDIM, `sample_shape = (pred_horizon, act_dim)`.
        For S-step Stochastic DDPM, `sample_shape = (S, pred_horizon, act_dim)` so the entire
        reverse denoising path is coupled across candidate policies.
        """
        rng = np.random.default_rng([self.stream_seed, int(chunk_idx)])
        return rng.standard_normal((batch_size, *sample_shape)).astype(np.float32)


def estimate_normalized_eps0(
    sampler_a: Callable[[np.ndarray, np.ndarray], np.ndarray],
    sampler_b: Callable[[np.ndarray, np.ndarray], np.ndarray],
    cached_init_obs: np.ndarray,
    noise_shape: tuple[int, ...],
    action_horizon: int | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """Compute zero-rollout normalized coupled action discrepancy `tilde_eps0 = eps_0 / eps_indep`.

    Args:
        sampler_a: Callable `(obs_batch, noise_batch) -> actions` returning `(B, H, d_a)`.
        sampler_b: Callable `(obs_batch, noise_batch) -> actions` returning `(B, H, d_a)`.
        cached_init_obs: Array of `B` initial observations `(B, obs_dim)`.
        noise_shape: Per-episode latent shape `(H_p, d_a)` for ODE or `(S, H_p, d_a)` for DDPM.
        action_horizon: Optional executed prefix length `H_e <= H_p`.
        seed: Base PRNG seed.

    Returns:
        Dictionary with `eps0_coupled`, `eps0_indep`, and `tilde_eps0` (`eps0_coupled / eps0_indep`).
        In our 2D PushT and 3D AdroitHandDoor suites, `tilde_eps0 <= 0.25` was the observed
        regime where closed-loop variance speedups exceeded ~2x over Scene-Paired CRN.
    """
    B = len(cached_init_obs)
    z_a = CoupledNoiseStream(seed + 1000).sample_chunk_noise(0, B, noise_shape)
    z_b_ind = CoupledNoiseStream(seed + 2000).sample_chunk_noise(0, B, noise_shape)

    act_a = np.asarray(sampler_a(cached_init_obs, z_a), dtype=np.float64)
    act_b_coup = np.asarray(sampler_b(cached_init_obs, z_a), dtype=np.float64)
    act_b_ind = np.asarray(sampler_b(cached_init_obs, z_b_ind), dtype=np.float64)

    if action_horizon is not None:
        act_a = act_a[:, :action_horizon]
        act_b_coup = act_b_coup[:, :action_horizon]
        act_b_ind = act_b_ind[:, :action_horizon]

    eps_coup = float(np.median(np.linalg.norm(act_a - act_b_coup, axis=-1)))
    eps_ind = float(np.median(np.linalg.norm(act_a - act_b_ind, axis=-1)))
    return {
        "eps0_coupled": eps_coup,
        "eps0_indep": eps_ind,
        "tilde_eps0": eps_coup / max(eps_ind, 1e-12),
    }


def empirical_bernstein_sequential_test(paired_diffs: np.ndarray, alpha: float = 0.05) -> dict[str, float | int | bool]:
    """Two-sided predictable plug-in Empirical-Bernstein test (Waudby-Smith & Ramdas, 2024).

    Tests `H_0: E[X_A - X_B] = 0` sequentially for bounded paired differences `paired_diffs` in `[-1, 1]`.
    """
    x = np.clip(np.asarray(paired_diffs, dtype=np.float64).ravel(), -1.0, 1.0)
    n = len(x)
    if n == 0:
        raise ValueError("paired_diffs must be non-empty.")
    z = 0.5 * (x + 1.0)
    t_grid = np.arange(1, n + 1, dtype=np.float64)
    csum = np.cumsum(z)
    hat_mu_prev = np.concatenate([[0.5], (0.5 + csum[:-1]) / (1.0 + t_grid[:-1])])
    v_t = (z - hat_mu_prev) ** 2
    v_cum_prev = np.concatenate([[0.25], 0.25 + np.cumsum(v_t)[:-1]])
    lam = np.minimum(0.75, np.sqrt(2.0 * math.log(2.0 / alpha) / (v_cum_prev * np.log(t_grid + 1.0))))
    psi_e = -np.log(1.0 - lam) - lam
    log_wealth_pos = np.cumsum(lam * (z - 0.5) - v_t * psi_e)
    log_wealth_neg = np.cumsum(lam * (0.5 - z) - v_t * psi_e)
    threshold = math.log(2.0 / alpha)
    crossed = np.maximum(log_wealth_pos, log_wealth_neg) >= threshold
    stopped = bool(np.any(crossed))
    stop_trial = int(np.argmax(crossed) + 1) if stopped else n
    return {
        "stopped": stopped,
        "stop_trial": stop_trial,
        "mean_diff": float(x.mean()),
        "ci95_halfwidth": float(1.959964 * np.std(x, ddof=1) / math.sqrt(n)) if n > 1 else float("nan"),
    }
