"""Hardware-Realistic Partial Coupling Test on PushT.

Simulates imperfect physical scene resets (as on a real robot) by adding
Gaussian jitter sigma_pos in {0, 2, 5, 10, 20} px (and sigma_theta = sigma_pos/50 rad)
to Policy B's initial state, while still sharing the policy noise z_t.

Compares at each reset-noise level:
  - Noisy Scene-Paired (noisy reset, independent z_t)
  - Partial Coupling   (noisy reset, shared z_t)
against Exact Independent baseline, with bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import gymnasium as gym
import gym_pusht  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from eval_coupled import (
    bootstrap_speedup_ci,
    compute_separation_and_contacts,
    estimate_coupling_dynamics,
    summarize_independent_exact,
    summarize_paired,
)
from policy import FlowMatchingPolicy, NormStats, load_checkpoint


def sample_base_states(n_pairs: int, base_seed: int) -> np.ndarray:
    """Draw N exact PushT initial states [ax, ay, bx, by, angle]."""
    states = np.zeros((n_pairs, 5), dtype=np.float64)
    for i in range(n_pairs):
        rng = np.random.default_rng(base_seed + i)
        states[i] = [
            rng.integers(50, 450),
            rng.integers(50, 450),
            rng.integers(100, 400),
            rng.integers(100, 400),
            rng.uniform(-np.pi, np.pi),
        ]
    return states


def perturb_states(base_states: np.ndarray, sigma_px: float, rng_seed: int) -> np.ndarray:
    if sigma_px <= 0.0:
        return base_states.copy()
    rng = np.random.default_rng(rng_seed)
    out = base_states.copy()
    out[:, :4] += rng.normal(0.0, sigma_px, size=(len(base_states), 4))
    out[:, :2] = np.clip(out[:, :2], 50.0, 450.0)
    out[:, 2:4] = np.clip(out[:, 2:4], 100.0, 400.0)
    out[:, 4] += rng.normal(0.0, sigma_px / 50.0, size=len(base_states))
    return out


def rollout_from_states(
    model: FlowMatchingPolicy,
    stats: NormStats,
    init_states: np.ndarray,
    noise_bank: np.ndarray,
    action_horizon: int = 8,
    max_steps: int = 300,
    n_ode_steps: int = 10,
) -> list[dict]:
    N = len(init_states)
    obs_horizon = model.obs_horizon
    envs = [gym.make("gym_pusht/PushT-v0", obs_type="environment_state_agent_pos") for _ in range(N)]

    def pack_obs(o: dict) -> np.ndarray:
        raw = np.concatenate([o["environment_state"], o["agent_pos"]], axis=-1).astype(np.float32)
        return stats.norm_obs(raw)

    obs_bufs, traj_infos = [], []
    max_cov = np.zeros(N, dtype=np.float64)
    is_success = np.zeros(N, dtype=bool)
    done = np.zeros(N, dtype=bool)
    action_queues = [deque() for _ in range(N)]
    chunk_indices = np.zeros(N, dtype=np.int64)

    for i, env in enumerate(envs):
        obs, info = env.reset(options={"reset_to_state": init_states[i]})
        obs_bufs.append(deque([pack_obs(obs)] * obs_horizon, maxlen=obs_horizon))
        traj_infos.append([{
            "pos_agent": np.asarray(info["pos_agent"], dtype=np.float64).tolist(),
            "block_pose": np.asarray(info["block_pose"], dtype=np.float64).tolist(),
            "n_contacts": int(info["n_contacts"]),
        }])

    for step in range(max_steps):
        need_plan = [i for i in range(N) if (not done[i]) and (not action_queues[i])]
        if need_plan:
            obs_batch = np.stack([np.concatenate(list(obs_bufs[i]), axis=-1) for i in need_plan], axis=0)
            z_batch = np.stack([noise_bank[i, chunk_indices[i]] for i in need_plan], axis=0)
            act_norm = model.sample_chunk(
                torch.from_numpy(obs_batch), z=torch.from_numpy(z_batch), n_steps=n_ode_steps
            ).numpy()
            act_chunks = np.clip(stats.unnorm_act(act_norm), 0.0, 512.0)
            for b_idx, ep_idx in enumerate(need_plan):
                chunk_indices[ep_idx] += 1
                for k in range(action_horizon):
                    action_queues[ep_idx].append(act_chunks[b_idx, k])

        any_active = False
        for i in range(N):
            if done[i]:
                continue
            any_active = True
            obs, _, terminated, truncated, info = envs[i].step(action_queues[i].popleft())
            obs_bufs[i].append(pack_obs(obs))
            cov = float(info.get("coverage", 0.0))
            if cov > max_cov[i]:
                max_cov[i] = cov
            if bool(info.get("is_success", False)):
                is_success[i] = True
            traj_infos[i].append({
                "pos_agent": np.asarray(info["pos_agent"], dtype=np.float64).tolist(),
                "block_pose": np.asarray(info["block_pose"], dtype=np.float64).tolist(),
                "n_contacts": int(info["n_contacts"]),
            })
            if terminated or truncated:
                done[i] = True

        if not any_active:
            break

    for env in envs:
        env.close()

    return [
        {"success": int(is_success[i]), "max_coverage": float(max_cov[i]), "traj": traj_infos[i]}
        for i in range(N)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-a", required=True)
    parser.add_argument("--ckpt-b", required=True)
    parser.add_argument("--n-pairs", type=int, default=100)
    parser.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 2.0, 5.0, 10.0, 20.0])
    parser.add_argument("--base-seed", type=int, default=20000)
    parser.add_argument("--out-prefix", default="results/partial_coupling")
    args = parser.parse_args()

    model_a, stats_a, _ = load_checkpoint(args.ckpt_a, device="cpu")
    model_b, stats_b, _ = load_checkpoint(args.ckpt_b, device="cpu")
    action_horizon = 8
    max_steps = 300
    max_chunks = (max_steps + action_horizon - 1) // action_horizon + 2

    base_states = sample_base_states(args.n_pairs, args.base_seed)
    noise_a = np.random.default_rng(args.base_seed + 100000).standard_normal(
        (args.n_pairs, max_chunks, model_a.pred_horizon, model_a.act_dim)
    ).astype(np.float32)
    noise_b_ind = np.random.default_rng(args.base_seed + 300000).standard_normal(
        (args.n_pairs, max_chunks, model_b.pred_horizon, model_b.act_dim)
    ).astype(np.float32)

    t0 = time.time()
    print(f"Running Policy A on {args.n_pairs} base states...", flush=True)
    res_a = rollout_from_states(model_a, stats_a, base_states, noise_a, action_horizon, max_steps)
    y_a = np.array([r["success"] for r in res_a])
    c_a = np.array([r["max_coverage"] for r in res_a])

    results_by_sigma = {}
    for sigma in args.sigmas:
        print(f"\n--- Reset jitter sigma = {sigma:.1f} px ---", flush=True)
        b_states = perturb_states(base_states, sigma, rng_seed=args.base_seed + int(sigma * 1000) + 7)
        res_b_coup = rollout_from_states(model_b, stats_b, b_states, noise_a, action_horizon, max_steps)
        res_b_scene = rollout_from_states(model_b, stats_b, b_states, noise_b_ind, action_horizon, max_steps)

        y_bc = np.array([r["success"] for r in res_b_coup])
        c_bc = np.array([r["max_coverage"] for r in res_b_coup])
        y_bs = np.array([r["success"] for r in res_b_scene])
        c_bs = np.array([r["max_coverage"] for r in res_b_scene])

        s_ind = summarize_independent_exact(y_a, y_bs, c_a, c_bs)
        s_scene = summarize_paired(y_a, y_bs, c_a, c_bs)
        s_coup = summarize_paired(y_a, y_bc, c_a, c_bc)

        sp_vs_ind = bootstrap_speedup_ci(c_a, c_bs, c_bc, mode="independent")
        sp_vs_scene = bootstrap_speedup_ci(c_a, c_bs, c_bc, mode="paired")
        sp_scene_vs_ind = bootstrap_speedup_ci(c_a, c_bs, c_bs, mode="independent")

        dist_c, cont_c, _ = compute_separation_and_contacts([r["traj"] for r in res_a], [r["traj"] for r in res_b_coup])
        dyn_c = estimate_coupling_dynamics(dist_c, cont_c, delta_thresh=50.0)

        results_by_sigma[f"{sigma:.1f}"] = {
            "sigma_px": sigma,
            "var_ind": s_ind["var_cov_diff"],
            "var_scene": s_scene["var_cov_diff"],
            "var_coupled": s_coup["var_cov_diff"],
            "corr_scene": s_scene["corr_cov"],
            "corr_coupled": s_coup["corr_cov"],
            "speedup_coupled_vs_ind": sp_vs_ind,
            "speedup_coupled_vs_scene": sp_vs_scene,
            "speedup_scene_vs_ind": sp_scene_vs_ind,
            "median_T_couple": dyn_c["median_T_couple"],
        }
        print(
            f"sigma={sigma:4.1f}px | T_couple={dyn_c['median_T_couple']:5.1f} | "
            f"Var: ind={s_ind['var_cov_diff']:.4f}, scene={s_scene['var_cov_diff']:.4f}, coup={s_coup['var_cov_diff']:.4f} | "
            f"Speedup vs Ind={sp_vs_ind['point']:.2f}x [{sp_vs_ind['ci95_lo']:.2f},{sp_vs_ind['ci95_hi']:.2f}] | "
            f"vs Scene={sp_vs_scene['point']:.2f}x [{sp_vs_scene['ci95_lo']:.2f},{sp_vs_scene['ci95_hi']:.2f}]",
            flush=True,
        )

    elapsed = time.time() - t0
    print(f"\nCompleted partial coupling sweep in {elapsed:.1f}s", flush=True)

    out_path = Path(args.out_prefix)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{args.out_prefix}.json", "w") as f:
        json.dump(results_by_sigma, f, indent=2)

    # Plot hardware-realism survival curve
    sigmas = [v["sigma_px"] for v in results_by_sigma.values()]
    sp_c = [v["speedup_coupled_vs_ind"]["point"] for v in results_by_sigma.values()]
    lo_c = [v["speedup_coupled_vs_ind"]["ci95_lo"] for v in results_by_sigma.values()]
    hi_c = [v["speedup_coupled_vs_ind"]["ci95_hi"] for v in results_by_sigma.values()]
    sp_s = [v["speedup_scene_vs_ind"]["point"] for v in results_by_sigma.values()]
    t_c = [v["median_T_couple"] for v in results_by_sigma.values()]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(sigmas, sp_c, "-o", color="#4C72B0", lw=2, label="Partial Coupling (Noisy Reset + Shared z)")
    axes[0].fill_between(sigmas, lo_c, hi_c, color="#4C72B0", alpha=0.2, label="95% Bootstrap CI")
    axes[0].plot(sigmas, sp_s, "--s", color="#DD8452", lw=2, label="Noisy Scene-Paired (Indep z)")
    axes[0].axhline(1.0, color="black", ls=":", lw=1.2)
    axes[0].set_xlabel("Physical Reset Jitter sigma (px)  [5 px ≈ 5 mm on 50 cm table]")
    axes[0].set_ylabel("Variance Speedup vs. Exact Independent")
    axes[0].set_title("Hardware Realism: Speedup Survival Under Reset Noise")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].plot(sigmas, t_c, "-o", color="#55A868", lw=2)
    axes[1].set_xlabel("Physical Reset Jitter sigma (px)")
    axes[1].set_ylabel("Median Coupling Horizon T_couple (steps)")
    axes[1].set_title("Coupling Horizon Decay Under Imperfect Resets")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{args.out_prefix}.png", dpi=160)
    plt.close(fig)
    print(f"Saved plot: {args.out_prefix}.png", flush=True)


if __name__ == "__main__":
    main()
