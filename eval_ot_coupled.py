"""Day-3 Kill Test: Action-Space Optimal-Transport (OT) Coupling.

Tests whether empirical W2^2 (Hungarian assignment) coupling over K candidate
action chunks recovers variance reduction on independently trained policies
(Cross-seed: s0_ep120 vs s1_ep120) where naive shared-z coupling breaks down.

Exact marginal unbiasedness proof (for any K >= 1):
  Given i.i.d. chunks {a_A^(1..K)} ~ pi_A(.|o_A) and {a_B^(1..K)} ~ pi_B(.|o_B),
  let pi* be any bijection minimizing sum_i ||a_A^(i) - a_B^(pi(i))||^2.
  For u ~ Uniform({1..K}) independent of the samples,
    P(a_B^(pi*(u)) in E) = E[ (1/K) sum_u 1[a_B^(pi*(u)) in E] ]
                         = E[ (1/K) sum_j 1[a_B^(j) in E] ] = P(a_B^(1) in E).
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
from scipy.optimize import linear_sum_assignment
import torch

from eval_coupled import (
    bootstrap_speedup_ci,
    compute_separation_and_contacts,
    estimate_coupling_dynamics,
    rollout_batch,
    summarize_independent_exact,
    summarize_paired,
)
from policy import FlowMatchingPolicy, NormStats, load_checkpoint


def ot_match_pair(chunks_a: np.ndarray, chunks_b: np.ndarray, action_horizon: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact K x K linear assignment coupling on executed action chunks.

    Args:
        chunks_a: (K, pred_horizon, act_dim)
        chunks_b: (K, pred_horizon, act_dim)
    Returns:
        (chosen_a, chosen_b, matched_l2_dist)
    """
    K = chunks_a.shape[0]
    ea = chunks_a[:, :action_horizon, :].reshape(K, -1)  # (K, H*2)
    eb = chunks_b[:, :action_horizon, :].reshape(K, -1)  # (K, H*2)
    # Pairwise squared L2 cost matrix
    diff = ea[:, None, :] - eb[None, :, :]
    cost = np.sum(diff * diff, axis=-1)  # (K, K)
    row_ind, col_ind = linear_sum_assignment(cost)
    u = int(rng.integers(0, K))
    i_sel = int(row_ind[u])
    j_sel = int(col_ind[u])
    # Mean per-step L2 distance in pixels over action_horizon
    step_dist = float(np.mean(np.linalg.norm(chunks_a[i_sel, :action_horizon] - chunks_b[j_sel, :action_horizon], axis=-1)))
    return chunks_a[i_sel], chunks_b[j_sel], step_dist


def rollout_ot_coupled(
    model_a: FlowMatchingPolicy,
    stats_a: NormStats,
    model_b: FlowMatchingPolicy,
    stats_b: NormStats,
    env_seeds: list[int],
    K: int = 8,
    action_horizon: int = 8,
    max_steps: int = 300,
    n_ode_steps: int = 10,
    rng_seed: int = 77777,
) -> tuple[list[dict], list[dict], float]:
    """Run N synchronized pairs with Action-Space OT Coupling at every chunk step."""
    N = len(env_seeds)
    obs_horizon = model_a.obs_horizon
    rng = np.random.default_rng(rng_seed)

    envs_a = [gym.make("gym_pusht/PushT-v0", obs_type="environment_state_agent_pos") for _ in range(N)]
    envs_b = [gym.make("gym_pusht/PushT-v0", obs_type="environment_state_agent_pos") for _ in range(N)]

    def pack_obs(o: dict, stats: NormStats) -> np.ndarray:
        raw = np.concatenate([o["environment_state"], o["agent_pos"]], axis=-1).astype(np.float32)
        return stats.norm_obs(raw)

    obs_bufs_a, obs_bufs_b = [], []
    trajs_a, trajs_b = [], []
    max_cov_a = np.zeros(N, dtype=np.float64)
    max_cov_b = np.zeros(N, dtype=np.float64)
    succ_a = np.zeros(N, dtype=bool)
    succ_b = np.zeros(N, dtype=bool)
    done_a = np.zeros(N, dtype=bool)
    done_b = np.zeros(N, dtype=bool)
    q_a: list[deque[np.ndarray]] = [deque() for _ in range(N)]
    q_b: list[deque[np.ndarray]] = [deque() for _ in range(N)]

    for i, seed in enumerate(env_seeds):
        oa, ia = envs_a[i].reset(seed=int(seed))
        ob, ib = envs_b[i].reset(seed=int(seed))
        obs_bufs_a.append(deque([pack_obs(oa, stats_a)] * obs_horizon, maxlen=obs_horizon))
        obs_bufs_b.append(deque([pack_obs(ob, stats_b)] * obs_horizon, maxlen=obs_horizon))
        trajs_a.append([{
            "pos_agent": np.asarray(ia["pos_agent"], dtype=np.float64).tolist(),
            "block_pose": np.asarray(ia["block_pose"], dtype=np.float64).tolist(),
            "n_contacts": int(ia["n_contacts"]),
        }])
        trajs_b.append([{
            "pos_agent": np.asarray(ib["pos_agent"], dtype=np.float64).tolist(),
            "block_pose": np.asarray(ib["block_pose"], dtype=np.float64).tolist(),
            "n_contacts": int(ib["n_contacts"]),
        }])

    eps0_dists: list[float] = []

    for step in range(max_steps):
        # Identify episodes needing a new chunk
        both_plan = [i for i in range(N) if (not done_a[i]) and (not done_b[i]) and (not q_a[i]) and (not q_b[i])]
        only_a_plan = [i for i in range(N) if (not done_a[i]) and done_b[i] and (not q_a[i])]
        only_b_plan = [i for i in range(N) if done_a[i] and (not done_b[i]) and (not q_b[i])]

        if both_plan:
            B = len(both_plan)
            obs_a_b = np.stack([np.concatenate(list(obs_bufs_a[i]), axis=-1) for i in both_plan], axis=0)
            obs_b_b = np.stack([np.concatenate(list(obs_bufs_b[i]), axis=-1) for i in both_plan], axis=0)
            # Repeat each obs K times for batched K-sample generation
            obs_a_rep = np.repeat(obs_a_b, K, axis=0)
            obs_b_rep = np.repeat(obs_b_b, K, axis=0)
            z_a = rng.standard_normal((B * K, model_a.pred_horizon, model_a.act_dim)).astype(np.float32)
            z_b = rng.standard_normal((B * K, model_b.pred_horizon, model_b.act_dim)).astype(np.float32)

            act_a_norm = model_a.sample_chunk(torch.from_numpy(obs_a_rep), z=torch.from_numpy(z_a), n_steps=n_ode_steps).numpy()
            act_b_norm = model_b.sample_chunk(torch.from_numpy(obs_b_rep), z=torch.from_numpy(z_b), n_steps=n_ode_steps).numpy()
            act_a = np.clip(stats_a.unnorm_act(act_a_norm), 0.0, 512.0).reshape(B, K, model_a.pred_horizon, model_a.act_dim)
            act_b = np.clip(stats_b.unnorm_act(act_b_norm), 0.0, 512.0).reshape(B, K, model_b.pred_horizon, model_b.act_dim)

            for b_idx, ep_idx in enumerate(both_plan):
                ca, cb, d_step = ot_match_pair(act_a[b_idx], act_b[b_idx], action_horizon, rng)
                if step == 0:
                    eps0_dists.append(d_step)
                for k in range(action_horizon):
                    q_a[ep_idx].append(ca[k])
                    q_b[ep_idx].append(cb[k])

        if only_a_plan:
            B = len(only_a_plan)
            obs_a_b = np.stack([np.concatenate(list(obs_bufs_a[i]), axis=-1) for i in only_a_plan], axis=0)
            z_a = rng.standard_normal((B, model_a.pred_horizon, model_a.act_dim)).astype(np.float32)
            act_a = np.clip(stats_a.unnorm_act(
                model_a.sample_chunk(torch.from_numpy(obs_a_b), z=torch.from_numpy(z_a), n_steps=n_ode_steps).numpy()
            ), 0.0, 512.0)
            for b_idx, ep_idx in enumerate(only_a_plan):
                for k in range(action_horizon):
                    q_a[ep_idx].append(act_a[b_idx, k])

        if only_b_plan:
            B = len(only_b_plan)
            obs_b_b = np.stack([np.concatenate(list(obs_bufs_b[i]), axis=-1) for i in only_b_plan], axis=0)
            z_b = rng.standard_normal((B, model_b.pred_horizon, model_b.act_dim)).astype(np.float32)
            act_b = np.clip(stats_b.unnorm_act(
                model_b.sample_chunk(torch.from_numpy(obs_b_b), z=torch.from_numpy(z_b), n_steps=n_ode_steps).numpy()
            ), 0.0, 512.0)
            for b_idx, ep_idx in enumerate(only_b_plan):
                for k in range(action_horizon):
                    q_b[ep_idx].append(act_b[b_idx, k])

        any_active = False
        for i in range(N):
            if not done_a[i]:
                any_active = True
                oa, _, term_a, trunc_a, ia = envs_a[i].step(q_a[i].popleft())
                obs_bufs_a[i].append(pack_obs(oa, stats_a))
                cov_a = float(ia.get("coverage", 0.0))
                if cov_a > max_cov_a[i]:
                    max_cov_a[i] = cov_a
                if bool(ia.get("is_success", False)):
                    succ_a[i] = True
                trajs_a[i].append({
                    "pos_agent": np.asarray(ia["pos_agent"], dtype=np.float64).tolist(),
                    "block_pose": np.asarray(ia["block_pose"], dtype=np.float64).tolist(),
                    "n_contacts": int(ia["n_contacts"]),
                })
                if term_a or trunc_a:
                    done_a[i] = True

            if not done_b[i]:
                any_active = True
                ob, _, term_b, trunc_b, ib = envs_b[i].step(q_b[i].popleft())
                obs_bufs_b[i].append(pack_obs(ob, stats_b))
                cov_b = float(ib.get("coverage", 0.0))
                if cov_b > max_cov_b[i]:
                    max_cov_b[i] = cov_b
                if bool(ib.get("is_success", False)):
                    succ_b[i] = True
                trajs_b[i].append({
                    "pos_agent": np.asarray(ib["pos_agent"], dtype=np.float64).tolist(),
                    "block_pose": np.asarray(ib["block_pose"], dtype=np.float64).tolist(),
                    "n_contacts": int(ib["n_contacts"]),
                })
                if term_b or trunc_b:
                    done_b[i] = True

        if not any_active:
            break

    for env in envs_a + envs_b:
        env.close()

    res_a = [{"success": int(succ_a[i]), "max_coverage": float(max_cov_a[i]), "traj": trajs_a[i]} for i in range(N)]
    res_b = [{"success": int(succ_b[i]), "max_coverage": float(max_cov_b[i]), "traj": trajs_b[i]} for i in range(N)]
    return res_a, res_b, float(np.median(eps0_dists))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-a", required=True)
    parser.add_argument("--ckpt-b", required=True)
    parser.add_argument("--n-pairs", type=int, default=100)
    parser.add_argument("--K", type=int, default=8)
    parser.add_argument("--base-seed", type=int, default=10000)
    parser.add_argument("--out-prefix", default="results/ot_cross_seed")
    args = parser.parse_args()

    model_a, stats_a, _ = load_checkpoint(args.ckpt_a, device="cpu")
    model_b, stats_b, _ = load_checkpoint(args.ckpt_b, device="cpu")
    action_horizon = 8
    max_steps = 300
    max_chunks = (max_steps + action_horizon - 1) // action_horizon + 2
    paired_seeds = [args.base_seed + i for i in range(args.n_pairs)]

    noise_a = np.random.default_rng(args.base_seed + 100000).standard_normal(
        (args.n_pairs, max_chunks, model_a.pred_horizon, model_a.act_dim)
    ).astype(np.float32)
    noise_b_scene = np.random.default_rng(args.base_seed + 300000).standard_normal(
        (args.n_pairs, max_chunks, model_b.pred_horizon, model_b.act_dim)
    ).astype(np.float32)

    t0 = time.time()
    print(f"Running Scene-Paired & Shared-z baselines (N={args.n_pairs})...", flush=True)
    res_a = rollout_batch(model_a, stats_a, paired_seeds, noise_a, action_horizon, max_steps)
    res_b_shared = rollout_batch(model_b, stats_b, paired_seeds, noise_a, action_horizon, max_steps)
    res_b_scene = rollout_batch(model_b, stats_b, paired_seeds, noise_b_scene, action_horizon, max_steps)

    print(f"Running Action-Space OT Coupling (K={args.K}, N={args.n_pairs})...", flush=True)
    res_a_ot, res_b_ot, eps0_ot = rollout_ot_coupled(
        model_a, stats_a, model_b, stats_b, paired_seeds, K=args.K, action_horizon=action_horizon, max_steps=max_steps
    )
    elapsed = time.time() - t0
    print(f"Completed all regimes in {elapsed:.1f}s", flush=True)

    y_a = np.array([r["success"] for r in res_a])
    c_a = np.array([r["max_coverage"] for r in res_a])
    y_b_sc = np.array([r["success"] for r in res_b_scene])
    c_b_sc = np.array([r["max_coverage"] for r in res_b_scene])
    y_b_sh = np.array([r["success"] for r in res_b_shared])
    c_b_sh = np.array([r["max_coverage"] for r in res_b_shared])

    y_a_ot = np.array([r["success"] for r in res_a_ot])
    c_a_ot = np.array([r["max_coverage"] for r in res_a_ot])
    y_b_ot = np.array([r["success"] for r in res_b_ot])
    c_b_ot = np.array([r["max_coverage"] for r in res_b_ot])

    s_ind = summarize_independent_exact(y_a, y_b_sc, c_a, c_b_sc)
    s_scene = summarize_paired(y_a, y_b_sc, c_a, c_b_sc)
    s_shared = summarize_paired(y_a, y_b_sh, c_a, c_b_sh)
    s_ot = summarize_paired(y_a_ot, y_b_ot, c_a_ot, c_b_ot)

    # Bootstrap 95% CIs (OT vs Scene-Paired, and OT vs Exact Independent)
    rng_b = np.random.default_rng(42)
    diff_scene = c_a - c_b_sc
    diff_shared = c_a - c_b_sh
    diff_ot = c_a_ot - c_b_ot
    N = len(diff_ot)
    sp_ot_vs_scene_pt = float(np.var(diff_scene, ddof=1) / max(np.var(diff_ot, ddof=1), 1e-12))
    sp_ot_vs_ind_pt = float(s_ind["var_cov_diff"] / max(np.var(diff_ot, ddof=1), 1e-12))
    sp_sh_vs_scene_pt = float(np.var(diff_scene, ddof=1) / max(np.var(diff_shared, ddof=1), 1e-12))
    ratios_sc, ratios_ind = [], []
    for _ in range(2000):
        idx = rng_b.integers(0, N, size=N)
        v_ot = max(np.var(diff_ot[idx], ddof=1), 1e-12)
        ratios_sc.append(np.var(diff_scene[idx], ddof=1) / v_ot)
        idx2 = rng_b.integers(0, N, size=N)
        ratios_ind.append((np.var(c_a[idx], ddof=1) + np.var(c_b_sc[idx2], ddof=1)) / v_ot)
    ci_sc = [float(np.percentile(ratios_sc, 2.5)), float(np.percentile(ratios_sc, 97.5))]
    ci_ind = [float(np.percentile(ratios_ind, 2.5)), float(np.percentile(ratios_ind, 97.5))]

    # Dynamics & separation curves
    dist_sc, cont_sc, _ = compute_separation_and_contacts([r["traj"] for r in res_a], [r["traj"] for r in res_b_scene])
    dist_sh, cont_sh, _ = compute_separation_and_contacts([r["traj"] for r in res_a], [r["traj"] for r in res_b_shared])
    dist_ot, cont_ot, fc_ot = compute_separation_and_contacts([r["traj"] for r in res_a_ot], [r["traj"] for r in res_b_ot])
    dyn_sc = estimate_coupling_dynamics(dist_sc, cont_sc, delta_thresh=50.0)
    dyn_sh = estimate_coupling_dynamics(dist_sh, cont_sh, delta_thresh=50.0)
    dyn_ot = estimate_coupling_dynamics(dist_ot, cont_ot, delta_thresh=50.0)

    summary = {
        "ckpt_a": args.ckpt_a,
        "ckpt_b": args.ckpt_b,
        "n_pairs": args.n_pairs,
        "K": args.K,
        "elapsed_sec": elapsed,
        "eps0_ot_px": eps0_ot,
        "independent_exact": s_ind,
        "scene_paired": s_scene,
        "shared_z": s_shared,
        "ot_coupled": s_ot,
        "speedup_shared_vs_scene": sp_sh_vs_scene_pt,
        "speedup_ot_vs_scene": {"point": sp_ot_vs_scene_pt, "ci95_lo": ci_sc[0], "ci95_hi": ci_sc[1]},
        "speedup_ot_vs_ind": {"point": sp_ot_vs_ind_pt, "ci95_lo": ci_ind[0], "ci95_hi": ci_ind[1]},
        "dynamics_scene": dyn_sc,
        "dynamics_shared_z": dyn_sh,
        "dynamics_ot": dyn_ot,
    }

    out_path = Path(args.out_prefix)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{args.out_prefix}.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== DAY-3 OT COUPLING KILL TEST (CROSS-SEED) ===")
    print(f"Pair: {Path(args.ckpt_a).name} vs {Path(args.ckpt_b).name} (N={args.n_pairs}, K={args.K})")
    print(f"OT initial action gap eps0: {eps0_ot:.2f} px")
    print(f"T_couple (delta=50px): Scene={dyn_sc['median_T_couple']:.1f} | Shared-z={dyn_sh['median_T_couple']:.1f} | OT(K={args.K})={dyn_ot['median_T_couple']:.1f} steps")
    print(f"Marginal mean Cov (A, B): Baseline=({s_scene['mean_cov_a']:.4f}, {s_scene['mean_cov_b']:.4f}) | OT=({s_ot['mean_cov_a']:.4f}, {s_ot['mean_cov_b']:.4f})")
    print(f"Independent (exact) | Var(dCov)={s_ind['var_cov_diff']:.4f}")
    print(f"Scene-Paired        | Var(dCov)={s_scene['var_cov_diff']:.4f} | corr={s_scene['corr_cov']:.3f}")
    print(f"Shared-z (naive)    | Var(dCov)={s_shared['var_cov_diff']:.4f} | corr={s_shared['corr_cov']:.3f} | speedup vs scene={sp_sh_vs_scene_pt:.2f}x")
    print(f"OT-Coupled (K={args.K})    | Var(dCov)={s_ot['var_cov_diff']:.4f} | corr={s_ot['corr_cov']:.3f} | speedup vs scene={sp_ot_vs_scene_pt:.2f}x [{ci_sc[0]:.2f}, {ci_sc[1]:.2f}] | vs ind={sp_ot_vs_ind_pt:.2f}x [{ci_ind[0]:.2f}, {ci_ind[1]:.2f}]")

    # 2-panel comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    labels = ["Indep\n(exact)", "Scene-Paired\n(CRN)", "Shared-z\n(naive)", f"OT-Coupled\n(K={args.K})"]
    vars_cov = [s_ind["var_cov_diff"], s_scene["var_cov_diff"], s_shared["var_cov_diff"], s_ot["var_cov_diff"]]
    colors = ["#8C8C8C", "#DD8452", "#C44E52", "#55A868"]
    axes[0].bar(labels, vars_cov, color=colors)
    axes[0].set_ylabel("Var(Cov_A - Cov_B)  (lower = better)")
    axes[0].set_title(f"Cross-Seed Variance Reduction (N={args.n_pairs})")
    axes[0].grid(axis="y", alpha=0.3)

    t_axis = np.arange(200)
    axes[1].plot(t_axis, np.nanmedian(dist_sc, axis=0)[:200], label=f"Scene-Paired (T={dyn_sc['median_T_couple']:.0f})", color="#DD8452", lw=2)
    axes[1].plot(t_axis, np.nanmedian(dist_sh, axis=0)[:200], label=f"Shared-z naive (T={dyn_sh['median_T_couple']:.0f})", color="#C44E52", lw=2)
    axes[1].plot(t_axis, np.nanmedian(dist_ot, axis=0)[:200], label=f"OT-Coupled K={args.K} (T={dyn_ot['median_T_couple']:.0f})", color="#55A868", lw=2.5)
    valid_fc = [fc for fc in fc_ot if fc is not None]
    if valid_fc:
        axes[1].axvline(float(np.median(valid_fc)), color="black", ls="--", lw=1.2, label=f"1st contact (t={np.median(valid_fc):.0f})")
    axes[1].set_xlabel("Episode Timestep t")
    axes[1].set_ylabel("Median State Separation ||s_A(t) - s_B(t)||")
    axes[1].set_title("Cross-Seed Closed-Loop Trajectory Divergence")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{args.out_prefix}.png", dpi=160)
    plt.close(fig)
    print(f"Saved plot: {args.out_prefix}.png", flush=True)


if __name__ == "__main__":
    main()
