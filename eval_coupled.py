"""Coupled Rollouts Evaluation Harness for gym_pusht/PushT-v0.

Evaluates two Flow-Matching policies across:
  1. Exact analytical Independent baseline: Var_ind = Var(X_A) + Var(X_B)
  2. Scene-Paired (CRN baseline): shared env_seed, independent policy noise z_t
  3. Fully Coupled (ours): shared env_seed AND shared policy noise z_t
  4. Optional z=0 deterministic control: tests marginal bias vs. true stochastic policy

Logs raw geometric `coverage` (unclipped), binary `is_success` (coverage > 0.95),
bootstrap 95% CIs on variance speedups, and contact vs. free-space per-chunk
divergence rates.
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
from scipy.stats import binomtest, ttest_rel
import torch

from policy import FlowMatchingPolicy, NormStats, load_checkpoint


def _angle_diff(a: float, b: float) -> float:
    return float((a - b + np.pi) % (2.0 * np.pi) - np.pi)


def state_distance(info_a: dict, info_b: dict) -> float:
    pa = np.asarray(info_a["pos_agent"], dtype=np.float64)
    pb = np.asarray(info_b["pos_agent"], dtype=np.float64)
    ba = np.asarray(info_a["block_pose"], dtype=np.float64)
    bb = np.asarray(info_b["block_pose"], dtype=np.float64)
    d_agent = np.linalg.norm(pa - pb)
    d_block_xy = np.linalg.norm(ba[:2] - bb[:2])
    d_block_ang = abs(_angle_diff(ba[2], bb[2])) * 50.0
    return float(np.sqrt(d_agent**2 + d_block_xy**2 + d_block_ang**2))


def rollout_batch(
    model: FlowMatchingPolicy,
    stats: NormStats,
    env_seeds: list[int],
    noise_bank: np.ndarray,
    action_horizon: int = 8,
    max_steps: int = 300,
    n_ode_steps: int = 10,
) -> list[dict]:
    """Run N PushT episodes with batched policy inference and explicit per-chunk noise."""
    N = len(env_seeds)
    obs_horizon = model.obs_horizon
    envs = [gym.make("gym_pusht/PushT-v0", obs_type="environment_state_agent_pos") for _ in range(N)]

    def pack_obs(o: dict) -> np.ndarray:
        raw = np.concatenate([o["environment_state"], o["agent_pos"]], axis=-1).astype(np.float32)
        return stats.norm_obs(raw)

    obs_bufs: list[deque[np.ndarray]] = []
    traj_infos: list[list[dict]] = []
    max_rewards = np.zeros(N, dtype=np.float64)
    max_coverages = np.zeros(N, dtype=np.float64)
    is_success = np.zeros(N, dtype=bool)
    done = np.zeros(N, dtype=bool)
    action_queues: list[deque[np.ndarray]] = [deque() for _ in range(N)]
    chunk_indices = np.zeros(N, dtype=np.int64)

    for i, (env, seed) in enumerate(zip(envs, env_seeds)):
        obs, info = env.reset(seed=int(seed))
        obs_bufs.append(deque([pack_obs(obs)] * obs_horizon, maxlen=obs_horizon))
        traj_infos.append(
            [
                {
                    "pos_agent": np.asarray(info["pos_agent"], dtype=np.float64).tolist(),
                    "block_pose": np.asarray(info["block_pose"], dtype=np.float64).tolist(),
                    "n_contacts": int(info["n_contacts"]),
                }
            ]
        )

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
            action = action_queues[i].popleft()
            obs, reward, terminated, truncated, info = envs[i].step(action)
            obs_bufs[i].append(pack_obs(obs))
            if float(reward) > max_rewards[i]:
                max_rewards[i] = float(reward)
            cov = float(info.get("coverage", 0.0))
            if cov > max_coverages[i]:
                max_coverages[i] = cov
            if bool(info.get("is_success", False)):
                is_success[i] = True
            traj_infos[i].append(
                {
                    "pos_agent": np.asarray(info["pos_agent"], dtype=np.float64).tolist(),
                    "block_pose": np.asarray(info["block_pose"], dtype=np.float64).tolist(),
                    "n_contacts": int(info["n_contacts"]),
                }
            )
            if terminated or truncated:
                done[i] = True

        if not any_active:
            break

    for env in envs:
        env.close()

    return [
        {
            "success": int(is_success[i]),
            "max_reward": float(max_rewards[i]),
            "max_coverage": float(max_coverages[i]),
            "steps": len(traj_infos[i]) - 1,
            "traj": traj_infos[i],
        }
        for i in range(N)
    ]


def summarize_paired(y_a: np.ndarray, y_b: np.ndarray, c_a: np.ndarray, c_b: np.ndarray) -> dict:
    """Summarize paired outcomes (binary y and continuous raw coverage c)."""
    p_a = float(np.mean(y_a))
    p_b = float(np.mean(y_b))
    delta = p_a - p_b
    n10 = int(np.sum((y_a == 1) & (y_b == 0)))
    n01 = int(np.sum((y_a == 0) & (y_b == 1)))
    discordant = n10 + n01
    D = float(discordant / len(y_a))

    diff_y = y_a.astype(np.float64) - y_b.astype(np.float64)
    var_y_pop = float(np.var(diff_y, ddof=0))
    var_y_identity = float(D - delta**2)
    assert abs(var_y_pop - var_y_identity) < 1e-12, f"Variance identity mismatch: {var_y_pop} vs {var_y_identity}"
    var_y_unbiased = float(np.var(diff_y, ddof=1))

    diff_c = c_a - c_b
    var_c_unbiased = float(np.var(diff_c, ddof=1))
    corr_c = float(np.corrcoef(c_a, c_b)[0, 1]) if np.std(c_a) > 0 and np.std(c_b) > 0 else 0.0
    mcnemar_p = float(binomtest(min(n10, n01), discordant, 0.5).pvalue) if discordant > 0 else 1.0

    return {
        "n_pairs": int(len(y_a)),
        "p_a": p_a,
        "p_b": p_b,
        "delta": delta,
        "n10": n10,
        "n01": n01,
        "discordance_D": D,
        "var_y_pop": var_y_pop,
        "var_y_unbiased": var_y_unbiased,
        "mean_cov_a": float(np.mean(c_a)),
        "mean_cov_b": float(np.mean(c_b)),
        "var_cov_a": float(np.var(c_a, ddof=1)),
        "var_cov_b": float(np.var(c_b, ddof=1)),
        "var_cov_diff": var_c_unbiased,
        "corr_cov": corr_c,
        "mcnemar_p": mcnemar_p,
    }


def summarize_independent_exact(y_a: np.ndarray, y_b: np.ndarray, c_a: np.ndarray, c_b: np.ndarray) -> dict:
    """Exact minimum-variance independent baseline: Var_ind(X_A - X_B) = Var(X_A) + Var(X_B)."""
    p_a = float(np.mean(y_a))
    p_b = float(np.mean(y_b))
    D_ind = float(p_a * (1.0 - p_b) + p_b * (1.0 - p_a))
    var_y_ind = float(np.var(y_a.astype(np.float64), ddof=1) + np.var(y_b.astype(np.float64), ddof=1))
    # Cross-check Bernoulli formula against ddof=1 variance sum
    N = len(y_a)
    var_y_bern = (N / (N - 1.0)) * (p_a * (1.0 - p_a) + p_b * (1.0 - p_b))
    assert abs(var_y_ind - var_y_bern) < 1e-12, f"Bernoulli ind variance mismatch: {var_y_ind} vs {var_y_bern}"

    var_c_a = float(np.var(c_a, ddof=1))
    var_c_b = float(np.var(c_b, ddof=1))
    return {
        "n_pairs": int(N),
        "p_a": p_a,
        "p_b": p_b,
        "delta": p_a - p_b,
        "discordance_D": D_ind,
        "var_y_unbiased": var_y_ind,
        "mean_cov_a": float(np.mean(c_a)),
        "mean_cov_b": float(np.mean(c_b)),
        "var_cov_a": var_c_a,
        "var_cov_b": var_c_b,
        "var_cov_diff": var_c_a + var_c_b,
    }


def bootstrap_speedup_ci(
    x_a: np.ndarray,
    x_b_base: np.ndarray,
    x_b_coup: np.ndarray,
    mode: str = "paired",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Bootstrap 95% CI for variance speedup Var_base / Var_coupled."""
    rng = np.random.default_rng(seed)
    N = len(x_a)
    if mode == "independent":
        point = float((np.var(x_a, ddof=1) + np.var(x_b_base, ddof=1)) / max(np.var(x_a - x_b_coup, ddof=1), 1e-12))
    else:
        point = float(np.var(x_a - x_b_base, ddof=1) / max(np.var(x_a - x_b_coup, ddof=1), 1e-12))

    ratios = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, N, size=N)
        v_coup = np.var(x_a[idx] - x_b_coup[idx], ddof=1)
        if mode == "independent":
            idx2 = rng.integers(0, N, size=N)
            v_base = np.var(x_a[idx], ddof=1) + np.var(x_b_base[idx2], ddof=1)
        else:
            v_base = np.var(x_a[idx] - x_b_base[idx], ddof=1)
        ratios[b] = v_base / max(v_coup, 1e-12)

    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return {"point": point, "ci95_lo": float(lo), "ci95_hi": float(hi)}


def compute_separation_and_contacts(
    trajs_a: list[list[dict]], trajs_b: list[list[dict]], max_len: int = 301
):
    N = len(trajs_a)
    dists = np.full((N, max_len), np.nan, dtype=np.float64)
    contacts = np.zeros((N, max_len), dtype=np.int32)
    first_contacts: list[int | None] = []
    for i, (ta, tb) in enumerate(zip(trajs_a, trajs_b)):
        L = min(len(ta), len(tb), max_len)
        fc = None
        for t in range(L):
            dists[i, t] = state_distance(ta[t], tb[t])
            c = max(ta[t]["n_contacts"], tb[t]["n_contacts"])
            contacts[i, t] = c
            if fc is None and c > 0:
                fc = t
        first_contacts.append(fc)
    return dists, contacts, first_contacts


def estimate_coupling_dynamics(
    dists: np.ndarray,
    contacts: np.ndarray,
    delta_thresh: float = 50.0,
    action_horizon: int = 8,
) -> dict:
    """Estimate empirical T_couple and per-chunk log-expansion conditioned on contact.

    Starts at t >= action_horizon (skipping the t=0..8 linear ramp-up from d(0)=0).
    """
    N, T = dists.shape
    t_couples = []
    lam_free: list[float] = []
    lam_contact: list[float] = []

    for i in range(N):
        d = dists[i]
        valid = np.where(~np.isnan(d))[0]
        if len(valid) < action_horizon + 2:
            continue
        last_t = int(valid[-1])
        crossed = np.where(d >= delta_thresh)[0]
        t_couples.append(int(crossed[0]) if len(crossed) > 0 else last_t)

        # Per-chunk log-expansion rate for t >= action_horizon (avoids d(0)=0 ramp artifact)
        for t in range(action_horizon, last_t - action_horizon + 1, action_horizon):
            d0, d1 = d[t], d[t + action_horizon]
            if d0 >= 0.5 and d0 < delta_thresh and d1 > 0.0:
                rate = float(np.log(d1 / d0) / action_horizon)
                has_contact = bool(np.any(contacts[i, t : t + action_horizon + 1] > 0))
                if has_contact:
                    lam_contact.append(rate)
                else:
                    lam_free.append(rate)

    return {
        "delta_thresh": float(delta_thresh),
        "median_T_couple": float(np.median(t_couples)) if t_couples else float("nan"),
        "mean_T_couple": float(np.mean(t_couples)) if t_couples else float("nan"),
        "frac_uncrossed": float(np.mean([tc >= T - 2 for tc in t_couples])) if t_couples else float("nan"),
        "n_free_chunks": len(lam_free),
        "n_contact_chunks": len(lam_contact),
        "mean_lambda_free": float(np.mean(lam_free)) if lam_free else float("nan"),
        "median_lambda_free": float(np.median(lam_free)) if lam_free else float("nan"),
        "mean_lambda_contact": float(np.mean(lam_contact)) if lam_contact else float("nan"),
        "median_lambda_contact": float(np.median(lam_contact)) if lam_contact else float("nan"),
    }


def run_comparison(
    ckpt_a: str,
    ckpt_b: str,
    n_pairs: int = 100,
    base_seed: int = 10000,
    max_steps: int = 300,
    n_ode_steps: int = 10,
    out_prefix: str = "results/kill_test",
    check_zero_z: bool = True,
):
    model_a, stats_a, _ = load_checkpoint(ckpt_a, device="cpu")
    model_b, stats_b, _ = load_checkpoint(ckpt_b, device="cpu")

    action_horizon = 8
    max_chunks = (max_steps + action_horizon - 1) // action_horizon + 2
    paired_seeds = [base_seed + i for i in range(n_pairs)]

    noise_a = np.random.default_rng(base_seed + 100000).standard_normal(
        (n_pairs, max_chunks, model_a.pred_horizon, model_a.act_dim)
    ).astype(np.float32)
    noise_b_scene = np.random.default_rng(base_seed + 300000).standard_normal(
        (n_pairs, max_chunks, model_b.pred_horizon, model_b.act_dim)
    ).astype(np.float32)
    noise_zero = np.zeros((n_pairs, max_chunks, model_a.pred_horizon, model_a.act_dim), dtype=np.float32)

    t0 = time.time()
    print(f"Running Policy A ({n_pairs} episodes)...", flush=True)
    res_a = rollout_batch(model_a, stats_a, paired_seeds, noise_a, action_horizon, max_steps, n_ode_steps)
    print(f"Running Policy B — Fully Coupled ({n_pairs} episodes)...", flush=True)
    res_b_coupled = rollout_batch(model_b, stats_b, paired_seeds, noise_a, action_horizon, max_steps, n_ode_steps)
    print(f"Running Policy B — Scene-Paired ({n_pairs} episodes)...", flush=True)
    res_b_scene = rollout_batch(model_b, stats_b, paired_seeds, noise_b_scene, action_horizon, max_steps, n_ode_steps)

    zero_z_summary = None
    if check_zero_z:
        print(f"Running z=0 Deterministic Control ({n_pairs} episodes x 2)...", flush=True)
        res_a_z0 = rollout_batch(model_a, stats_a, paired_seeds, noise_zero, action_horizon, max_steps, n_ode_steps)
        res_b_z0 = rollout_batch(model_b, stats_b, paired_seeds, noise_zero, action_horizon, max_steps, n_ode_steps)
        c_a_stoch = np.array([r["max_coverage"] for r in res_a])
        c_b_stoch = np.array([r["max_coverage"] for r in res_b_coupled])
        c_a_z0 = np.array([r["max_coverage"] for r in res_a_z0])
        c_b_z0 = np.array([r["max_coverage"] for r in res_b_z0])
        y_a_z0 = np.array([r["success"] for r in res_a_z0])
        y_b_z0 = np.array([r["success"] for r in res_b_z0])
        zero_z_summary = {
            "mean_cov_a_stoch": float(np.mean(c_a_stoch)),
            "mean_cov_a_z0": float(np.mean(c_a_z0)),
            "bias_cov_a": float(np.mean(c_a_z0) - np.mean(c_a_stoch)),
            "pval_a_z0_vs_stoch": float(ttest_rel(c_a_z0, c_a_stoch).pvalue),
            "mean_cov_b_stoch": float(np.mean(c_b_stoch)),
            "mean_cov_b_z0": float(np.mean(c_b_z0)),
            "bias_cov_b": float(np.mean(c_b_z0) - np.mean(c_b_stoch)),
            "pval_b_z0_vs_stoch": float(ttest_rel(c_b_z0, c_b_stoch).pvalue),
            "p_success_a_z0": float(np.mean(y_a_z0)),
            "p_success_b_z0": float(np.mean(y_b_z0)),
            "var_cov_diff_z0": float(np.var(c_a_z0 - c_b_z0, ddof=1)),
            "corr_cov_z0": float(np.corrcoef(c_a_z0, c_b_z0)[0, 1]),
        }

    elapsed = time.time() - t0
    print(f"Completed in {elapsed:.1f}s", flush=True)

    y_a = np.array([r["success"] for r in res_a])
    c_a = np.array([r["max_coverage"] for r in res_a])

    y_b_scene = np.array([r["success"] for r in res_b_scene])
    c_b_scene = np.array([r["max_coverage"] for r in res_b_scene])

    y_b_coup = np.array([r["success"] for r in res_b_coupled])
    c_b_coup = np.array([r["max_coverage"] for r in res_b_coupled])

    # Exact minimum-variance Independent baseline using the same marginal samples
    s_ind = summarize_independent_exact(y_a, y_b_scene, c_a, c_b_scene)
    s_scene = summarize_paired(y_a, y_b_scene, c_a, c_b_scene)
    s_coup = summarize_paired(y_a, y_b_coup, c_a, c_b_coup)

    # Bootstrap 95% CIs on variance speedups (raw coverage)
    sp_cov_vs_ind = bootstrap_speedup_ci(c_a, c_b_scene, c_b_coup, mode="independent")
    sp_cov_vs_scene = bootstrap_speedup_ci(c_a, c_b_scene, c_b_coup, mode="paired")

    # Multi-threshold binary analysis on RAW coverage (0.80, 0.85, 0.90, 0.95)
    thresh_summary = {}
    for thr in (0.80, 0.85, 0.90, 0.95):
        ya_t = (c_a >= thr).astype(int)
        yb_sc_t = (c_b_scene >= thr).astype(int)
        yb_cp_t = (c_b_coup >= thr).astype(int)
        si = summarize_independent_exact(ya_t, yb_sc_t, c_a, c_b_scene)
        ss = summarize_paired(ya_t, yb_sc_t, c_a, c_b_scene)
        sc = summarize_paired(ya_t, yb_cp_t, c_a, c_b_coup)
        ci_scene = bootstrap_speedup_ci(ya_t.astype(float), yb_sc_t.astype(float), yb_cp_t.astype(float), mode="paired")
        ci_ind = bootstrap_speedup_ci(ya_t.astype(float), yb_sc_t.astype(float), yb_cp_t.astype(float), mode="independent")
        thresh_summary[f"{thr:.2f}"] = {
            "p_a": sc["p_a"],
            "p_b": sc["p_b"],
            "D_ind": si["discordance_D"],
            "D_scene": ss["discordance_D"],
            "D_coupled": sc["discordance_D"],
            "speedup_vs_ind": ci_ind,
            "speedup_vs_scene": ci_scene,
        }

    # Trajectory separation & contact-conditioned Lyapunov growth
    dist_scene, cont_scene, fc_scene = compute_separation_and_contacts(
        [r["traj"] for r in res_a], [r["traj"] for r in res_b_scene], max_len=max_steps + 1
    )
    dist_coup, cont_coup, fc_coup = compute_separation_and_contacts(
        [r["traj"] for r in res_a], [r["traj"] for r in res_b_coupled], max_len=max_steps + 1
    )
    dyn_scene = estimate_coupling_dynamics(dist_scene, cont_scene, delta_thresh=50.0, action_horizon=action_horizon)
    dyn_coup = estimate_coupling_dynamics(dist_coup, cont_coup, delta_thresh=50.0, action_horizon=action_horizon)

    valid_fc = [fc for fc in fc_coup if fc is not None]
    med_fc = float(np.median(valid_fc)) if valid_fc else float("nan")

    # Initial action gap eps_0
    envs_init = [gym.make("gym_pusht/PushT-v0", obs_type="environment_state_agent_pos") for _ in range(min(n_pairs, 50))]
    obs_a_list, obs_b_list = [], []
    for i, env in enumerate(envs_init):
        o, _ = env.reset(seed=int(paired_seeds[i]))
        raw = np.concatenate([o["environment_state"], o["agent_pos"]], axis=-1).astype(np.float32)
        obs_a_list.append(np.concatenate([stats_a.norm_obs(raw)] * model_a.obs_horizon, axis=-1))
        obs_b_list.append(np.concatenate([stats_b.norm_obs(raw)] * model_b.obs_horizon, axis=-1))
        env.close()
    z0_t = torch.from_numpy(noise_a[: len(envs_init), 0])
    act_a0 = stats_a.unnorm_act(model_a.sample_chunk(torch.from_numpy(np.stack(obs_a_list)), z=z0_t, n_steps=n_ode_steps).numpy())
    act_b0 = stats_b.unnorm_act(model_b.sample_chunk(torch.from_numpy(np.stack(obs_b_list)), z=z0_t, n_steps=n_ode_steps).numpy())
    eps0_coupled = float(np.median(np.linalg.norm(act_a0[:, :action_horizon] - act_b0[:, :action_horizon], axis=-1)))
    z0_ind_t = torch.from_numpy(noise_b_scene[: len(envs_init), 0])
    act_b0_ind = stats_b.unnorm_act(model_b.sample_chunk(torch.from_numpy(np.stack(obs_b_list)), z=z0_ind_t, n_steps=n_ode_steps).numpy())
    eps0_ind = float(np.median(np.linalg.norm(act_a0[:, :action_horizon] - act_b0_ind[:, :action_horizon], axis=-1)))

    summary = {
        "ckpt_a": str(ckpt_a),
        "ckpt_b": str(ckpt_b),
        "n_pairs": n_pairs,
        "elapsed_sec": elapsed,
        "eps0_action_gap_coupled": eps0_coupled,
        "eps0_action_gap_indep_z": eps0_ind,
        "independent_exact": s_ind,
        "scene_paired": s_scene,
        "fully_coupled": s_coup,
        "speedup_cov_vs_ind": sp_cov_vs_ind,
        "speedup_cov_vs_scene": sp_cov_vs_scene,
        "raw_coverage_thresholds": thresh_summary,
        "dynamics_scene": dyn_scene,
        "dynamics_coupled": dyn_coup,
        "median_first_contact_step": med_fc,
        "zero_z_control": zero_z_summary,
    }

    out_path = Path(out_prefix)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{out_prefix}.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== VERIFIED EVALUATION RESULTS ===")
    print(f"Pair: {Path(ckpt_a).name}  vs  {Path(ckpt_b).name}  (N={n_pairs})")
    print(f"eps0: coupled={eps0_coupled:.2f} px | indep_z={eps0_ind:.2f} px ({eps0_ind / max(eps0_coupled, 1e-6):.1f}x tighter)")
    print(f"T_couple (delta=50px): coupled={dyn_coup['median_T_couple']:.1f} vs scene={dyn_scene['median_T_couple']:.1f} steps")
    print(
        f"Per-chunk lambda (t>=8, coupled): free-space={dyn_coup['median_lambda_free']:.4f} (n={dyn_coup['n_free_chunks']}) | "
        f"contact={dyn_coup['median_lambda_contact']:.4f} (n={dyn_coup['n_contact_chunks']})"
    )
    print(f"Independent (exact) | Var(dCov)={s_ind['var_cov_diff']:.4f}")
    print(f"Scene-Paired        | Var(dCov)={s_scene['var_cov_diff']:.4f} | corr(Cov)={s_scene['corr_cov']:.3f}")
    print(f"Fully Coupled       | Var(dCov)={s_coup['var_cov_diff']:.4f} | corr(Cov)={s_coup['corr_cov']:.3f}")
    print(
        f"Coverage Speedup: {sp_cov_vs_ind['point']:.2f}x [{sp_cov_vs_ind['ci95_lo']:.2f}, {sp_cov_vs_ind['ci95_hi']:.2f}] vs Indep | "
        f"{sp_cov_vs_scene['point']:.2f}x [{sp_cov_vs_scene['ci95_lo']:.2f}, {sp_cov_vs_scene['ci95_hi']:.2f}] vs Scene-Paired"
    )
    for thr_k, tv in thresh_summary.items():
        cs = tv["speedup_vs_scene"]
        print(
            f"  Raw Cov>={thr_k} (pA={tv['p_a']:.2f}, pB={tv['p_b']:.2f}) | D: ind={tv['D_ind']:.2f} scene={tv['D_scene']:.2f} coup={tv['D_coupled']:.2f} | "
            f"speedup vs scene={cs['point']:.2f}x [{cs['ci95_lo']:.2f}, {cs['ci95_hi']:.2f}]"
        )
    if zero_z_summary is not None:
        z = zero_z_summary
        print("\n--- z=0 Deterministic Control (Marginal Bias Check) ---")
        print(f"Policy A: stoch Cov={z['mean_cov_a_stoch']:.4f} vs z=0 Cov={z['mean_cov_a_z0']:.4f} (bias={z['bias_cov_a']:+.4f}, p={z['pval_a_z0_vs_stoch']:.4f})")
        print(f"Policy B: stoch Cov={z['mean_cov_b_stoch']:.4f} vs z=0 Cov={z['mean_cov_b_z0']:.4f} (bias={z['bias_cov_b']:+.4f}, p={z['pval_b_z0_vs_stoch']:.4f})")
        print(f"z=0 Var(dCov)={z['var_cov_diff_z0']:.4f} | corr(Cov)={z['corr_cov_z0']:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-a", required=True)
    parser.add_argument("--ckpt-b", required=True)
    parser.add_argument("--n-pairs", type=int, default=100)
    parser.add_argument("--base-seed", type=int, default=10000)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--n-ode-steps", type=int, default=10)
    parser.add_argument("--out-prefix", default="results/verified_eval")
    parser.add_argument("--no-zero-z", action="store_true")
    args = parser.parse_args()

    run_comparison(
        ckpt_a=args.ckpt_a,
        ckpt_b=args.ckpt_b,
        n_pairs=args.n_pairs,
        base_seed=args.base_seed,
        max_steps=args.max_steps,
        n_ode_steps=args.n_ode_steps,
        out_prefix=args.out_prefix,
        check_zero_z=not args.no_zero_z,
    )


if __name__ == "__main__":
    main()
