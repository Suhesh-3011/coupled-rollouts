"""Generate Phase-2 Colab/Kaggle GPU notebook: coupled_rollouts_ddpm_gpu.ipynb.

Evaluates Stochastic DDPM Diffusion Policy (S=50 squared-cosine denoising steps)
on PushT at N = 500 pairs across 4 regimes:
  1. Exact Independent
  2. Scene-Paired (CRN)
  3. Init-z_S Coupled Only (shared initial x_S, independent reverse Langevin noise)
  4. Full-Path DDPM Coupled (shared x_S AND shared reverse Langevin noise at all S steps)

Also saves raw per-episode arrays (per_episode_outcomes.npz), runs formal paired
permutation variance tests, and runs an independent-stream empirical-Bernstein
sequential stopping test with explicit null Type-I error verification.
"""
import json
from pathlib import Path

CELLS = [
    (
        "markdown",
        """# Phase 2: Coupled Rollouts for Stochastic DDPM Diffusion Policies (N = 500)

**Self-contained GPU notebook for Google Colab (T4 / L4 GPU) or Kaggle.**

Unlike ODE Flow Matching, a **stochastic DDPM Diffusion Policy** (Chi et al., 2023) injects fresh Gaussian noise $\\eta_s \\sim \\mathcal{N}(0, I)$ at *every* reverse denoising step $s = S, \\dots, 2$ in addition to the initial prior $z_S \\sim \\mathcal{N}(0, I)$:
- Deterministic `z = 0` evaluation is **structurally impossible** without changing the sampler (zeroing reverse noise violates the DDPM reverse transition variance and collapses the distribution; we include a `zero-noise collapse` check to measure this directly).
- Tests a **new DDPM-specific ablation** across $N = 500$ episode pairs:
  1. **Exact Independent**
  2. **Scene-Paired (CRN)**: shared scene $s_0$, independent $(z_S, \\eta_{S:2})$
  3. **Init-$z_S$ Coupled Only**: shared scene $s_0$ + shared initial prior $z_S$, independent reverse step noises $\\eta_{S:2}$
  4. **Full-Path DDPM Coupled**: shared scene $s_0$ + shared full denoising tensor $(z_S, \\eta_{S:2}) \\in \\mathbb{R}^{S \\times H_p \\times d_a}$
- Saves **raw per-episode outcome arrays** (`per_episode_ddpm.npz`), formal paired variance-reduction permutation $p$-values, and a **Type-I-calibrated empirical-Bernstein sequential stopping study** (1,000 independent streams).
""",
    ),
    (
        "code",
        """# Cell 1: Install dependencies & verify GPU
!pip -q install gym-pusht huggingface_hub pyarrow scipy matplotlib

import os, time, json, math, copy, zipfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
import gym_pusht
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from huggingface_hub import hf_hub_download

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")
ROOT = Path("coupled_rollouts_ddpm")
CKPT_DIR = ROOT / "checkpoints_ddpm"
RES_DIR = ROOT / "results_ddpm_gpu"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)
""",
    ),
    (
        "code",
        """# Cell 2: Download official PushT keypoint demonstrations (206 episodes)
DATA_PATH = hf_hub_download(
    repo_id="lerobot/pusht_keypoints",
    repo_type="dataset",
    filename="data/chunk-000/file-000.parquet",
    local_dir=str(ROOT / "data"),
)
print("Dataset downloaded:", DATA_PATH)
""",
    ),
    (
        "code",
        """# Cell 3: 3.32M-param 1D FiLM-ResNet Stochastic DDPM Diffusion Policy (S = 50 Cosine Schedule)
@dataclass
class NormStats:
    obs_min: np.ndarray
    obs_max: np.ndarray
    act_min: np.ndarray
    act_max: np.ndarray

    def norm_obs(self, obs):
        return 2.0 * (obs - self.obs_min) / (self.obs_max - self.obs_min + 1e-6) - 1.0

    def norm_act(self, act):
        return 2.0 * (act - self.act_min) / (self.act_max - self.act_min + 1e-6) - 1.0

    def unnorm_act(self, act_norm):
        return 0.5 * (act_norm + 1.0) * (self.act_max - self.act_min + 1e-6) + self.act_min

    def to_dict(self):
        return {k: getattr(self, k).tolist() for k in ("obs_min", "obs_max", "act_min", "act_max")}

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: np.asarray(d[k], dtype=np.float32) for k in ("obs_min", "obs_max", "act_min", "act_max")})


def make_cosine_schedule(S: int = 50, s_offset: float = 0.008):
    steps = np.arange(S + 1, dtype=np.float64) / S
    f = np.cos((steps + s_offset) / (1.0 + s_offset) * math.pi * 0.5) ** 2
    alphas_cumprod = f / f[0]
    betas = np.clip(1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1]), 1e-4, 0.999)
    alphas = 1.0 - betas
    abar = np.cumprod(alphas)
    abar_prev = np.concatenate([[1.0], abar[:-1]])
    # Exact DDPM posterior coefficients q(x_{s-1} | x_s, x_0)
    post_var = betas * (1.0 - abar_prev) / (1.0 - abar)
    post_std = np.sqrt(np.maximum(post_var, 1e-20))
    coef_x0 = np.sqrt(abar_prev) * betas / (1.0 - abar)
    coef_xs = np.sqrt(alphas) * (1.0 - abar_prev) / (1.0 - abar)
    return {
        "S": S,
        "betas": torch.tensor(betas, dtype=torch.float32),
        "abar": torch.tensor(abar, dtype=torch.float32),
        "sqrt_abar": torch.tensor(np.sqrt(abar), dtype=torch.float32),
        "sqrt_one_minus_abar": torch.tensor(np.sqrt(1.0 - abar), dtype=torch.float32),
        "post_std": torch.tensor(post_std, dtype=torch.float32),
        "coef_x0": torch.tensor(coef_x0, dtype=torch.float32),
        "coef_xs": torch.tensor(coef_xs, dtype=torch.float32),
    }


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1))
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

    def forward(self, x, cond):
        h = self.act(self.gn1(self.conv1(x)))
        scale, shift = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + scale[:, :, None]) + shift[:, :, None]
        h = self.act(self.gn2(self.conv2(h)))
        return x + h


class DDPMDiffusionPolicy(nn.Module):
    def __init__(self, obs_dim=18, act_dim=2, obs_horizon=2, pred_horizon=16, hidden_dim=256, n_blocks=6, n_diff_steps=50):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.n_diff_steps = n_diff_steps

        sched = make_cosine_schedule(n_diff_steps)
        for k, v in sched.items():
            if isinstance(v, torch.Tensor):
                self.register_buffer(k, v)

        time_dim = 64
        cond_dim = hidden_dim
        self.time_emb = nn.Sequential(
            SinusoidalTimeEmb(time_dim), nn.Linear(time_dim, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim)
        )
        self.obs_enc = nn.Sequential(
            nn.Linear(obs_dim * obs_horizon, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim), nn.SiLU()
        )
        self.in_proj = nn.Conv1d(act_dim, hidden_dim, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([FiLMResBlock1D(hidden_dim, cond_dim) for _ in range(n_blocks)])
        self.out_proj = nn.Sequential(nn.GroupNorm(8, hidden_dim), nn.SiLU(), nn.Conv1d(hidden_dim, act_dim, kernel_size=3, padding=1))

    def forward(self, x_s, s_norm, obs_flat):
        cond = self.time_emb(s_norm) + self.obs_enc(obs_flat)
        h = self.in_proj(x_s.transpose(1, 2))
        for blk in self.blocks:
            h = blk(h, cond)
        return self.out_proj(h).transpose(1, 2)

    @torch.no_grad()
    def sample_chunk(self, obs_flat, z_path=None):
        \"\"\"Stochastic DDPM reverse process from s = S-1 down to 0.

        Args:
            obs_flat: (B, obs_horizon * obs_dim)
            z_path: (B, S, pred_horizon, act_dim) where z_path[:, 0] is initial x_{S-1}
                    and z_path[:, m] (m=1..S-1) is the Langevin noise injected at step s = S - m.
        \"\"\"
        B = obs_flat.shape[0]
        device = obs_flat.device
        S = self.n_diff_steps
        if z_path is None:
            z_path = torch.randn(B, S, self.pred_horizon, self.act_dim, device=device, dtype=obs_flat.dtype)
        else:
            z_path = z_path.to(device=device, dtype=obs_flat.dtype)

        x = z_path[:, 0].clone()
        for m, s in enumerate(range(S - 1, -1, -1)):
            s_norm = torch.full((B,), float(s + 1) / float(S), device=device, dtype=obs_flat.dtype)
            eps_pred = self.forward(x, s_norm, obs_flat)
            x0_pred = (x - self.sqrt_one_minus_abar[s] * eps_pred) / self.sqrt_abar[s]
            x0_pred = torch.clamp(x0_pred, -1.5, 1.5)
            mean = self.coef_x0[s] * x0_pred + self.coef_xs[s] * x
            if s > 0:
                x = mean + self.post_std[s] * z_path[:, m + 1]
            else:
                x = mean
        return x


def load_pusht_windows(obs_horizon=2, pred_horizon=16):
    data = pq.read_table(DATA_PATH).to_pydict()
    env_states = np.asarray(data["observation.environment_state"], dtype=np.float32)
    agent_pos = np.asarray(data["observation.state"], dtype=np.float32)
    obs_all = np.concatenate([env_states, agent_pos], axis=-1)
    act_all = np.asarray(data["action"], dtype=np.float32)
    ep_ids = np.asarray(data["episode_index"], dtype=np.int64)
    stats_n = NormStats(obs_all.min(0), obs_all.max(0), act_all.min(0), act_all.max(0))
    obs_n, act_n = stats_n.norm_obs(obs_all), stats_n.norm_act(act_all)
    obs_w, act_w = [], []
    for ep in np.unique(ep_ids):
        idx = np.where(ep_ids == ep)[0]
        eo, ea, L = obs_n[idx], act_n[idx], len(idx)
        for t in range(L):
            obs_w.append(np.concatenate([eo[max(0, k)] for k in range(t - obs_horizon + 1, t + 1)], axis=-1))
            act_w.append(np.stack([ea[min(L - 1, k)] for k in range(t, t + pred_horizon)], axis=0))
    return torch.from_numpy(np.asarray(obs_w, np.float32)), torch.from_numpy(np.asarray(act_w, np.float32)), stats_n


@torch.no_grad()
def update_ema(ema_m, m, decay=0.995):
    for pe, p in zip(ema_m.parameters(), m.parameters()):
        pe.mul_(decay).add_(p, alpha=1.0 - decay)


def train_ddpm_seed(seed, epochs=400, save_epochs=(200, 300, 360, 380, 400), batch_size=512, lr=3e-4, n_diff_steps=50):
    torch.manual_seed(seed); np.random.seed(seed)
    obs_t, act_t, stats_n = load_pusht_windows()
    obs_t, act_t = obs_t.to(DEVICE), act_t.to(DEVICE)
    N = len(obs_t)
    cfg = dict(obs_dim=18, act_dim=2, obs_horizon=2, pred_horizon=16, hidden_dim=256, n_blocks=6, n_diff_steps=n_diff_steps, seed=seed)
    model = DDPMDiffusionPolicy(**{k: cfg[k] for k in ("obs_dim","act_dim","obs_horizon","pred_horizon","hidden_dim","n_blocks","n_diff_steps")}).to(DEVICE)
    ema = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    print(f"Training DDPM seed={seed} | params={sum(p.numel() for p in model.parameters()):,} | S={n_diff_steps} | epochs={epochs}")
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N, device=DEVICE)
        tot, nb = 0.0, 0
        for st in range(0, N - batch_size + 1, batch_size):
            idx = perm[st : st + batch_size]
            ob, ab = obs_t[idx], act_t[idx]
            s_idx = torch.randint(0, n_diff_steps, (batch_size,), device=DEVICE)
            eps = torch.randn_like(ab)
            x_s = model.sqrt_abar[s_idx][:, None, None] * ab + model.sqrt_one_minus_abar[s_idx][:, None, None] * eps
            s_norm = (s_idx.float() + 1.0) / float(n_diff_steps)
            loss = F.mse_loss(model(x_s, s_norm, ob), eps)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); update_ema(ema, model)
            tot += loss.item(); nb += 1
        sched.step()
        if ep == 1 or ep % 100 == 0 or ep in save_epochs:
            print(f"  seed={seed} ep={ep:3d}/{epochs} | loss={tot/nb:.5f} | {time.time()-t0:.1f}s")
        if ep in save_epochs:
            p = CKPT_DIR / f"ddpm_s{seed}_ep{ep}.pt"
            torch.save({"ema_state_dict": ema.cpu().state_dict(), "norm_stats": stats_n.to_dict(), "config": cfg, "epoch": ep}, p)
            ema.to(DEVICE)


def load_ddpm_ckpt(path):
    c = torch.load(path, map_location=DEVICE, weights_only=False)
    cfg = c["config"]
    m = DDPMDiffusionPolicy(**{k: cfg[k] for k in ("obs_dim","act_dim","obs_horizon","pred_horizon","hidden_dim","n_blocks","n_diff_steps")}).to(DEVICE)
    m.load_state_dict(c["ema_state_dict"]); m.eval()
    return m, NormStats.from_dict(c["norm_stats"])
""",
    ),
    (
        "code",
        """# Cell 4: Train DDPM seed=0 (ep400) and seed=1 (ep200, 300, 360, 380, 400)
train_ddpm_seed(seed=0, epochs=400, save_epochs=(400,))
train_ddpm_seed(seed=1, epochs=400, save_epochs=(200, 300, 360, 380, 400))
""",
    ),
    (
        "code",
        """# Cell 5: Audit-Clean DDPM Evaluation & Exact Statistical Tests
def _angle_diff(a, b):
    return float((a - b + np.pi) % (2.0 * np.pi) - np.pi)

def state_distance(ia, ib):
    da = np.linalg.norm(np.asarray(ia["pos_agent"]) - np.asarray(ib["pos_agent"]))
    db = np.linalg.norm(np.asarray(ia["block_pose"])[:2] - np.asarray(ib["block_pose"])[:2])
    dang = abs(_angle_diff(ia["block_pose"][2], ib["block_pose"][2])) * 50.0
    return float(np.sqrt(da**2 + db**2 + dang**2))

def sample_base_states(n_pairs, base_seed):
    states = np.zeros((n_pairs, 5), dtype=np.float64)
    for i in range(n_pairs):
        rng = np.random.default_rng(base_seed + i)
        states[i] = [rng.integers(50, 450), rng.integers(50, 450), rng.integers(100, 400), rng.integers(100, 400), rng.uniform(-np.pi, np.pi)]
    return states

def make_ddpm_noise_stream(seed: int, n_pairs: int, max_chunks: int, S: int = 50):
    \"\"\"Generate deterministic per-(episode, chunk) noise bank of shape (N, max_chunks, S, 16, 2) in float32.\"\"\"
    return np.random.default_rng(seed).standard_normal((n_pairs, max_chunks, S, 16, 2)).astype(np.float32)

def rollout_ddpm_states(model, stats_n, init_states, noise_bank, action_horizon=8, max_steps=300):
    N = len(init_states)
    envs = [gym.make("gym_pusht/PushT-v0", obs_type="environment_state_agent_pos") for _ in range(N)]
    def pack(o):
        return stats_n.norm_obs(np.concatenate([o["environment_state"], o["agent_pos"]], axis=-1).astype(np.float32))
    obs_bufs, trajs = [], []
    max_cov = np.zeros(N, dtype=np.float64)
    succ = np.zeros(N, dtype=bool)
    done = np.zeros(N, dtype=bool)
    qs = [deque() for _ in range(N)]
    cidx = np.zeros(N, dtype=np.int64)
    for i, env in enumerate(envs):
        o, info = env.reset(options={"reset_to_state": init_states[i]})
        obs_bufs.append(deque([pack(o)] * model.obs_horizon, maxlen=model.obs_horizon))
        trajs.append([{"pos_agent": list(info["pos_agent"]), "block_pose": list(info["block_pose"]), "n_contacts": int(info["n_contacts"])}])
    for step in range(max_steps):
        need = [i for i in range(N) if (not done[i]) and (not qs[i])]
        if need:
            ob = torch.from_numpy(np.stack([np.concatenate(list(obs_bufs[i]), axis=-1) for i in need])).to(DEVICE)
            zb = torch.from_numpy(np.stack([noise_bank[i, cidx[i]] for i in need])).to(DEVICE)
            an = model.sample_chunk(ob, z_path=zb).cpu().numpy()
            ac = np.clip(stats_n.unnorm_act(an), 0.0, 512.0)
            for b, ep in enumerate(need):
                cidx[ep] += 1
                for k in range(action_horizon):
                    qs[ep].append(ac[b, k])
        any_act = False
        for i in range(N):
            if done[i]: continue
            any_act = True
            o, _, term, trunc, info = envs[i].step(qs[i].popleft())
            obs_bufs[i].append(pack(o))
            cov = float(info.get("coverage", 0.0))
            if cov > max_cov[i]: max_cov[i] = cov
            if bool(info.get("is_success", False)): succ[i] = True
            trajs[i].append({"pos_agent": list(info["pos_agent"]), "block_pose": list(info["block_pose"]), "n_contacts": int(info["n_contacts"])})
            if term or trunc: done[i] = True
        if not any_act: break
    for e in envs: e.close()
    return [{"success": int(succ[i]), "max_coverage": float(max_cov[i]), "traj": trajs[i]} for i in range(N)]

def bootstrap_speedup_and_perm_pval(xa, xb_base, xb_coup, mode="paired", n_boot=2000, n_perm=5000, seed=42):
    rng = np.random.default_rng(seed)
    N = len(xa)
    d_coup = xa - xb_coup
    v_coup_pt = max(np.var(d_coup, ddof=1), 1e-12)
    if mode == "independent":
        v_base_pt = np.var(xa, ddof=1) + np.var(xb_base, ddof=1)
        pval = float("nan")
    else:
        d_base = xa - xb_base
        v_base_pt = np.var(d_base, ddof=1)
        # Paired permutation test on centered squared residuals u_i = (d_base_i - mean)^2 - (d_coup_i - mean)^2
        u = (d_base - d_base.mean()) ** 2 - (d_coup - d_coup.mean()) ** 2
        obs_diff = float(u.mean())
        signs = rng.choice([-1.0, 1.0], size=(n_perm, N))
        perm_means = (signs * u[None, :]).mean(axis=1)
        pval = float((1 + np.sum(np.abs(perm_means) >= abs(obs_diff))) / (n_perm + 1))

    pt = float(v_base_pt / v_coup_pt)
    ratios = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, N, size=N)
        vc = max(np.var(xa[idx] - xb_coup[idx], ddof=1), 1e-12)
        if mode == "independent":
            idx2 = rng.integers(0, N, size=N)
            vb = np.var(xa[idx], ddof=1) + np.var(xb_base[idx2], ddof=1)
        else:
            vb = np.var(xa[idx] - xb_base[idx], ddof=1)
        ratios[b] = vb / vc
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return {"point": pt, "ci95_lo": float(lo), "ci95_hi": float(hi), "perm_pval_two_sided": pval}

def analyze_dynamics(trajs_a, trajs_b, delta_thresh=50.0, action_horizon=8):
    N = len(trajs_a)
    dists = np.full((N, 301), np.nan)
    t_couples, lam_free, lam_cont = [], [], []
    for i, (ta, tb) in enumerate(zip(trajs_a, trajs_b)):
        L = min(len(ta), len(tb), 301)
        cont = np.zeros(L, dtype=np.int32)
        for t in range(L):
            dists[i, t] = state_distance(ta[t], tb[t])
            cont[t] = max(ta[t]["n_contacts"], tb[t]["n_contacts"])
        crossed = np.where(dists[i, :L] >= delta_thresh)[0]
        t_couples.append(int(crossed[0]) if len(crossed) > 0 else L - 1)
        for t in range(action_horizon, L - action_horizon, action_horizon):
            d0, d1 = dists[i, t], dists[i, t + action_horizon]
            if 0.5 <= d0 < delta_thresh and d1 > 0:
                rate = float(np.log(d1 / d0) / action_horizon)
                (lam_cont if np.any(cont[t : t + action_horizon + 1] > 0) else lam_free).append(rate)
    return {
        "median_T_couple": float(np.median(t_couples)),
        "median_lambda_free": float(np.median(lam_free)) if lam_free else float("nan"),
        "median_lambda_contact": float(np.median(lam_cont)) if lam_cont else float("nan"),
        "median_curve": np.nanmedian(dists, axis=0)[:200].tolist(),
    }

def calibrated_eb_sequential_power(diffs_pool: np.ndarray, alpha: float = 0.05, t_max: int = 500, n_streams: int = 1000, seed: int = 0):
    \"\"\"Independent-bootstrap Monte Carlo sequential test using Waudby-Smith & Ramdas (2024, Eq. 11-13)
    exact predictable plug-in Empirical-Bernstein supermartingale on Z_t = (X_t + 1)/2 in [0, 1] (H0: E[Z_t] = 0.5).
    Also verifies empirical Type-I false positive rate <= alpha on the centered null pool (diffs_pool - mean).
    \"\"\"
    rng = np.random.default_rng(seed)
    N = len(diffs_pool)

    def run_pool(pool):
        idx = rng.integers(0, N, size=(n_streams, t_max))
        X = np.clip(pool[idx], -1.0, 1.0)
        Z = 0.5 * (X + 1.0)  # in [0, 1], H0: mean = 0.5
        t_grid = np.arange(1, t_max + 1, dtype=np.float64)[None, :]
        csum = np.cumsum(Z, axis=1)
        hat_m_prev = np.concatenate([np.full((n_streams, 1), 0.5), (0.5 + csum[:, :-1]) / (1.0 + t_grid[:, :-1])], axis=1)
        v_t = (Z - hat_m_prev) ** 2
        v_cum_prev = np.concatenate([np.full((n_streams, 1), 0.25), 0.25 + np.cumsum(v_t, axis=1)[:, :-1]], axis=1)
        lam = np.minimum(0.75, np.sqrt(2.0 * math.log(2.0 / alpha) / (v_cum_prev * np.log(t_grid + 1.0))))
        psi = -np.log(1.0 - lam) - lam
        log_m_plus = np.cumsum(lam * (Z - 0.5) - v_t * psi, axis=1)
        log_m_minus = np.cumsum(lam * (0.5 - Z) - v_t * psi, axis=1)
        crossed = np.maximum(log_m_plus, log_m_minus) >= math.log(2.0 / alpha)
        any_cross = np.any(crossed, axis=1)
        first_cross = np.where(any_cross, np.argmax(crossed, axis=1) + 1, t_max)
        return {
            "reject_rate": float(np.mean(any_cross)),
            "median_trials": float(np.median(first_cross)),
            "mean_trials": float(np.mean(first_cross)),
        }

    alt_res = run_pool(diffs_pool)
    null_res = run_pool(diffs_pool - diffs_pool.mean())
    return {"power_stream": alt_res, "null_type1_check": null_res}
""",
    ),
    (
        "code",
        """# Cell 6: Run Full N = 500 DDPM Suite (Init-z_S vs Full-Path Coupling + Zero-Noise Collapse + Exact Stats)
N_PAIRS = 500
BASE_SEED = 10000
S_STEPS = 50
max_chunks = 40
base_states = sample_base_states(N_PAIRS, BASE_SEED)

print("Generating DDPM noise banks (N=500, chunks=40, S=50)...")
noise_a = make_ddpm_noise_stream(BASE_SEED + 100000, N_PAIRS, max_chunks, S_STEPS)
noise_b_scene = make_ddpm_noise_stream(BASE_SEED + 300000, N_PAIRS, max_chunks, S_STEPS)
# Init-z_S Coupled Only: share initial prior z_path[:,:,0], keep reverse Langevin noise z_path[:,:,1:] independent!
noise_b_init_only = noise_b_scene.copy()
noise_b_init_only[:, :, 0, :, :] = noise_a[:, :, 0, :, :]
noise_zero = np.zeros_like(noise_a)

m_ref, st_ref = load_ddpm_ckpt(CKPT_DIR / "ddpm_s1_ep400.pt")
print("Evaluating reference ddpm_s1_ep400 across Full-Coupled, Init-Only, Scene-Paired, and Zero-Noise...")
res_ref_full = rollout_ddpm_states(m_ref, st_ref, base_states, noise_a)
res_ref_init = rollout_ddpm_states(m_ref, st_ref, base_states, noise_b_init_only)
res_ref_scene = rollout_ddpm_states(m_ref, st_ref, base_states, noise_b_scene)
res_ref_zero = rollout_ddpm_states(m_ref, st_ref, base_states, noise_zero)

y_ref_f = np.array([r["success"] for r in res_ref_full], float)
c_ref_f = np.array([r["max_coverage"] for r in res_ref_full], float)
y_ref_i = np.array([r["success"] for r in res_ref_init], float)
c_ref_i = np.array([r["max_coverage"] for r in res_ref_init], float)
y_ref_s = np.array([r["success"] for r in res_ref_scene], float)
c_ref_s = np.array([r["max_coverage"] for r in res_ref_scene], float)
y_ref_z = np.array([r["success"] for r in res_ref_zero], float)
c_ref_z = np.array([r["max_coverage"] for r in res_ref_zero], float)

print(f"ddpm_s1_ep400 stochastic success: {y_ref_f.mean():.3f} (cov={c_ref_f.mean():.4f}) | zero-noise collapse: {y_ref_z.mean():.3f} (cov={c_ref_z.mean():.4f})")

# Precompute initial observations for eps0
envs_i = [gym.make("gym_pusht/PushT-v0", obs_type="environment_state_agent_pos") for _ in range(100)]
raw_o0 = []
for i, e in enumerate(envs_i):
    o, _ = e.reset(options={"reset_to_state": base_states[i]})
    raw_o0.append(np.concatenate([o["environment_state"], o["agent_pos"]], axis=-1).astype(np.float32))
    e.close()
raw_o0 = np.stack(raw_o0)
z0_full = torch.from_numpy(noise_a[:100, 0]).to(DEVICE)
z0_init = torch.from_numpy(noise_b_init_only[:100, 0]).to(DEVICE)
z0_ind = torch.from_numpy(noise_b_scene[:100, 0]).to(DEVICE)
ob_ref = torch.from_numpy(np.concatenate([st_ref.norm_obs(raw_o0)] * 2, axis=-1)).to(DEVICE)
act_ref_f0 = st_ref.unnorm_act(m_ref.sample_chunk(ob_ref, z_path=z0_full).cpu().numpy())[:, :8]
act_ref_i0 = st_ref.unnorm_act(m_ref.sample_chunk(ob_ref, z_path=z0_init).cpu().numpy())[:, :8]
act_ref_s0 = st_ref.unnorm_act(m_ref.sample_chunk(ob_ref, z_path=z0_ind).cpu().numpy())[:, :8]

PAIRS = [
    ("20ep (s1: 380 vs 400)", CKPT_DIR / "ddpm_s1_ep380.pt"),
    ("40ep (s1: 360 vs 400)", CKPT_DIR / "ddpm_s1_ep360.pt"),
    ("100ep (s1: 300 vs 400)", CKPT_DIR / "ddpm_s1_ep300.pt"),
    ("200ep (s1: 200 vs 400)", CKPT_DIR / "ddpm_s1_ep200.pt"),
    ("Cross-seed (s0 vs s1)", CKPT_DIR / "ddpm_s0_ep400.pt"),
]

ddpm_sweep = {}
npz_store = {
    "y_ref_full": y_ref_f, "c_ref_full": c_ref_f,
    "y_ref_init": y_ref_i, "c_ref_init": c_ref_i,
    "y_ref_scene": y_ref_s, "c_ref_scene": c_ref_s,
    "y_ref_zero": y_ref_z, "c_ref_zero": c_ref_z,
}

for label, ckpt_a in PAIRS:
    print(f"\\n[DDPM Sweep] {label}...")
    ma, sa = load_ddpm_ckpt(ckpt_a)
    res_a = rollout_ddpm_states(ma, sa, base_states, noise_a)
    ya = np.array([r["success"] for r in res_a], float)
    ca = np.array([r["max_coverage"] for r in res_a], float)
    tag = label.split(" (")[0].replace("-", "_")
    npz_store[f"ya_{tag}"] = ya
    npz_store[f"ca_{tag}"] = ca

    ob_a = torch.from_numpy(np.concatenate([sa.norm_obs(raw_o0)] * 2, axis=-1)).to(DEVICE)
    act_a0 = sa.unnorm_act(ma.sample_chunk(ob_a, z_path=z0_full).cpu().numpy())[:, :8]
    eps0_full = float(np.median(np.linalg.norm(act_a0 - act_ref_f0, axis=-1)))
    eps0_init = float(np.median(np.linalg.norm(act_a0 - act_ref_i0, axis=-1)))
    eps0_ind = float(np.median(np.linalg.norm(act_a0 - act_ref_s0, axis=-1)))

    dyn_full = analyze_dynamics([r["traj"] for r in res_a], [r["traj"] for r in res_ref_full])
    dyn_init = analyze_dynamics([r["traj"] for r in res_a], [r["traj"] for r in res_ref_init])
    dyn_scene = analyze_dynamics([r["traj"] for r in res_a], [r["traj"] for r in res_ref_scene])

    ddpm_sweep[label] = {
        "p_a": float(ya.mean()), "p_b": float(y_ref_f.mean()),
        "mean_cov_a": float(ca.mean()), "mean_cov_b": float(c_ref_f.mean()),
        "eps0_full_coupled": eps0_full,
        "eps0_init_only": eps0_init,
        "eps0_indep_z": eps0_ind,
        "T_couple_full": dyn_full["median_T_couple"],
        "T_couple_init_only": dyn_init["median_T_couple"],
        "T_couple_scene": dyn_scene["median_T_couple"],
        "lambda_free": dyn_full["median_lambda_free"],
        "lambda_contact": dyn_full["median_lambda_contact"],
        "D_ind": float(ya.mean() * (1 - y_ref_s.mean()) + y_ref_s.mean() * (1 - ya.mean())),
        "D_scene": float(np.mean(ya != y_ref_s)),
        "D_init_only": float(np.mean(ya != y_ref_i)),
        "D_full_coupled": float(np.mean(ya != y_ref_f)),
        "bin_full_vs_ind": bootstrap_speedup_and_perm_pval(ya, y_ref_s, y_ref_f, "independent"),
        "bin_full_vs_scene": bootstrap_speedup_and_perm_pval(ya, y_ref_s, y_ref_f, "paired"),
        "bin_init_vs_scene": bootstrap_speedup_and_perm_pval(ya, y_ref_s, y_ref_i, "paired"),
        "cov_full_vs_ind": bootstrap_speedup_and_perm_pval(ca, c_ref_s, c_ref_f, "independent"),
        "cov_full_vs_scene": bootstrap_speedup_and_perm_pval(ca, c_ref_s, c_ref_f, "paired"),
        "cov_init_vs_scene": bootstrap_speedup_and_perm_pval(ca, c_ref_s, c_ref_i, "paired"),
        "curve_full": dyn_full["median_curve"],
        "curve_init": dyn_init["median_curve"],
        "curve_scene": dyn_scene["median_curve"],
    }

# Zero-noise DDPM collapse check (exact paired McNemar & t-test!)
n10_z = int(np.sum((y_ref_f == 1) & (y_ref_z == 0)))
n01_z = int(np.sum((y_ref_f == 0) & (y_ref_z == 1)))
zero_noise_check = {
    "ep400_cov_stoch": float(c_ref_f.mean()),
    "ep400_cov_zero_noise": float(c_ref_z.mean()),
    "ep400_cov_bias": float(c_ref_z.mean() - c_ref_f.mean()),
    "ep400_cov_ttest_pval": float(stats.ttest_rel(c_ref_z, c_ref_f).pvalue),
    "ep400_succ_stoch": float(y_ref_f.mean()),
    "ep400_succ_zero_noise": float(y_ref_z.mean()),
    "ep400_succ_bias": float(y_ref_z.mean() - y_ref_f.mean()),
    "ep400_succ_mcnemar_pval": float(stats.binomtest(n10_z, n10_z + n01_z, 0.5).pvalue) if (n10_z + n01_z) > 0 else 1.0,
}

# Calibrated Empirical-Bernstein Sequential Stopping (1,000 independent bootstrap streams + Type-I null check)
seq_eb = {}
rng_ind = np.random.default_rng(999)
for lbl in ["20ep (s1: 380 vs 400)", "100ep (s1: 300 vs 400)", "200ep (s1: 200 vs 400)"]:
    tag = lbl.split(" (")[0].replace("-", "_")
    ca, ya = npz_store[f"ca_{tag}"], npz_store[f"ya_{tag}"]
    perm_i = rng_ind.permutation(N_PAIRS)
    seq_eb[lbl] = {
        "cov_ind": calibrated_eb_sequential_power(ca - c_ref_s[perm_i]),
        "cov_scene": calibrated_eb_sequential_power(ca - c_ref_s),
        "cov_init_only": calibrated_eb_sequential_power(ca - c_ref_i),
        "cov_full_coupled": calibrated_eb_sequential_power(ca - c_ref_f),
        "bin_scene": calibrated_eb_sequential_power(ya - y_ref_s),
        "bin_full_coupled": calibrated_eb_sequential_power(ya - y_ref_f),
    }

np.savez_compressed(RES_DIR / "per_episode_ddpm.npz", **npz_store)
out_all = {"N_pairs": N_PAIRS, "S_diff_steps": S_STEPS, "ddpm_sweep": ddpm_sweep, "zero_noise_check": zero_noise_check, "calibrated_eb_sequential": seq_eb}
with open(RES_DIR / "ddpm_suite_results.json", "w") as f:
    json.dump(out_all, f, indent=2)
print("Saved DDPM results & raw per-episode arrays!")
""",
    ),
    (
        "code",
        """# Cell 7: Plot DDPM Figures, Print Full Audited Markdown Table, and Zip Deliverables
labels = [k.split(" (")[0] for k in ddpm_sweep]
x = np.arange(len(labels)); w = 0.26

fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
axes[0].bar(x - w, [v["eps0_indep_z"] for v in ddpm_sweep.values()], w, label="Indep z", color="#DD8452")
axes[0].bar(x,     [v["eps0_init_only"] for v in ddpm_sweep.values()], w, label="Init-z_S Only", color="#8172B3")
axes[0].bar(x + w, [v["eps0_full_coupled"] for v in ddpm_sweep.values()], w, label="Full-Path Coupled", color="#4C72B0")
axes[0].set_xticks(x); axes[0].set_xticklabels(labels, rotation=15); axes[0].set_ylabel("eps_0 (px)"); axes[0].set_title("(A) DDPM Action Alignment"); axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=0.3)

eps_f = [v["eps0_full_coupled"] for v in ddpm_sweep.values()]
tc_f = [v["T_couple_full"] for v in ddpm_sweep.values()]
log_r = [np.log(max(50.0 / max(e, 1e-3), 1.0)) for e in eps_f]
for i in range(len(labels)):
    axes[1].scatter(log_r[i], tc_f[i], s=90, color="#C44E52" if "Cross" in labels[i] else "#4C72B0")
    axes[1].annotate(labels[i], (log_r[i], tc_f[i]), textcoords="offset points", xytext=(5, 4), fontsize=8)
axes[1].set_xlabel("log(50 / eps_0)"); axes[1].set_ylabel("Median T_couple (steps)"); axes[1].set_title("(B) DDPM Coupling Horizon"); axes[1].grid(alpha=0.3)

axes[2].bar(x - w/2, [v["cov_init_vs_scene"]["point"] for v in ddpm_sweep.values()], w, label="Init-z_S Only (Cov)", color="#8172B3")
axes[2].bar(x + w/2, [v["cov_full_vs_scene"]["point"] for v in ddpm_sweep.values()], w, label="Full-Path Coupled (Cov)", color="#4C72B0")
axes[2].axhline(1.0, color="black", ls=":"); axes[2].set_xticks(x); axes[2].set_xticklabels(labels, rotation=15)
axes[2].set_ylabel("Coverage Speedup vs Scene-Paired"); axes[2].set_title("(C) Init-Only vs Full-Path Coupling"); axes[2].legend(fontsize=8); axes[2].grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig(RES_DIR / "fig_ddpm_sweep.png", dpi=180); plt.close()

fig, ax = plt.subplots(figsize=(6.8, 4.2))
t_ax = np.arange(200)
v20 = ddpm_sweep["20ep (s1: 380 vs 400)"]
ax.plot(t_ax, v20["curve_scene"], label="Scene-Paired CRN", color="#DD8452", ls="--", lw=2)
ax.plot(t_ax, v20["curve_init"], label="Init-z_S Coupled Only (20ep)", color="#8172B3", lw=2)
ax.plot(t_ax, v20["curve_full"], label="Full-Path DDPM Coupled (20ep)", color="#4C72B0", lw=2.3)
ax.plot(t_ax, ddpm_sweep["Cross-seed (s0 vs s1)"]["curve_full"], label="Full-Path Cross-seed", color="#C44E52", lw=1.8)
ax.set_xlabel("Timestep t"); ax.set_ylabel("Median ||s_A(t) - s_B(t)|| (px)"); ax.set_title("Stochastic DDPM Closed-Loop Divergence (N=500)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(RES_DIR / "fig_ddpm_divergence.png", dpi=180); plt.close()

print("\\n### DDPM SUITE SUMMARY (N = 500, S = 50 Stochastic Steps)")
print("| Pair | pA/pB (>0.95) | eps0 Ind / Init / Full | T_couple Scene / Init / Full | Bin Full vs Scene [95% CI] (perm p) | Cov Init vs Scene [95% CI] | Cov Full vs Scene [95% CI] (perm p) |")
print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
for k, v in ddpm_sweep.items():
    bf = v["bin_full_vs_scene"]; ci = v["cov_init_vs_scene"]; cf = v["cov_full_vs_scene"]
    print(f"| {k} | {v['p_a']:.2f}/{v['p_b']:.2f} | {v['eps0_indep_z']:.1f}/{v['eps0_init_only']:.2f}/{v['eps0_full_coupled']:.2f} | {v['T_couple_scene']:.0f}/{v['T_couple_init_only']:.0f}/{v['T_couple_full']:.0f} | {bf['point']:.2f}x [{bf['ci95_lo']:.2f},{bf['ci95_hi']:.2f}] (p={bf['perm_pval_two_sided']:.4f}) | {ci['point']:.2f}x [{ci['ci95_lo']:.2f},{ci['ci95_hi']:.2f}] | {cf['point']:.2f}x [{cf['ci95_lo']:.2f},{cf['ci95_hi']:.2f}] (p={cf['perm_pval_two_sided']:.4f}) |")

print("\\n### DDPM Zero-Noise Collapse Check:", json.dumps(zero_noise_check, indent=2))
print("\\n### Calibrated Empirical-Bernstein Sequential Stopping:", json.dumps(seq_eb, indent=2))

zip_path = Path("results_ddpm_gpu.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in RES_DIR.glob("*"):
        zf.write(p, arcname=p.name)
print("\\nCreated downloadable archive:", zip_path.resolve())
""",
    ),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"},
        "accelerator": "GPU",
    },
    "cells": [
        {
            "cell_type": ctype,
            "metadata": {},
            "source": [line + "\n" for line in src.strip().splitlines()],
            **({"outputs": [], "execution_count": None} if ctype == "code" else {}),
        }
        for ctype, src in CELLS
    ],
}

out = Path(__file__).parent / "coupled_rollouts_ddpm_gpu.ipynb"
out.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print(f"Wrote {out} ({len(CELLS)} cells)")
