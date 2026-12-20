"""Generate self-contained Colab/Kaggle GPU notebook coupled_rollouts_gpu.ipynb."""
import json
from pathlib import Path

CELLS = [
    (
        "markdown",
        """# Coupled Rollouts for Generative Robot Policy Evaluation — Full GPU Suite (N = 500)

**Self-contained notebook for Google Colab (T4 GPU) or Kaggle (T4/P100).**

Runs all 4 paper experiments with audit-clean methodology:
1. **Checkpoint-Distance & Cross-Seed Sweep (`N = 500`)**: `s1: 380 vs 400`, `360 vs 400`, `300 vs 400`, `200 vs 400`, and `Cross-seed (s0 vs s1)` — measuring $\\varepsilon_0$, $T_{\\text{couple}}$, contact vs. free-space $\\lambda$ ($t \\ge 8$), raw `coverage`, strict binary `is_success` (`coverage > 0.95`), and exact independent variance + 95% bootstrap CIs.
2. **Deterministic `z = 0` Control (`N = 500`)**: Quantifies multimodal collapse bias of `z = 0` vs. marginally unbiased coupled rollouts.
3. **Hardware-Realistic Partial Coupling (`N = 500`)**: Reset jitter $\\sigma \\in \\{0, 2, 5, 10, 20\\}$ px while sharing $z_t$.
4. **Anytime-Valid Sequential Stopping (`N = 500` pool)**: Median trials to reach a statistically significant decision ($\\alpha = 0.05$) under Independent vs. Scene-Paired vs. Fully Coupled.

**Runtime:** ~8–12 minutes on a free Colab T4 GPU.
""",
    ),
    (
        "code",
        """# Cell 1: Install dependencies & verify GPU
!pip -q install gym-pusht huggingface_hub pyarrow scipy matplotlib

import os, time, json, math, copy, zipfile
from collections import deque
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
from scipy.stats import binomtest, ttest_rel
from huggingface_hub import hf_hub_download

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")
ROOT = Path("coupled_rollouts_gpu")
CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results_gpu"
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
        """# Cell 3: Full-capacity Conditional Flow-Matching Policy (1D FiLM-ResNet)
from dataclasses import dataclass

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


class FlowMatchingPolicy(nn.Module):
    def __init__(self, obs_dim=18, act_dim=2, obs_horizon=2, pred_horizon=16, hidden_dim=256, n_blocks=6):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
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

    def forward(self, x_t, t, obs_flat):
        cond = self.time_emb(t) + self.obs_enc(obs_flat)
        h = self.in_proj(x_t.transpose(1, 2))
        for blk in self.blocks:
            h = blk(h, cond)
        return self.out_proj(h).transpose(1, 2)

    @torch.no_grad()
    def sample_chunk(self, obs_flat, z=None, n_steps=10):
        B = obs_flat.shape[0]
        device = obs_flat.device
        x = torch.randn(B, self.pred_horizon, self.act_dim, device=device) if z is None else z.to(device=device, dtype=obs_flat.dtype).clone()
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t0 = torch.full((B,), i * dt, device=device, dtype=obs_flat.dtype)
            v0 = self.forward(x, t0, obs_flat)
            t_mid = torch.full((B,), (i + 0.5) * dt, device=device, dtype=obs_flat.dtype)
            v_mid = self.forward(x + 0.5 * dt * v0, t_mid, obs_flat)
            x = x + dt * v_mid
        return x


def load_pusht_windows(obs_horizon=2, pred_horizon=16):
    data = pq.read_table(DATA_PATH).to_pydict()
    env_states = np.asarray(data["observation.environment_state"], dtype=np.float32)
    agent_pos = np.asarray(data["observation.state"], dtype=np.float32)
    obs_all = np.concatenate([env_states, agent_pos], axis=-1)
    act_all = np.asarray(data["action"], dtype=np.float32)
    ep_ids = np.asarray(data["episode_index"], dtype=np.int64)
    stats = NormStats(obs_all.min(0), obs_all.max(0), act_all.min(0), act_all.max(0))
    obs_n, act_n = stats.norm_obs(obs_all), stats.norm_act(act_all)
    obs_w, act_w = [], []
    for ep in np.unique(ep_ids):
        idx = np.where(ep_ids == ep)[0]
        eo, ea, L = obs_n[idx], act_n[idx], len(idx)
        for t in range(L):
            obs_w.append(np.concatenate([eo[max(0, k)] for k in range(t - obs_horizon + 1, t + 1)], axis=-1))
            act_w.append(np.stack([ea[min(L - 1, k)] for k in range(t, t + pred_horizon)], axis=0))
    return torch.from_numpy(np.asarray(obs_w, np.float32)), torch.from_numpy(np.asarray(act_w, np.float32)), stats


@torch.no_grad()
def update_ema(ema_m, m, decay=0.995):
    for pe, p in zip(ema_m.parameters(), m.parameters()):
        pe.mul_(decay).add_(p, alpha=1.0 - decay)


def train_seed(seed, epochs=400, save_epochs=(200, 300, 360, 380, 400), batch_size=512, lr=3e-4):
    torch.manual_seed(seed); np.random.seed(seed)
    obs_t, act_t, stats = load_pusht_windows()
    obs_t, act_t = obs_t.to(DEVICE), act_t.to(DEVICE)
    N = len(obs_t)
    cfg = dict(obs_dim=18, act_dim=2, obs_horizon=2, pred_horizon=16, hidden_dim=256, n_blocks=6, seed=seed)
    model = FlowMatchingPolicy(**{k: cfg[k] for k in ("obs_dim","act_dim","obs_horizon","pred_horizon","hidden_dim","n_blocks")}).to(DEVICE)
    ema = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    print(f"Training seed={seed} | params={sum(p.numel() for p in model.parameters()):,} | epochs={epochs}")
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N, device=DEVICE)
        tot, nb = 0.0, 0
        for s in range(0, N - batch_size + 1, batch_size):
            idx = perm[s : s + batch_size]
            ob, ab = obs_t[idx], act_t[idx]
            z = torch.randn_like(ab)
            t = torch.rand(batch_size, device=DEVICE)
            x_t = (1.0 - t[:, None, None]) * z + t[:, None, None] * ab
            loss = F.mse_loss(model(x_t, t, ob), ab - z)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); update_ema(ema, model)
            tot += loss.item(); nb += 1
        sched.step()
        if ep == 1 or ep % 100 == 0 or ep in save_epochs:
            print(f"  seed={seed} ep={ep:3d}/{epochs} | loss={tot/nb:.5f} | {time.time()-t0:.1f}s")
        if ep in save_epochs:
            p = CKPT_DIR / f"flow_s{seed}_ep{ep}.pt"
            torch.save({"ema_state_dict": ema.cpu().state_dict(), "norm_stats": stats.to_dict(), "config": cfg, "epoch": ep}, p)
            ema.to(DEVICE)


def load_ckpt(path):
    c = torch.load(path, map_location=DEVICE, weights_only=False)
    cfg = c["config"]
    m = FlowMatchingPolicy(**{k: cfg[k] for k in ("obs_dim","act_dim","obs_horizon","pred_horizon","hidden_dim","n_blocks")}).to(DEVICE)
    m.load_state_dict(c["ema_state_dict"]); m.eval()
    return m, NormStats.from_dict(c["norm_stats"])
""",
    ),
    (
        "code",
        """# Cell 4: Train seed=0 (ep400) and seed=1 (ep200, 300, 360, 380, 400)
train_seed(seed=0, epochs=400, save_epochs=(400,))
train_seed(seed=1, epochs=400, save_epochs=(200, 300, 360, 380, 400))
""",
    ),
    (
        "code",
        """# Cell 5: Audit-clean Evaluation Harness (raw coverage, exact ind, 95% CIs, contact lambda, sequential test)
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

def perturb_states(base_states, sigma_px, rng_seed):
    if sigma_px <= 0.0:
        return base_states.copy()
    rng = np.random.default_rng(rng_seed)
    out = base_states.copy()
    out[:, :4] += rng.normal(0.0, sigma_px, size=(len(base_states), 4))
    out[:, :2] = np.clip(out[:, :2], 50.0, 450.0)
    out[:, 2:4] = np.clip(out[:, 2:4], 100.0, 400.0)
    out[:, 4] += rng.normal(0.0, sigma_px / 50.0, size=len(base_states))
    return out

def rollout_from_states(model, stats, init_states, noise_bank, action_horizon=8, max_steps=300, n_ode_steps=10):
    N = len(init_states)
    envs = [gym.make("gym_pusht/PushT-v0", obs_type="environment_state_agent_pos") for _ in range(N)]
    def pack(o):
        return stats.norm_obs(np.concatenate([o["environment_state"], o["agent_pos"]], axis=-1).astype(np.float32))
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
            an = model.sample_chunk(ob, z=zb, n_steps=n_ode_steps).cpu().numpy()
            ac = np.clip(stats.unnorm_act(an), 0.0, 512.0)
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

def bootstrap_speedup_ci(xa, xb_base, xb_coup, mode="paired", n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    N = len(xa)
    v_coup_pt = max(np.var(xa - xb_coup, ddof=1), 1e-12)
    v_base_pt = (np.var(xa, ddof=1) + np.var(xb_base, ddof=1)) if mode == "independent" else np.var(xa - xb_base, ddof=1)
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
    return {"point": pt, "ci95_lo": float(lo), "ci95_hi": float(hi)}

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

def sequential_stopping_sim(diffs, alpha=0.05, n_shuffles=200, seed=0):
    \"\"\"Anytime-valid mixture-SPRT / empirical-Bernstein style sequential test on bounded diffs in [-1, 1].\"\"\"
    rng = np.random.default_rng(seed)
    N = len(diffs)
    stops = []
    # Uses Robbins normal-mixture boundary on standardized running sum (conservative valid CS for bounded [-1, 1])
    rho = 1.0  # mixture variance scale
    for _ in range(n_shuffles):
        x = diffs[rng.permutation(N)]
        s = 0.0; v = 0.0
        stopped = N
        for t in range(1, N + 1):
            xi = x[t - 1]
            s += xi
            v += xi * xi
            # Anytime-valid normal-mixture / self-normalized threshold (Howard et al. 2021)
            v_eff = max(v, 1e-6)
            thresh = math.sqrt((v_eff + rho) * (2.0 * math.log(math.sqrt((v_eff + rho) / rho) / alpha)))
            if t >= 10 and abs(s) > thresh:
                stopped = t
                break
        stops.append(stopped)
    return {"median_trials": float(np.median(stops)), "mean_trials": float(np.mean(stops)), "frac_stopped": float(np.mean([s < N for s in stops]))}
""",
    ),
    (
        "code",
        """# Cell 6: Run ALL 4 Experiments at N = 500 pairs
N_PAIRS = 500
BASE_SEED = 10000
base_states = sample_base_states(N_PAIRS, BASE_SEED)
max_chunks = 40
noise_a = np.random.default_rng(BASE_SEED + 100000).standard_normal((N_PAIRS, max_chunks, 16, 2)).astype(np.float32)
noise_b_ind = np.random.default_rng(BASE_SEED + 300000).standard_normal((N_PAIRS, max_chunks, 16, 2)).astype(np.float32)
noise_zero = np.zeros_like(noise_a)

# Pre-evaluate shared reference Policy B = s1_ep400 once for coupled & scene-paired!
m_ref, st_ref = load_ckpt(CKPT_DIR / "flow_s1_ep400.pt")
print("Evaluating reference s1_ep400 (coupled & scene-paired noise)...")
res_ref_coup = rollout_from_states(m_ref, st_ref, base_states, noise_a)
res_ref_scene = rollout_from_states(m_ref, st_ref, base_states, noise_b_ind)
y_ref_c = np.array([r["success"] for r in res_ref_coup], float)
c_ref_c = np.array([r["max_coverage"] for r in res_ref_coup], float)
y_ref_s = np.array([r["success"] for r in res_ref_scene], float)
c_ref_s = np.array([r["max_coverage"] for r in res_ref_scene], float)
print(f"s1_ep400 strict success (cov>0.95): {y_ref_c.mean():.3f} | mean coverage: {c_ref_c.mean():.4f}")

# --- EXP 1: Checkpoint-Distance & Cross-Seed Sweep ---
PAIRS = [
    ("20ep (s1: 380 vs 400)", CKPT_DIR / "flow_s1_ep380.pt"),
    ("40ep (s1: 360 vs 400)", CKPT_DIR / "flow_s1_ep360.pt"),
    ("100ep (s1: 300 vs 400)", CKPT_DIR / "flow_s1_ep300.pt"),
    ("200ep (s1: 200 vs 400)", CKPT_DIR / "flow_s1_ep200.pt"),
    ("Cross-seed (s0 vs s1)", CKPT_DIR / "flow_s0_ep400.pt"),
]

# Initial obs for eps_0 calculation
envs_i = [gym.make("gym_pusht/PushT-v0", obs_type="environment_state_agent_pos") for _ in range(100)]
raw_o0 = []
for i, e in enumerate(envs_i):
    o, _ = e.reset(options={"reset_to_state": base_states[i]})
    raw_o0.append(np.concatenate([o["environment_state"], o["agent_pos"]], axis=-1).astype(np.float32))
    e.close()
raw_o0 = np.stack(raw_o0)
z0_c = torch.from_numpy(noise_a[:100, 0]).to(DEVICE)
z0_i = torch.from_numpy(noise_b_ind[:100, 0]).to(DEVICE)
ob_ref = torch.from_numpy(np.concatenate([st_ref.norm_obs(raw_o0)] * 2, axis=-1)).to(DEVICE)
act_ref_c0 = st_ref.unnorm_act(m_ref.sample_chunk(ob_ref, z=z0_c).cpu().numpy())[:, :8]
act_ref_i0 = st_ref.unnorm_act(m_ref.sample_chunk(ob_ref, z=z0_i).cpu().numpy())[:, :8]

exp1 = {}
saved_a_runs = {}
for label, ckpt_a in PAIRS:
    print(f"\\n[Exp 1] {label}...")
    ma, sa = load_ckpt(ckpt_a)
    res_a = rollout_from_states(ma, sa, base_states, noise_a)
    saved_a_runs[label] = res_a
    ya = np.array([r["success"] for r in res_a], float)
    ca = np.array([r["max_coverage"] for r in res_a], float)

    ob_a = torch.from_numpy(np.concatenate([sa.norm_obs(raw_o0)] * 2, axis=-1)).to(DEVICE)
    act_a0 = sa.unnorm_act(ma.sample_chunk(ob_a, z=z0_c).cpu().numpy())[:, :8]
    eps0_c = float(np.median(np.linalg.norm(act_a0 - act_ref_c0, axis=-1)))
    eps0_i = float(np.median(np.linalg.norm(act_a0 - act_ref_i0, axis=-1)))

    dyn_c = analyze_dynamics([r["traj"] for r in res_a], [r["traj"] for r in res_ref_coup])
    dyn_s = analyze_dynamics([r["traj"] for r in res_a], [r["traj"] for r in res_ref_scene])

    D_ind = float(ya.mean() * (1 - y_ref_s.mean()) + y_ref_s.mean() * (1 - ya.mean()))
    D_sc = float(np.mean(ya != y_ref_s))
    D_cp = float(np.mean(ya != y_ref_c))

    exp1[label] = {
        "p_a": float(ya.mean()), "p_b": float(y_ref_c.mean()),
        "eps0_coupled": eps0_c, "eps0_indep_z": eps0_i,
        "T_couple_coupled": dyn_c["median_T_couple"], "T_couple_scene": dyn_s["median_T_couple"],
        "lambda_free": dyn_c["median_lambda_free"], "lambda_contact": dyn_c["median_lambda_contact"],
        "D_ind": D_ind, "D_scene": D_sc, "D_coupled": D_cp,
        "speedup_bin_vs_ind": bootstrap_speedup_ci(ya, y_ref_s, y_ref_c, "independent"),
        "speedup_bin_vs_scene": bootstrap_speedup_ci(ya, y_ref_s, y_ref_c, "paired"),
        "speedup_cov_vs_ind": bootstrap_speedup_ci(ca, c_ref_s, c_ref_c, "independent"),
        "speedup_cov_vs_scene": bootstrap_speedup_ci(ca, c_ref_s, c_ref_c, "paired"),
        "curve_coupled": dyn_c["median_curve"], "curve_scene": dyn_s["median_curve"],
    }

# --- EXP 2: z=0 Deterministic Control ---
print("\\n[Exp 2] z=0 Deterministic Control (N=500)...")
m380, st380 = load_ckpt(CKPT_DIR / "flow_s1_ep380.pt")
res_380_z0 = rollout_from_states(m380, st380, base_states, noise_zero)
res_400_z0 = rollout_from_states(m_ref, st_ref, base_states, noise_zero)
c380_st = np.array([r["max_coverage"] for r in saved_a_runs["20ep (s1: 380 vs 400)"]])
y380_st = np.array([r["success"] for r in saved_a_runs["20ep (s1: 380 vs 400)"]])
c380_z0 = np.array([r["max_coverage"] for r in res_380_z0]); y380_z0 = np.array([r["success"] for r in res_380_z0])
c400_z0 = np.array([r["max_coverage"] for r in res_400_z0]); y400_z0 = np.array([r["success"] for r in res_400_z0])
exp2 = {
    "ep380_cov_stoch": float(c380_st.mean()), "ep380_cov_z0": float(c380_z0.mean()),
    "ep380_cov_pval": float(ttest_rel(c380_z0, c380_st).pvalue),
    "ep380_succ_stoch": float(y380_st.mean()), "ep380_succ_z0": float(y380_z0.mean()),
    "ep400_cov_stoch": float(c_ref_c.mean()), "ep400_cov_z0": float(c400_z0.mean()),
    "ep400_cov_pval": float(ttest_rel(c400_z0, c_ref_c).pvalue),
    "ep400_succ_stoch": float(y_ref_c.mean()), "ep400_succ_z0": float(y400_z0.mean()),
}

# --- EXP 3: Hardware-Realistic Partial Coupling ---
print("\\n[Exp 3] Partial Coupling under noisy resets (N=500)...")
exp3 = {}
res_380 = saved_a_runs["20ep (s1: 380 vs 400)"]
for sigma in [0.0, 2.0, 5.0, 10.0, 20.0]:
    bs = perturb_states(base_states, sigma, rng_seed=BASE_SEED + int(sigma * 100) + 7)
    rb_c = rollout_from_states(m_ref, st_ref, bs, noise_a)
    rb_s = rollout_from_states(m_ref, st_ref, bs, noise_b_ind)
    cc, cs = np.array([r["max_coverage"] for r in rb_c]), np.array([r["max_coverage"] for r in rb_s])
    yc, ys = np.array([r["success"] for r in rb_c], float), np.array([r["success"] for r in rb_s], float)
    dyn = analyze_dynamics([r["traj"] for r in res_380], [r["traj"] for r in rb_c])
    exp3[str(sigma)] = {
        "sigma_px": sigma, "T_couple": dyn["median_T_couple"],
        "cov_speedup_vs_ind": bootstrap_speedup_ci(c380_st, cs, cc, "independent"),
        "cov_speedup_vs_scene": bootstrap_speedup_ci(c380_st, cs, cc, "paired"),
        "bin_speedup_vs_ind": bootstrap_speedup_ci(y380_st.astype(float), ys, yc, "independent"),
        "scene_cov_speedup_vs_ind": bootstrap_speedup_ci(c380_st, cs, cs, "independent"),
    }

# --- EXP 4: Sequential Stopping ---
print("\\n[Exp 4] Anytime-Valid Sequential Stopping...")
exp4 = {}
rng_sh = np.random.default_rng(123)
for lbl in ["100ep (s1: 300 vs 400)", "200ep (s1: 200 vs 400)"]:
    ca = np.array([r["max_coverage"] for r in saved_a_runs[lbl]])
    ya = np.array([r["success"] for r in saved_a_runs[lbl]], float)
    # Independent synthetic pairing by random permutation of B
    perm_ind = rng_sh.permutation(N_PAIRS)
    exp4[lbl] = {
        "cov_ind": sequential_stopping_sim(ca - c_ref_s[perm_ind]),
        "cov_scene": sequential_stopping_sim(ca - c_ref_s),
        "cov_coupled": sequential_stopping_sim(ca - c_ref_c),
        "bin_ind": sequential_stopping_sim(ya - y_ref_s[perm_ind]),
        "bin_scene": sequential_stopping_sim(ya - y_ref_s),
        "bin_coupled": sequential_stopping_sim(ya - y_ref_c),
    }

all_res = {"N_pairs": N_PAIRS, "exp1_sweep": exp1, "exp2_zero_z": exp2, "exp3_partial": exp3, "exp4_sequential": exp4}
with open(RES_DIR / "gpu_suite_results.json", "w") as f:
    json.dump(all_res, f, indent=2)
print("Saved results to", RES_DIR / "gpu_suite_results.json")
""",
    ),
    (
        "code",
        """# Cell 7: Generate 4 Publication Figures, Print Markdown Summary, and Zip Deliverables
# Fig 1: Sweep (eps0, T_couple vs log(delta/eps0), Speedups)
labels = [k.split(" (")[0] for k in exp1]
eps0_c = [v["eps0_coupled"] for v in exp1.values()]
t_cp = [v["T_couple_coupled"] for v in exp1.values()]
sp_cov = [v["speedup_cov_vs_scene"]["point"] for v in exp1.values()]
sp_bin = [v["speedup_bin_vs_scene"]["point"] for v in exp1.values()]

fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
x = np.arange(len(labels)); w = 0.35
axes[0].bar(x - w/2, [v["eps0_indep_z"] for v in exp1.values()], w, label="Indep z", color="#DD8452")
axes[0].bar(x + w/2, eps0_c, w, label="Shared z", color="#4C72B0")
axes[0].set_xticks(x); axes[0].set_xticklabels(labels, rotation=15); axes[0].set_ylabel("eps_0 (px)"); axes[0].set_title("(A) Initial Action Alignment"); axes[0].legend(); axes[0].grid(axis="y", alpha=0.3)

log_r = [np.log(max(50.0 / max(e, 1e-3), 1.0)) for e in eps0_c]
for i in range(len(labels)):
    axes[1].scatter(log_r[i], t_cp[i], s=90, color="#C44E52" if "Cross" in labels[i] else "#4C72B0")
    axes[1].annotate(labels[i], (log_r[i], t_cp[i]), textcoords="offset points", xytext=(5, 4), fontsize=8)
axes[1].set_xlabel("log(delta / eps_0)"); axes[1].set_ylabel("Median T_couple (steps)"); axes[1].set_title("(B) Coupling Horizon vs Theory"); axes[1].grid(alpha=0.3)

axes[2].bar(x - w/2, sp_cov, w, label="Coverage", color="#4C72B0")
axes[2].bar(x + w/2, sp_bin, w, label="Strict Binary (>0.95)", color="#55A868")
axes[2].axhline(1.0, color="black", ls=":"); axes[2].set_xticks(x); axes[2].set_xticklabels(labels, rotation=15)
axes[2].set_ylabel("Speedup vs Scene-Paired CRN"); axes[2].set_title("(C) Variance Speedup (N=500)"); axes[2].legend(); axes[2].grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig(RES_DIR / "fig1_sweep.png", dpi=180); plt.close()

# Fig 2: Divergence curves
fig, ax = plt.subplots(figsize=(6.5, 4.2))
t_ax = np.arange(200)
for lbl, col in [("20ep (s1: 380 vs 400)", "#4C72B0"), ("100ep (s1: 300 vs 400)", "#55A868"), ("Cross-seed (s0 vs s1)", "#C44E52")]:
    ax.plot(t_ax, exp1[lbl]["curve_coupled"], label=f"Coupled: {lbl.split(' (')[0]}", color=col, lw=2)
ax.plot(t_ax, exp1["20ep (s1: 380 vs 400)"]["curve_scene"], label="Scene-Paired CRN", color="#DD8452", ls="--", lw=2)
ax.set_xlabel("Timestep t"); ax.set_ylabel("Median ||s_A(t) - s_B(t)|| (px)"); ax.set_title("Closed-Loop Trajectory Divergence (N=500)"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(RES_DIR / "fig2_divergence_contact.png", dpi=180); plt.close()

# Fig 3: Partial Coupling
sigs = [v["sigma_px"] for v in exp3.values()]
sp_p = [v["cov_speedup_vs_ind"]["point"] for v in exp3.values()]
lo_p = [v["cov_speedup_vs_ind"]["ci95_lo"] for v in exp3.values()]
hi_p = [v["cov_speedup_vs_ind"]["ci95_hi"] for v in exp3.values()]
sp_s = [v["scene_cov_speedup_vs_ind"]["point"] for v in exp3.values()]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].plot(sigs, sp_p, "-o", color="#4C72B0", lw=2, label="Partial Coupling (Shared z)")
axes[0].fill_between(sigs, lo_p, hi_p, color="#4C72B0", alpha=0.2, label="95% CI")
axes[0].plot(sigs, sp_s, "--s", color="#DD8452", lw=2, label="Noisy Scene-Paired")
axes[0].axhline(1.0, color="black", ls=":"); axes[0].set_xlabel("Reset Jitter sigma (px)"); axes[0].set_ylabel("Speedup vs Exact Indep"); axes[0].legend(); axes[0].grid(alpha=0.3)
axes[1].plot(sigs, [v["T_couple"] for v in exp3.values()], "-o", color="#55A868", lw=2)
axes[1].set_xlabel("Reset Jitter sigma (px)"); axes[1].set_ylabel("Median T_couple (steps)"); axes[1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig(RES_DIR / "fig3_partial_coupling.png", dpi=180); plt.close()

# Fig 4: Sequential Stopping
fig, ax = plt.subplots(figsize=(6.5, 4.2))
lbls4 = list(exp4.keys())
x4 = np.arange(len(lbls4)); w4 = 0.25
ax.bar(x4 - w4, [exp4[k]["cov_ind"]["median_trials"] for k in lbls4], w4, label="Independent", color="#8C8C8C")
ax.bar(x4,      [exp4[k]["cov_scene"]["median_trials"] for k in lbls4], w4, label="Scene-Paired", color="#DD8452")
ax.bar(x4 + w4, [exp4[k]["cov_coupled"]["median_trials"] for k in lbls4], w4, label="Fully Coupled", color="#4C72B0")
ax.set_xticks(x4); ax.set_xticklabels([k.split(" (")[0] for k in lbls4]); ax.set_ylabel("Median Trials to Decision (alpha=0.05)")
ax.set_title("Anytime-Valid Sequential Stopping"); ax.legend(); ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig(RES_DIR / "fig4_sequential_stopping.png", dpi=180); plt.close()

# Print Markdown Summary Table
print("\\n### GPU SUITE SUMMARY (N = 500)")
print("| Pair | pA / pB (>0.95) | eps0 (px) | T_couple | lam_free / lam_contact | Bin Speedup vs Scene [95% CI] | Cov Speedup vs Scene [95% CI] |")
print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
for k, v in exp1.items():
    sb, sc = v["speedup_bin_vs_scene"], v["speedup_cov_vs_scene"]
    print(f"| {k} | {v['p_a']:.2f}/{v['p_b']:.2f} | {v['eps0_coupled']:.2f} | {v['T_couple_coupled']:.1f} | {v['lambda_free']:.4f}/{v['lambda_contact']:.4f} | {sb['point']:.2f}x [{sb['ci95_lo']:.2f},{sb['ci95_hi']:.2f}] | {sc['point']:.2f}x [{sc['ci95_lo']:.2f},{sc['ci95_hi']:.2f}] |")

print("\\n### z = 0 Control:", json.dumps(exp2, indent=2))
print("\\n### Sequential Stopping:", json.dumps(exp4, indent=2))

# Zip everything for 1-click download
zip_path = Path("results_gpu.zip")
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

out = Path(__file__).parent / "coupled_rollouts_gpu.ipynb"
out.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print(f"Wrote {out} ({len(CELLS)} cells)")
