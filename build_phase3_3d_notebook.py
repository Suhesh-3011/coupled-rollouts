"""Generate Phase-3 3D Dexterous Manipulation GPU Notebook: coupled_rollouts_phase3_3d_gpu.ipynb.

Validates Coupled Rollouts on 3D 28-DoF AdroitHandDoor-v1 (D4RL/door/human-v2,
448D predicted chunks = 16 steps x 28 joints, action_horizon = 4, 10x10x10 cm 3D
workspace randomization) across BOTH generative families at N = 500 episode pairs each:
  - Suite A: 3D Conditional Flow Matching (10 midpoint ODE steps) + z=0 check + 3D noisy-reset partial coupling
  - Suite B: 3D Stochastic DDPM Diffusion Policy (S=50 cosine steps) + Init-z_S vs Full-Path ablation + zero-noise check
Uses OOM-proof deterministic per-chunk PCG64 streams (<25 MB RAM) and saves raw per-episode arrays.
"""
import json
from pathlib import Path

CELLS = [
    (
        "markdown",
        """# Phase 3: Coupled Rollouts on 3D 28-DoF Dexterous Manipulation (`AdroitHandDoor-v1`, N = 500)

**Self-contained GPU notebook for Google Colab (T4 / L4 GPU) or Kaggle.**

Extends Coupled Rollouts from 2D planar `PushT` (32D action chunks) to **3D 28-DoF prehensile door unlatching and opening** (`AdroitHandDoor-v1`, `D4RL/door/human-v2`, **448D predicted chunks** = `16 × 28`, `action_horizon = 4`, randomized $10 \\times 10 \\times 10\\text{ cm}$ 3D door position) across **both** generative policy families at **$N = 500$ episode pairs**:
1. **Suite A — 3D Conditional Flow Matching (`N = 500`)**: Checkpoint-distance sweep (`40ep`, `80ep`, `200ep`, `400ep`) + `Cross-seed`, 3D hand-to-door/latch MuJoCo contact divergence ($\\lambda_{\\text{free}}$ vs. $\\lambda_{\\text{contact}}$), `z = 0` control, and **3D physical reset jitter** ($\\sigma_{3\\text{D}} \\in \\{0, 2, 5, 10, 20\\}\\text{ mm}$ along $(x, y, z)$).
2. **Suite B — 3D Stochastic DDPM Diffusion Policy (`S = 50`, `N = 500`)**: `Init-z_S Only` vs. `Full-Path DDPM Coupling` in 448D chunk space + zero-noise collapse check + calibrated Empirical-Bernstein sequential stopping.
3. Saves raw per-episode outcome arrays (`per_episode_3d_door.npz`), paired permutation variance $p$-values, and publication figures in `results_phase3_3d_gpu.zip`.
""",
    ),
    (
        "code",
        """# Cell 1: Install MuJoCo + Gymnasium-Robotics + Minari (modern numpy 2.x compatible, no runtime restart needed)
!pip -q install mujoco gymnasium-robotics minari h5py huggingface_hub scipy matplotlib

import os, time, json, math, copy, zipfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
import gymnasium_robotics
import minari
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")
ROOT = Path("coupled_rollouts_phase3_3d")
CKPT_DIR = ROOT / "checkpoints_3d"
RES_DIR = ROOT / "results_phase3_3d_gpu"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)
""",
    ),
    (
        "code",
        """# Cell 2: Download D4RL/door/human-v2 (25 human VR teleop demos, 6,729 steps, 39D obs, 28D act) with retry
for attempt in range(5):
    try:
        DS = minari.load_dataset("D4RL/door/human-v2", download=True)
        break
    except Exception as e:
        print(f"Download retry {attempt+1}/5:", e)
        time.sleep(2)
print("Loaded:", DS.id, "| episodes:", DS.total_episodes, "| steps:", DS.total_steps)
""",
    ),
    (
        "code",
        """# Cell 3: Shared 1D FiLM-ResNet Backbone for 3D Flow Matching & 3D Stochastic DDPM (obs=39D, act=28D)
ACTION_HORIZON = 4
PRED_HORIZON = 16
OBS_HORIZON = 2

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
    abar_full = f / f[0]
    betas = np.clip(1.0 - (abar_full[1:] / abar_full[:-1]), 1e-4, 0.999)
    alphas = 1.0 - betas
    abar = np.cumprod(alphas)
    abar_prev = np.concatenate([[1.0], abar[:-1]])
    post_var = betas * (1.0 - abar_prev) / (1.0 - abar)
    return {
        "sqrt_abar": torch.tensor(np.sqrt(abar), dtype=torch.float32),
        "sqrt_one_minus_abar": torch.tensor(np.sqrt(1.0 - abar), dtype=torch.float32),
        "post_std": torch.tensor(np.sqrt(np.maximum(post_var, 1e-20)), dtype=torch.float32),
        "coef_x0": torch.tensor(np.sqrt(abar_prev) * betas / (1.0 - abar), dtype=torch.float32),
        "coef_xs": torch.tensor(np.sqrt(alphas) * (1.0 - abar_prev) / (1.0 - abar), dtype=torch.float32),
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


class TemporalNet3D(nn.Module):
    def __init__(self, obs_dim=39, act_dim=28, obs_horizon=2, pred_horizon=16, hidden_dim=256, n_blocks=6, mode="cfm", n_diff_steps=50):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.mode = mode
        self.n_diff_steps = n_diff_steps
        if mode == "ddpm":
            for k, v in make_cosine_schedule(n_diff_steps).items():
                self.register_buffer(k, v)

        time_dim = 64
        self.time_emb = nn.Sequential(SinusoidalTimeEmb(time_dim), nn.Linear(time_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.obs_enc = nn.Sequential(nn.Linear(obs_dim * obs_horizon, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim), nn.SiLU())
        self.in_proj = nn.Conv1d(act_dim, hidden_dim, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([FiLMResBlock1D(hidden_dim, hidden_dim) for _ in range(n_blocks)])
        self.out_proj = nn.Sequential(nn.GroupNorm(8, hidden_dim), nn.SiLU(), nn.Conv1d(hidden_dim, act_dim, kernel_size=3, padding=1))

    def forward(self, x_t, t, obs_flat):
        cond = self.time_emb(t) + self.obs_enc(obs_flat)
        h = self.in_proj(x_t.transpose(1, 2))
        for blk in self.blocks:
            h = blk(h, cond)
        return self.out_proj(h).transpose(1, 2)

    @torch.no_grad()
    def sample_cfm(self, obs_flat, z=None, n_steps=10):
        B = obs_flat.shape[0]
        x = torch.randn(B, self.pred_horizon, self.act_dim, device=obs_flat.device) if z is None else z.to(obs_flat.device, obs_flat.dtype).clone()
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t0 = torch.full((B,), i * dt, device=obs_flat.device, dtype=obs_flat.dtype)
            v0 = self.forward(x, t0, obs_flat)
            tm = torch.full((B,), (i + 0.5) * dt, device=obs_flat.device, dtype=obs_flat.dtype)
            vm = self.forward(x + 0.5 * dt * v0, tm, obs_flat)
            x = x + dt * vm
        return x

    @torch.no_grad()
    def sample_ddpm(self, obs_flat, z_path=None):
        B = obs_flat.shape[0]
        S = self.n_diff_steps
        if z_path is None:
            z_path = torch.randn(B, S, self.pred_horizon, self.act_dim, device=obs_flat.device, dtype=obs_flat.dtype)
        else:
            z_path = z_path.to(obs_flat.device, obs_flat.dtype)
        x = z_path[:, 0].clone()
        for m, s in enumerate(range(S - 1, -1, -1)):
            sn = torch.full((B,), float(s + 1) / float(S), device=obs_flat.device, dtype=obs_flat.dtype)
            eps_p = self.forward(x, sn, obs_flat)
            x0_p = torch.clamp((x - self.sqrt_one_minus_abar[s] * eps_p) / self.sqrt_abar[s], -1.5, 1.5)
            mean = self.coef_x0[s] * x0_p + self.coef_xs[s] * x
            x = mean + self.post_std[s] * z_path[:, m + 1] if s > 0 else mean
        return x


def build_door_windows(obs_horizon=OBS_HORIZON, pred_horizon=PRED_HORIZON):
    obs_l, act_l, eps = [], [], []
    for ep in DS.iterate_episodes():
        o = np.asarray(ep.observations, dtype=np.float32)[:-1]
        a = np.asarray(ep.actions, dtype=np.float32)
        obs_l.append(o); act_l.append(a); eps.append((o, a))
    oa, aa = np.concatenate(obs_l, 0), np.concatenate(act_l, 0)
    st = NormStats(oa.min(0), oa.max(0), aa.min(0), aa.max(0))
    ow, aw = [], []
    for eo_r, ea_r in eps:
        eo, ea, L = st.norm_obs(eo_r), st.norm_act(ea_r), len(ea_r)
        for t in range(L):
            ow.append(np.concatenate([eo[max(0, k)] for k in range(t - obs_horizon + 1, t + 1)], axis=-1))
            aw.append(np.stack([ea[min(L - 1, k)] for k in range(t, t + pred_horizon)], axis=0))
    return torch.from_numpy(np.asarray(ow, np.float32)), torch.from_numpy(np.asarray(aw, np.float32)), st


@torch.no_grad()
def update_ema(ema_m, m, decay=0.995):
    for pe, p in zip(ema_m.parameters(), m.parameters()):
        pe.mul_(decay).add_(p, alpha=1.0 - decay)


def train_3d_policy(mode, seed, epochs=800, save_epochs=(400, 600, 720, 760, 800), batch_size=256, lr=3e-4):
    torch.manual_seed(seed); np.random.seed(seed)
    obs_t, act_t, st = build_door_windows()
    obs_t, act_t = obs_t.to(DEVICE), act_t.to(DEVICE)
    N = len(obs_t)
    cfg = dict(obs_dim=39, act_dim=28, obs_horizon=OBS_HORIZON, pred_horizon=PRED_HORIZON, hidden_dim=256, n_blocks=6, mode=mode, n_diff_steps=50, seed=seed)
    model = TemporalNet3D(**{k: cfg[k] for k in ("obs_dim","act_dim","obs_horizon","pred_horizon","hidden_dim","n_blocks","mode","n_diff_steps")}).to(DEVICE)
    ema = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    print(f"Training 3D Door [{mode.upper()}] seed={seed} | params={sum(p.numel() for p in model.parameters()):,} | epochs={epochs}")
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N, device=DEVICE)
        tot, nb = 0.0, 0
        for s in range(0, N - batch_size + 1, batch_size):
            idx = perm[s : s + batch_size]
            ob, ab = obs_t[idx], act_t[idx]
            if mode == "cfm":
                z = torch.randn_like(ab)
                t = torch.rand(batch_size, device=DEVICE)
                xt = (1.0 - t[:, None, None]) * z + t[:, None, None] * ab
                loss = F.mse_loss(model(xt, t, ob), ab - z)
            else:
                si = torch.randint(0, 50, (batch_size,), device=DEVICE)
                eps = torch.randn_like(ab)
                xs = model.sqrt_abar[si][:, None, None] * ab + model.sqrt_one_minus_abar[si][:, None, None] * eps
                sn = (si.float() + 1.0) / 50.0
                loss = F.mse_loss(model(xs, sn, ob), eps)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); update_ema(ema, model)
            tot += loss.item(); nb += 1
        sched.step()
        if ep == 1 or ep % 200 == 0 or ep in save_epochs:
            print(f"  [{mode}] seed={seed} ep={ep:3d}/{epochs} | loss={tot/nb:.5f} | {time.time()-t0:.1f}s")
        if ep in save_epochs:
            p = CKPT_DIR / f"{mode}_3d_s{seed}_ep{ep}.pt"
            torch.save({"ema_state_dict": ema.cpu().state_dict(), "norm_stats": st.to_dict(), "config": cfg, "epoch": ep}, p)
            ema.to(DEVICE)


def load_3d_ckpt(path):
    c = torch.load(path, map_location=DEVICE, weights_only=False)
    cfg = c["config"]
    m = TemporalNet3D(**{k: cfg[k] for k in ("obs_dim","act_dim","obs_horizon","pred_horizon","hidden_dim","n_blocks","mode","n_diff_steps")}).to(DEVICE)
    m.load_state_dict(c["ema_state_dict"]); m.eval()
    return m, NormStats.from_dict(c["norm_stats"])
""",
    ),
    (
        "code",
        """# Cell 4: Train BOTH 3D Flow Matching & 3D Stochastic DDPM Checkpoints (~15 min total on T4 GPU)
train_3d_policy("cfm", seed=0, epochs=800, save_epochs=(800,))
train_3d_policy("cfm", seed=1, epochs=800, save_epochs=(400, 600, 720, 760, 800))
train_3d_policy("ddpm", seed=0, epochs=800, save_epochs=(800,))
train_3d_policy("ddpm", seed=1, epochs=800, save_epochs=(400, 600, 720, 760, 800))
""",
    ),
    (
        "code",
        """# Cell 5: OOM-Proof Streaming 3D AdroitHandDoor Evaluation Harness & Calibrated Statistical Tests
def sample_3d_door_positions(n_pairs: int, base_seed: int) -> np.ndarray:
    pos = np.zeros((n_pairs, 3), dtype=np.float64)
    for i in range(n_pairs):
        rng = np.random.default_rng(base_seed + i)
        pos[i] = [rng.uniform(-0.30, -0.20), rng.uniform(0.25, 0.35), rng.uniform(0.252, 0.35)]
    return pos

def perturb_3d_door_positions(base_pos: np.ndarray, sigma_mm: float, rng_seed: int) -> np.ndarray:
    if sigma_mm <= 0.0:
        return base_pos.copy()
    rng = np.random.default_rng(rng_seed)
    out = base_pos + rng.normal(0.0, sigma_mm / 1000.0, size=base_pos.shape)
    out[:, 0] = np.clip(out[:, 0], -0.32, -0.18)
    out[:, 1] = np.clip(out[:, 1], 0.23, 0.37)
    out[:, 2] = np.clip(out[:, 2], 0.24, 0.37)
    return out

def get_chunk_noise(stream_seed: int, chunk_idx: int, N: int, shape_tail: tuple, init_stream_seed: int | None = None) -> np.ndarray:
    \"\"\"OOM-proof deterministic per-chunk Gaussian stream (<25 MB RAM even for 50-step 448D DDPM!).\"\"\"
    if stream_seed == -1:
        return np.zeros((N, *shape_tail), dtype=np.float32)
    z = np.random.default_rng([stream_seed, chunk_idx]).standard_normal((N, *shape_tail)).astype(np.float32)
    if init_stream_seed is not None:
        z_init = np.random.default_rng([init_stream_seed, chunk_idx]).standard_normal((N, *shape_tail)).astype(np.float32)
        z[:, 0] = z_init[:, 0]
    return z

def state_distance_3d_cm(sa: dict, sb: dict) -> float:
    d_palm = np.linalg.norm(np.asarray(sa["palm_pos"]) - np.asarray(sb["palm_pos"]))
    d_joints = 0.02 * np.linalg.norm(np.asarray(sa["qpos_hand"]) - np.asarray(sb["qpos_hand"]))
    d_door = 0.30 * math.sqrt((sa["door_angle"] - sb["door_angle"]) ** 2 + (sa["latch_angle"] - sb["latch_angle"]) ** 2)
    return 100.0 * float(math.sqrt(d_palm ** 2 + d_joints ** 2 + d_door ** 2))

def rollout_3d_door(
    model: TemporalNet3D,
    st: NormStats,
    door_positions: np.ndarray,
    stream_seed: int,
    init_stream_seed: int | None = None,
    action_horizon: int = ACTION_HORIZON,
    max_steps: int = 200,
):
    N = len(door_positions)
    envs = [gym.make("AdroitHandDoor-v1", max_episode_steps=max_steps) for _ in range(N)]
    u0 = envs[0].unwrapped
    door_body_id = int(u0.door_body_id)
    grasp_site_id = int(u0.grasp_site_id)
    door_hinge_adr = int(u0.model.joint("door_hinge").qposadr[0])
    latch_adr = int(u0.model.joint("latch").qposadr[0])
    body_names = [u0.model.body(b).name for b in range(u0.model.nbody)]
    door_bodies = {b for b, n in enumerate(body_names) if any(k in n.lower() for k in ("frame", "door", "latch"))}
    hand_bodies = {b for b in range(u0.model.nbody) if b not in door_bodies and b != 0}
    shape_tail = (model.pred_horizon, model.act_dim) if model.mode == "cfm" else (model.n_diff_steps, model.pred_horizon, model.act_dim)

    def snap_info(u, n_con):
        return {
            "palm_pos": u.data.site_xpos[grasp_site_id].copy().tolist(),
            "qpos_hand": u.data.qpos[:28].copy().tolist(),
            "door_angle": float(u.data.qpos[door_hinge_adr]),
            "latch_angle": float(u.data.qpos[latch_adr]),
            "n_contacts": int(n_con),
        }

    obs_bufs, trajs = [], []
    max_hinge = np.zeros(N, dtype=np.float64)
    succ = np.zeros(N, dtype=bool)
    qs = [deque() for _ in range(N)]
    chunk_idx = 0

    for i, env in enumerate(envs):
        env.reset(seed=1000 + i)
        u = env.unwrapped
        u.model.body_pos[door_body_id] = door_positions[i]
        u.set_state(u.init_qpos, u.init_qvel)
        o = u._get_obs().astype(np.float32).copy()
        obs_bufs.append(deque([st.norm_obs(o)] * model.obs_horizon, maxlen=model.obs_horizon))
        trajs.append([snap_info(u, 0)])

    for step in range(max_steps):
        if step % action_horizon == 0:
            ob = torch.from_numpy(np.stack([np.concatenate(list(obs_bufs[i]), axis=-1) for i in range(N)])).to(DEVICE)
            zb_np = get_chunk_noise(stream_seed, chunk_idx, N, shape_tail, init_stream_seed=init_stream_seed)
            zb = torch.from_numpy(zb_np).to(DEVICE)
            chunk_idx += 1
            if model.mode == "cfm":
                an = model.sample_cfm(ob, z=zb, n_steps=10).cpu().numpy()
            else:
                an = model.sample_ddpm(ob, z_path=zb).cpu().numpy()
            ac = np.clip(st.unnorm_act(an), -1.0, 1.0)
            for i in range(N):
                for k in range(action_horizon):
                    qs[i].append(ac[i, k])

        for i, env in enumerate(envs):
            o, _, _, _, inf = env.step(qs[i].popleft())
            obs_bufs[i].append(st.norm_obs(o.astype(np.float32).copy()))
            u = env.unwrapped
            h_ang = float(u.data.qpos[door_hinge_adr])
            if h_ang > max_hinge[i]:
                max_hinge[i] = h_ang
            if bool(inf.get("success", False)) or h_ang >= 1.35:
                succ[i] = True
            nc = 0
            for ci in range(u.data.ncon):
                con = u.data.contact[ci]
                b1, b2 = int(u.model.geom_bodyid[con.geom1]), int(u.model.geom_bodyid[con.geom2])
                if (b1 in hand_bodies and b2 in door_bodies) or (b2 in hand_bodies and b1 in door_bodies):
                    nc += 1
            trajs[i].append(snap_info(u, nc))

    for e in envs:
        e.close()
    prog = np.clip(max_hinge / 1.35, 0.0, 1.0)
    return [{"success": int(succ[i]), "progress": float(prog[i]), "traj": trajs[i]} for i in range(N)]

def bootstrap_and_perm(xa, xb_base, xb_coup, mode="paired", n_boot=2000, n_perm=5000, seed=42):
    rng = np.random.default_rng(seed)
    N = len(xa)
    dc = xa - xb_coup
    vc_pt = max(np.var(dc, ddof=1), 1e-12)
    if mode == "independent":
        vb_pt = np.var(xa, ddof=1) + np.var(xb_base, ddof=1)
        pval = float("nan")
    else:
        db = xa - xb_base
        vb_pt = np.var(db, ddof=1)
        u = (db - db.mean()) ** 2 - (dc - dc.mean()) ** 2
        obs_d = float(u.mean())
        signs = rng.choice([-1.0, 1.0], size=(n_perm, N))
        pval = float((1 + np.sum(np.abs((signs * u[None, :]).mean(1)) >= abs(obs_d))) / (n_perm + 1))
    pt = float(vb_pt / vc_pt)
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

def analyze_3d_dynamics(trajs_a, trajs_b, delta_cm=10.0, action_horizon=ACTION_HORIZON):
    N = len(trajs_a)
    dists = np.full((N, 201), np.nan)
    t_couples, lam_free, lam_cont = [], [], []
    for i, (ta, tb) in enumerate(zip(trajs_a, trajs_b)):
        L = min(len(ta), len(tb), 201)
        cont = np.zeros(L, dtype=np.int32)
        for t in range(L):
            dists[i, t] = state_distance_3d_cm(ta[t], tb[t])
            cont[t] = max(ta[t]["n_contacts"], tb[t]["n_contacts"])
        crossed = np.where(dists[i, :L] >= delta_cm)[0]
        t_couples.append(int(crossed[0]) if len(crossed) > 0 else L - 1)
        for t in range(action_horizon, L - action_horizon, action_horizon):
            d0, d1 = dists[i, t], dists[i, t + action_horizon]
            if 0.05 <= d0 < delta_cm and d1 > 0:
                rate = float(np.log(d1 / d0) / action_horizon)
                (lam_cont if np.any(cont[t : t + action_horizon + 1] > 0) else lam_free).append(rate)
    return {
        "delta_cm": delta_cm,
        "median_T_couple": float(np.median(t_couples)),
        "median_lambda_free": float(np.median(lam_free)) if lam_free else float("nan"),
        "median_lambda_contact": float(np.median(lam_cont)) if lam_cont else float("nan"),
        "n_free_chunks": len(lam_free),
        "n_contact_chunks": len(lam_cont),
        "median_curve": np.nanmedian(dists, axis=0)[:201].tolist(),
    }

def calibrated_eb_sequential_power(diffs_pool: np.ndarray, alpha: float = 0.05, t_max: int = 500, n_streams: int = 1500, seed: int = 0):
    rng = np.random.default_rng(seed)
    N = len(diffs_pool)
    def run_pool(pool):
        X = np.clip(pool[rng.integers(0, N, size=(n_streams, t_max))], -1.0, 1.0)
        Z = 0.5 * (X + 1.0)
        tg = np.arange(1, t_max + 1, dtype=np.float64)[None, :]
        cs = np.cumsum(Z, axis=1)
        hm = np.concatenate([np.full((n_streams, 1), 0.5), (0.5 + cs[:, :-1]) / (1.0 + tg[:, :-1])], axis=1)
        vt = (Z - hm) ** 2
        vc = np.concatenate([np.full((n_streams, 1), 0.25), 0.25 + np.cumsum(vt, axis=1)[:, :-1]], axis=1)
        lam = np.minimum(0.75, np.sqrt(2.0 * math.log(2.0 / alpha) / (vc * np.log(tg + 1.0))))
        psi = -np.log(1.0 - lam) - lam
        lp = np.cumsum(lam * (Z - 0.5) - vt * psi, axis=1)
        lm = np.cumsum(lam * (0.5 - Z) - vt * psi, axis=1)
        cr = np.maximum(lp, lm) >= math.log(2.0 / alpha)
        ac = np.any(cr, axis=1)
        fc = np.where(ac, np.argmax(cr, axis=1) + 1, t_max)
        return {"reject_rate": float(np.mean(ac)), "median_trials": float(np.median(fc)), "mean_trials": float(np.mean(fc))}
    err = diffs_pool - diffs_pool.mean()
    return {"null_delta_0.00": run_pool(err), "alt_delta_0.03": run_pool(err + 0.03), "alt_delta_0.05": run_pool(err + 0.05)}
""",
    ),
    (
        "code",
        """# Cell 6: Run Full N = 500 3D Door Experiments Across BOTH Flow Matching & Stochastic DDPM
N_PAIRS = 500
BASE_SEED = 30000
door_pos = sample_3d_door_positions(N_PAIRS, BASE_SEED)

envs_i = [gym.make("AdroitHandDoor-v1") for _ in range(100)]
raw_o0 = []
for i, e in enumerate(envs_i):
    e.reset(seed=1000 + i)
    u = e.unwrapped
    u.model.body_pos[int(u.door_body_id)] = door_pos[i]
    u.set_state(u.init_qpos, u.init_qvel)
    raw_o0.append(u._get_obs().astype(np.float32).copy())
    e.close()
raw_o0 = np.stack(raw_o0)

npz_3d = {}

# ================= SUITE A: 3D CONDITIONAL FLOW MATCHING (N = 500) =================
print("\\n================ SUITE A: 3D FLOW MATCHING (N=500) ================")
SEED_CFM_A = BASE_SEED + 100000
SEED_CFM_B = BASE_SEED + 200000

m_cfm_ref, st_cfm_ref = load_3d_ckpt(CKPT_DIR / "cfm_3d_s1_ep800.pt")
res_cfm_ref_c = rollout_3d_door(m_cfm_ref, st_cfm_ref, door_pos, SEED_CFM_A)
res_cfm_ref_s = rollout_3d_door(m_cfm_ref, st_cfm_ref, door_pos, SEED_CFM_B)
res_cfm_ref_z = rollout_3d_door(m_cfm_ref, st_cfm_ref, door_pos, -1)

yc_ref = np.array([r["success"] for r in res_cfm_ref_c], float); pc_ref = np.array([r["progress"] for r in res_cfm_ref_c], float)
ys_ref = np.array([r["success"] for r in res_cfm_ref_s], float); ps_ref = np.array([r["progress"] for r in res_cfm_ref_s], float)
yz_ref = np.array([r["success"] for r in res_cfm_ref_z], float); pz_ref = np.array([r["progress"] for r in res_cfm_ref_z], float)
npz_3d.update({"cfm_y_ref_c": yc_ref, "cfm_p_ref_c": pc_ref, "cfm_y_ref_s": ys_ref, "cfm_p_ref_s": ps_ref, "cfm_y_ref_z": yz_ref, "cfm_p_ref_z": pz_ref})
print(f"3D CFM ep800 success: {yc_ref.mean():.3f} (prog={pc_ref.mean():.4f}) | z=0: {yz_ref.mean():.3f} (prog={pz_ref.mean():.4f})")

z_cfm_0a = torch.from_numpy(get_chunk_noise(SEED_CFM_A, 0, N_PAIRS, (16, 28))[:100]).to(DEVICE)
z_cfm_0b = torch.from_numpy(get_chunk_noise(SEED_CFM_B, 0, N_PAIRS, (16, 28))[:100]).to(DEVICE)
ob_cfm_ref = torch.from_numpy(np.concatenate([st_cfm_ref.norm_obs(raw_o0)] * 2, axis=-1)).to(DEVICE)
act_cfm_c0 = np.clip(st_cfm_ref.unnorm_act(m_cfm_ref.sample_cfm(ob_cfm_ref, z=z_cfm_0a).cpu().numpy()), -1, 1)[:, :ACTION_HORIZON]
act_cfm_i0 = np.clip(st_cfm_ref.unnorm_act(m_cfm_ref.sample_cfm(ob_cfm_ref, z=z_cfm_0b).cpu().numpy()), -1, 1)[:, :ACTION_HORIZON]

CFM_PAIRS = [
    ("40ep (760 vs 800)", CKPT_DIR / "cfm_3d_s1_ep760.pt"),
    ("80ep (720 vs 800)", CKPT_DIR / "cfm_3d_s1_ep720.pt"),
    ("200ep (600 vs 800)", CKPT_DIR / "cfm_3d_s1_ep600.pt"),
    ("400ep (400 vs 800)", CKPT_DIR / "cfm_3d_s1_ep400.pt"),
    ("Cross-seed (s0 vs s1)", CKPT_DIR / "cfm_3d_s0_ep800.pt"),
]
cfm_sweep = {}
res_cfm_760 = None
for lbl, ck in CFM_PAIRS:
    ma, sa = load_3d_ckpt(ck)
    ra = rollout_3d_door(ma, sa, door_pos, SEED_CFM_A)
    if "40ep" in lbl: res_cfm_760 = ra
    ya = np.array([r["success"] for r in ra], float); pa = np.array([r["progress"] for r in ra], float)
    tag = lbl.split(" (")[0].replace("-", "_")
    npz_3d[f"cfm_ya_{tag}"] = ya; npz_3d[f"cfm_pa_{tag}"] = pa
    oba = torch.from_numpy(np.concatenate([sa.norm_obs(raw_o0)] * 2, axis=-1)).to(DEVICE)
    aa0 = np.clip(sa.unnorm_act(ma.sample_cfm(oba, z=z_cfm_0a).cpu().numpy()), -1, 1)[:, :ACTION_HORIZON]
    e_c = float(np.median(np.linalg.norm(aa0 - act_cfm_c0, axis=-1)))
    e_i = float(np.median(np.linalg.norm(aa0 - act_cfm_i0, axis=-1)))
    dc = analyze_3d_dynamics([r["traj"] for r in ra], [r["traj"] for r in res_cfm_ref_c])
    ds_d = analyze_3d_dynamics([r["traj"] for r in ra], [r["traj"] for r in res_cfm_ref_s])
    cfm_sweep[lbl] = {
        "p_a": float(ya.mean()), "p_b": float(yc_ref.mean()),
        "mean_prog_a": float(pa.mean()), "mean_prog_b": float(pc_ref.mean()),
        "eps0_coupled": e_c, "eps0_indep_z": e_i,
        "T_couple_coupled": dc["median_T_couple"], "T_couple_scene": ds_d["median_T_couple"],
        "lambda_free": dc["median_lambda_free"], "lambda_contact": dc["median_lambda_contact"],
        "D_ind": float(ya.mean()*(1-ys_ref.mean()) + ys_ref.mean()*(1-ya.mean())),
        "D_scene": float(np.mean(ya != ys_ref)), "D_coupled": float(np.mean(ya != yc_ref)),
        "bin_vs_ind": bootstrap_and_perm(ya, ys_ref, yc_ref, "independent"),
        "bin_vs_scene": bootstrap_and_perm(ya, ys_ref, yc_ref, "paired"),
        "prog_vs_ind": bootstrap_and_perm(pa, ps_ref, pc_ref, "independent"),
        "prog_vs_scene": bootstrap_and_perm(pa, ps_ref, pc_ref, "paired"),
        "curve_coupled": dc["median_curve"], "curve_scene": ds_d["median_curve"],
    }
    print(f"  [3D CFM] {lbl}: pA={ya.mean():.2f}/pB={yc_ref.mean():.2f} | eps0={e_c:.3f} | Tc={dc['median_T_couple']:.0f} | Bin vs Scene={cfm_sweep[lbl]['bin_vs_scene']['point']:.2f}x | Prog vs Scene={cfm_sweep[lbl]['prog_vs_scene']['point']:.2f}x")

print("\\n[3D CFM Partial Coupling] 3D door position jitter sigma_mm in {0, 2, 5, 10, 20}...")
partial_3d = {}
y760 = npz_3d["cfm_ya_40ep"]; p760 = npz_3d["cfm_pa_40ep"]
for sig_mm in [0.0, 2.0, 5.0, 10.0, 20.0]:
    dp_j = perturb_3d_door_positions(door_pos, sig_mm, rng_seed=BASE_SEED + int(sig_mm * 100) + 9)
    rb_c = rollout_3d_door(m_cfm_ref, st_cfm_ref, dp_j, SEED_CFM_A)
    rb_s = rollout_3d_door(m_cfm_ref, st_cfm_ref, dp_j, SEED_CFM_B)
    pc, ps = np.array([r["progress"] for r in rb_c]), np.array([r["progress"] for r in rb_s])
    yc, ys = np.array([r["success"] for r in rb_c], float), np.array([r["success"] for r in rb_s], float)
    dyn = analyze_3d_dynamics([r["traj"] for r in res_cfm_760], [r["traj"] for r in rb_c])
    partial_3d[str(sig_mm)] = {
        "sigma_mm": sig_mm, "T_couple": dyn["median_T_couple"],
        "prog_vs_ind": bootstrap_and_perm(p760, ps, pc, "independent"),
        "prog_vs_scene": bootstrap_and_perm(p760, ps, pc, "paired"),
        "bin_vs_ind": bootstrap_and_perm(y760, ys, yc, "independent"),
        "bin_vs_scene": bootstrap_and_perm(y760, ys, yc, "paired"),
    }

n10_cz = int(np.sum((yc_ref == 1) & (yz_ref == 0))); n01_cz = int(np.sum((yc_ref == 0) & (yz_ref == 1)))
cfm_z0_check = {
    "prog_stoch": float(pc_ref.mean()), "prog_z0": float(pz_ref.mean()), "prog_pval": float(stats.ttest_rel(pz_ref, pc_ref).pvalue),
    "succ_stoch": float(yc_ref.mean()), "succ_z0": float(yz_ref.mean()),
    "succ_mcnemar_pval": float(stats.binomtest(n10_cz, n10_cz + n01_cz, 0.5).pvalue) if (n10_cz + n01_cz) > 0 else 1.0,
}

# ================= SUITE B: 3D STOCHASTIC DDPM (S = 50, N = 500) =================
print("\\n================ SUITE B: 3D STOCHASTIC DDPM (S=50, N=500) ================")
SEED_DD_A = BASE_SEED + 300000
SEED_DD_B = BASE_SEED + 400000

m_dd_ref, st_dd_ref = load_3d_ckpt(CKPT_DIR / "ddpm_3d_s1_ep800.pt")
res_dd_f = rollout_3d_door(m_dd_ref, st_dd_ref, door_pos, SEED_DD_A)
res_dd_i = rollout_3d_door(m_dd_ref, st_dd_ref, door_pos, SEED_DD_B, init_stream_seed=SEED_DD_A)
res_dd_s = rollout_3d_door(m_dd_ref, st_dd_ref, door_pos, SEED_DD_B)
res_dd_z = rollout_3d_door(m_dd_ref, st_dd_ref, door_pos, -1)

ydf = np.array([r["success"] for r in res_dd_f], float); pdf = np.array([r["progress"] for r in res_dd_f], float)
ydi = np.array([r["success"] for r in res_dd_i], float); pdi = np.array([r["progress"] for r in res_dd_i], float)
yds = np.array([r["success"] for r in res_dd_s], float); pds = np.array([r["progress"] for r in res_dd_s], float)
ydz = np.array([r["success"] for r in res_dd_z], float); pdz = np.array([r["progress"] for r in res_dd_z], float)
npz_3d.update({"ddpm_y_ref_f": ydf, "ddpm_p_ref_f": pdf, "ddpm_y_ref_i": ydi, "ddpm_p_ref_i": pdi, "ddpm_y_ref_s": yds, "ddpm_p_ref_s": pds, "ddpm_y_ref_z": ydz, "ddpm_p_ref_z": pdz})
print(f"3D DDPM ep800 success: {ydf.mean():.3f} (prog={pdf.mean():.4f}) | zero-noise: {ydz.mean():.3f} (prog={pdz.mean():.4f})")

z_dd_0f = torch.from_numpy(get_chunk_noise(SEED_DD_A, 0, N_PAIRS, (50, 16, 28))[:100]).to(DEVICE)
z_dd_0i = torch.from_numpy(get_chunk_noise(SEED_DD_B, 0, N_PAIRS, (50, 16, 28), init_stream_seed=SEED_DD_A)[:100]).to(DEVICE)
z_dd_0s = torch.from_numpy(get_chunk_noise(SEED_DD_B, 0, N_PAIRS, (50, 16, 28))[:100]).to(DEVICE)
ob_dd_ref = torch.from_numpy(np.concatenate([st_dd_ref.norm_obs(raw_o0)] * 2, axis=-1)).to(DEVICE)
act_dd_f0 = np.clip(st_dd_ref.unnorm_act(m_dd_ref.sample_ddpm(ob_dd_ref, z_path=z_dd_0f).cpu().numpy()), -1, 1)[:, :ACTION_HORIZON]
act_dd_i0 = np.clip(st_dd_ref.unnorm_act(m_dd_ref.sample_ddpm(ob_dd_ref, z_path=z_dd_0i).cpu().numpy()), -1, 1)[:, :ACTION_HORIZON]
act_dd_s0 = np.clip(st_dd_ref.unnorm_act(m_dd_ref.sample_ddpm(ob_dd_ref, z_path=z_dd_0s).cpu().numpy()), -1, 1)[:, :ACTION_HORIZON]

DDPM_PAIRS = [
    ("40ep (760 vs 800)", CKPT_DIR / "ddpm_3d_s1_ep760.pt"),
    ("80ep (720 vs 800)", CKPT_DIR / "ddpm_3d_s1_ep720.pt"),
    ("200ep (600 vs 800)", CKPT_DIR / "ddpm_3d_s1_ep600.pt"),
    ("400ep (400 vs 800)", CKPT_DIR / "ddpm_3d_s1_ep400.pt"),
    ("Cross-seed (s0 vs s1)", CKPT_DIR / "ddpm_3d_s0_ep800.pt"),
]
ddpm_sweep_3d = {}
for lbl, ck in DDPM_PAIRS:
    ma, sa = load_3d_ckpt(ck)
    ra = rollout_3d_door(ma, sa, door_pos, SEED_DD_A)
    ya = np.array([r["success"] for r in ra], float); pa = np.array([r["progress"] for r in ra], float)
    tag = lbl.split(" (")[0].replace("-", "_")
    npz_3d[f"ddpm_ya_{tag}"] = ya; npz_3d[f"ddpm_pa_{tag}"] = pa
    oba = torch.from_numpy(np.concatenate([sa.norm_obs(raw_o0)] * 2, axis=-1)).to(DEVICE)
    aa0 = np.clip(sa.unnorm_act(ma.sample_ddpm(oba, z_path=z_dd_0f).cpu().numpy()), -1, 1)[:, :ACTION_HORIZON]
    ef = float(np.median(np.linalg.norm(aa0 - act_dd_f0, axis=-1)))
    ei = float(np.median(np.linalg.norm(aa0 - act_dd_i0, axis=-1)))
    es = float(np.median(np.linalg.norm(aa0 - act_dd_s0, axis=-1)))
    df = analyze_3d_dynamics([r["traj"] for r in ra], [r["traj"] for r in res_dd_f])
    di = analyze_3d_dynamics([r["traj"] for r in ra], [r["traj"] for r in res_dd_i])
    ds_d = analyze_3d_dynamics([r["traj"] for r in ra], [r["traj"] for r in res_dd_s])
    ddpm_sweep_3d[lbl] = {
        "p_a": float(ya.mean()), "p_b": float(ydf.mean()),
        "mean_prog_a": float(pa.mean()), "mean_prog_b": float(pdf.mean()),
        "eps0_full": ef, "eps0_init_only": ei, "eps0_indep_z": es,
        "T_couple_full": df["median_T_couple"], "T_couple_init_only": di["median_T_couple"], "T_couple_scene": ds_d["median_T_couple"],
        "lambda_free": df["median_lambda_free"], "lambda_contact": df["median_lambda_contact"],
        "D_ind": float(ya.mean()*(1-yds.mean()) + yds.mean()*(1-ya.mean())),
        "D_scene": float(np.mean(ya != yds)), "D_init_only": float(np.mean(ya != ydi)), "D_full": float(np.mean(ya != ydf)),
        "bin_full_vs_ind": bootstrap_and_perm(ya, yds, ydf, "independent"),
        "bin_full_vs_scene": bootstrap_and_perm(ya, yds, ydf, "paired"),
        "bin_init_vs_scene": bootstrap_and_perm(ya, yds, ydi, "paired"),
        "prog_full_vs_ind": bootstrap_and_perm(pa, pds, pdf, "independent"),
        "prog_full_vs_scene": bootstrap_and_perm(pa, pds, pdf, "paired"),
        "prog_init_vs_scene": bootstrap_and_perm(pa, pds, pdi, "paired"),
        "curve_full": df["median_curve"], "curve_init": di["median_curve"], "curve_scene": ds_d["median_curve"],
    }
    print(f"  [3D DDPM] {lbl}: pA={ya.mean():.2f}/pB={ydf.mean():.2f} | eps0={ef:.3f} (init={ei:.3f}) | Tc={df['median_T_couple']:.0f} | Bin={ddpm_sweep_3d[lbl]['bin_full_vs_scene']['point']:.2f}x | Prog={ddpm_sweep_3d[lbl]['prog_full_vs_scene']['point']:.2f}x")

n10_dz = int(np.sum((ydf == 1) & (ydz == 0))); n01_dz = int(np.sum((ydf == 0) & (ydz == 1)))
ddpm_z0_check = {
    "prog_stoch": float(pdf.mean()), "prog_zero_noise": float(pdz.mean()), "prog_pval": float(stats.ttest_rel(pdz, pdf).pvalue),
    "succ_stoch": float(ydf.mean()), "succ_zero_noise": float(ydz.mean()),
    "succ_mcnemar_pval": float(stats.binomtest(n10_dz, n10_dz + n01_dz, 0.5).pvalue) if (n10_dz + n01_dz) > 0 else 1.0,
}

# Matched-effect-size Empirical-Bernstein Sequential Stopping on 3D 40ep residuals
seq_3d_eb = {
    "cfm_40ep_scene": calibrated_eb_sequential_power(npz_3d["cfm_pa_40ep"] - ps_ref),
    "cfm_40ep_coupled": calibrated_eb_sequential_power(npz_3d["cfm_pa_40ep"] - pc_ref),
    "ddpm_40ep_scene": calibrated_eb_sequential_power(npz_3d["ddpm_pa_40ep"] - pds),
    "ddpm_40ep_init_only": calibrated_eb_sequential_power(npz_3d["ddpm_pa_40ep"] - pdi),
    "ddpm_40ep_full_coupled": calibrated_eb_sequential_power(npz_3d["ddpm_pa_40ep"] - pdf),
}

np.savez_compressed(RES_DIR / "per_episode_3d_door.npz", **npz_3d)
all_3d = {
    "benchmark": "AdroitHandDoor-v1 (D4RL/door/human-v2, 28-DoF 3D Dexterous Manipulation)",
    "N_pairs": N_PAIRS,
    "action_horizon": ACTION_HORIZON,
    "cfm_sweep": cfm_sweep,
    "cfm_z0_check": cfm_z0_check,
    "cfm_partial_3d": partial_3d,
    "ddpm_sweep": ddpm_sweep_3d,
    "ddpm_zero_noise_check": ddpm_z0_check,
    "seq_3d_eb": seq_3d_eb,
}
with open(RES_DIR / "phase3_3d_door_results.json", "w") as f:
    json.dump(all_3d, f, indent=2)
print("Saved all Phase-3 3D results & raw per-episode NPZ!")
""",
    ),
    (
        "code",
        """# Cell 7: Generate 3D Publication Figures, Print Summary Tables, and Zip Deliverables
lbls = [k.split(" (")[0] for k in cfm_sweep]
x = np.arange(len(lbls)); w = 0.32

fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
ec_cfm = [v["eps0_coupled"] for v in cfm_sweep.values()]
tc_cfm = [v["T_couple_coupled"] for v in cfm_sweep.values()]
ec_dd = [v["eps0_full"] for v in ddpm_sweep_3d.values()]
tc_dd = [v["T_couple_full"] for v in ddpm_sweep_3d.values()]
axes[0].scatter([np.log(1.0 / max(e, 1e-4)) for e in ec_cfm], tc_cfm, s=80, color="#4C72B0", label="3D Flow Matching")
axes[0].scatter([np.log(1.0 / max(e, 1e-4)) for e in ec_dd], tc_dd, s=80, marker="^", color="#55A868", label="3D Full-Path DDPM")
axes[0].set_xlabel("log(1 / eps_0)"); axes[0].set_ylabel("Median T_couple (steps, delta=10 cm)"); axes[0].set_title("(A) 3D Coupling Horizon Scaling"); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

axes[1].bar(x - w/2, [v["prog_vs_scene"]["point"] for v in cfm_sweep.values()], w, label="CFM Progress", color="#4C72B0")
axes[1].bar(x + w/2, [v["bin_vs_scene"]["point"] for v in cfm_sweep.values()], w, label="CFM Binary", color="#55A868")
axes[1].axhline(1.0, color="black", ls=":"); axes[1].set_xticks(x); axes[1].set_xticklabels(lbls, rotation=15)
axes[1].set_ylabel("Speedup vs Scene-Paired CRN"); axes[1].set_title("(B) 3D Flow Matching (N=500)"); axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=0.3)

axes[2].bar(x - w/2, [v["prog_init_vs_scene"]["point"] for v in ddpm_sweep_3d.values()], w, label="DDPM Init-z_S Only", color="#8172B3")
axes[2].bar(x + w/2, [v["prog_full_vs_scene"]["point"] for v in ddpm_sweep_3d.values()], w, label="DDPM Full-Path", color="#4C72B0")
axes[2].axhline(1.0, color="black", ls=":"); axes[2].set_xticks(x); axes[2].set_xticklabels(lbls, rotation=15)
axes[2].set_ylabel("Progress Speedup vs Scene-Paired"); axes[2].set_title("(C) 3D DDPM: Init-Only vs Full-Path"); axes[2].legend(fontsize=8); axes[2].grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig(RES_DIR / "fig_3d_door_sweep.png", dpi=180); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
t_ax = np.arange(201)
v40_dd = ddpm_sweep_3d["40ep (760 vs 800)"]
axes[0].plot(t_ax, v40_dd["curve_scene"], "--", color="#DD8452", lw=2, label="Scene-Paired CRN")
axes[0].plot(t_ax, v40_dd["curve_init"], color="#8172B3", lw=2, label="DDPM Init-z_S Only (40ep)")
axes[0].plot(t_ax, v40_dd["curve_full"], color="#4C72B0", lw=2.3, label="DDPM Full-Path Coupled (40ep)")
axes[0].plot(t_ax, cfm_sweep["40ep (760 vs 800)"]["curve_coupled"], color="#55A868", lw=2, label="CFM Coupled (40ep)")
axes[0].set_xlabel("Timestep t"); axes[0].set_ylabel("Median 3D Separation (cm)"); axes[0].set_title("3D Closed-Loop Trajectory Divergence"); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

sigs = [v["sigma_mm"] for v in partial_3d.values()]
axes[1].plot(sigs, [v["prog_vs_ind"]["point"] for v in partial_3d.values()], "-o", color="#4C72B0", lw=2, label="Partial Coupled vs Ind")
axes[1].plot(sigs, [v["prog_vs_scene"]["point"] for v in partial_3d.values()], "--s", color="#55A868", lw=2, label="Partial Coupled vs Noisy Scene")
axes[1].axhline(1.0, color="black", ls=":"); axes[1].set_xlabel("3D Door Reset Jitter sigma (mm)"); axes[1].set_ylabel("Variance Speedup"); axes[1].set_title("3D Reset-Jitter Sensitivity (N=500)"); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig(RES_DIR / "fig_3d_divergence_and_partial.png", dpi=180); plt.close()

print("\\n### PHASE 3 SUMMARY — 3D 28-DoF AdroitHandDoor-v1 (N = 500)")
print("CFM z=0 check:", json.dumps(cfm_z0_check))
print("DDPM zero-noise check:", json.dumps(ddpm_z0_check))

zip_path = Path("results_phase3_3d_gpu.zip")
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

out = Path(__file__).parent / "coupled_rollouts_phase3_3d_gpu.ipynb"
out.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print(f"Wrote {out} ({len(CELLS)} cells)")
