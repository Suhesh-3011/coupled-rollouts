"""Train Conditional Flow-Matching Policy on PushT low-dim demonstrations."""
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from policy import FlowMatchingPolicy, NormStats

ROOT = Path(__file__).parent
PARQUET_PATH = ROOT / "data" / "pusht_keypoints" / "data" / "chunk-000" / "file-000.parquet"
CKPT_DIR = ROOT / "checkpoints"


def load_pusht_windows(obs_horizon: int = 2, pred_horizon: int = 16):
    table = pq.read_table(PARQUET_PATH)
    data = table.to_pydict()

    env_states = np.asarray(data["observation.environment_state"], dtype=np.float32)  # (N, 16)
    agent_pos = np.asarray(data["observation.state"], dtype=np.float32)               # (N, 2)
    obs_all = np.concatenate([env_states, agent_pos], axis=-1)                        # (N, 18)
    act_all = np.asarray(data["action"], dtype=np.float32)                            # (N, 2)
    ep_ids = np.asarray(data["episode_index"], dtype=np.int64)

    stats = NormStats(
        obs_min=obs_all.min(axis=0),
        obs_max=obs_all.max(axis=0),
        act_min=act_all.min(axis=0),
        act_max=act_all.max(axis=0),
    )
    obs_norm = stats.norm_obs(obs_all)
    act_norm = stats.norm_act(act_all)

    obs_windows = []
    act_windows = []
    unique_eps = np.unique(ep_ids)
    for ep in unique_eps:
        idx = np.where(ep_ids == ep)[0]
        ep_obs = obs_norm[idx]
        ep_act = act_norm[idx]
        L = len(idx)
        for t in range(L):
            # Observation window: [t - obs_horizon + 1, ..., t], padded at start
            o_seq = []
            for k in range(t - obs_horizon + 1, t + 1):
                o_seq.append(ep_obs[max(0, k)])
            # Action window: [t, ..., t + pred_horizon - 1], padded at end
            a_seq = []
            for k in range(t, t + pred_horizon):
                a_seq.append(ep_act[min(L - 1, k)])
            obs_windows.append(np.concatenate(o_seq, axis=-1))
            act_windows.append(np.stack(a_seq, axis=0))

    obs_tensor = torch.from_numpy(np.asarray(obs_windows, dtype=np.float32))
    act_tensor = torch.from_numpy(np.asarray(act_windows, dtype=np.float32))
    return obs_tensor, act_tensor, stats


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float = 0.995):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p, alpha=1.0 - decay)


def save_ckpt(path: Path, ema_model: FlowMatchingPolicy, stats: NormStats, cfg: dict, epoch: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "ema_state_dict": ema_model.state_dict(),
            "norm_stats": stats.to_dict(),
            "config": cfg,
            "epoch": epoch,
        },
        path,
    )
    print(f"Saved checkpoint: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--save-epochs", type=int, nargs="+", default=[50, 120])
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--n-blocks", type=int, default=3)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    obs_horizon = 2
    pred_horizon = 16
    obs_tensor, act_tensor, stats = load_pusht_windows(obs_horizon, pred_horizon)
    N = len(obs_tensor)
    print(f"Loaded {N} windows | obs={tuple(obs_tensor.shape)} act={tuple(act_tensor.shape)}", flush=True)

    cfg = {
        "obs_dim": 18,
        "act_dim": 2,
        "obs_horizon": obs_horizon,
        "pred_horizon": pred_horizon,
        "hidden_dim": args.hidden_dim,
        "n_blocks": args.n_blocks,
        "seed": args.seed,
    }
    model = FlowMatchingPolicy(
        obs_dim=cfg["obs_dim"],
        act_dim=cfg["act_dim"],
        obs_horizon=obs_horizon,
        pred_horizon=pred_horizon,
        hidden_dim=args.hidden_dim,
        n_blocks=args.n_blocks,
    )
    ema_model = copy.deepcopy(model)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,} | seed={args.seed}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    t0 = time.time()
    bs = args.batch_size
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(N)
        total_loss = 0.0
        n_batches = 0
        for start in range(0, N - bs + 1, bs):
            idx = perm[start : start + bs]
            obs_b = obs_tensor[idx]
            act_b = act_tensor[idx]
            z = torch.randn_like(act_b)
            t = torch.rand(bs)
            t_view = t[:, None, None]
            x_t = (1.0 - t_view) * z + t_view * act_b
            v_target = act_b - z
            v_pred = model(x_t, t, obs_b)
            loss = F.mse_loss(v_pred, v_target)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            update_ema(ema_model, model, decay=0.995)

            total_loss += loss.item()
            n_batches += 1

        sched.step()
        if epoch == 1 or epoch % 20 == 0 or epoch in args.save_epochs:
            elapsed = time.time() - t0
            print(f"Epoch {epoch:3d}/{args.epochs} | loss={total_loss / n_batches:.5f} | {elapsed:.1f}s", flush=True)
        if epoch in args.save_epochs:
            save_ckpt(CKPT_DIR / f"flow_s{args.seed}_ep{epoch}.pt", ema_model, stats, cfg, epoch)


if __name__ == "__main__":
    main()
