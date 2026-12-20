"""Day-2 Experiment Suite: Checkpoint-Distance Sweep + Cross-Seed Breakdown Test.

Runs eval_coupled.run_comparison across:
  1. s1_ep110 vs s1_ep120 (very close, 10 epochs apart)
  2. s1_ep100 vs s1_ep120 (close, 20 epochs apart)
  3. s1_ep80  vs s1_ep120 (medium, 40 epochs apart)
  4. s0_ep120 vs s1_ep120 (cross-seed independent trainings)

Then generates a 3-panel summary figure (results/day2_summary.png) testing:
  (A) Initial action alignment eps0 (coupled vs indep z)
  (B) Coupling horizon T_couple vs log(delta / eps0)
  (C) Variance reduction speedup over Scene-Paired CRN
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eval_coupled import run_comparison

ROOT = Path(__file__).parent
CKPT = ROOT / "checkpoints"
RES = ROOT / "results"

PAIRS = [
    ("10ep (s1: 110 vs 120)", CKPT / "flow_s1_ep110.pt", CKPT / "flow_s1_ep120.pt", "s1_ep110_vs_ep120"),
    ("20ep (s1: 100 vs 120)", CKPT / "flow_s1_ep100.pt", CKPT / "flow_s1_ep120.pt", "s1_ep100_vs_ep120"),
    ("40ep (s1: 80 vs 120)",  CKPT / "flow_s1_ep80.pt",  CKPT / "flow_s1_ep120.pt", "s1_ep80_vs_ep120"),
    ("Cross-seed (s0 vs s1)", CKPT / "flow_s0_ep120.pt", CKPT / "flow_s1_ep120.pt", "s0_ep120_vs_s1_ep120"),
]


def plot_day2_summary(summaries: list[tuple[str, dict]], out_png: Path):
    labels = [s[0].split(" (")[0] for s in summaries]
    eps0_c = [s[1]["eps0_action_gap_coupled"] for s in summaries]
    eps0_i = [s[1]["eps0_action_gap_indep_z"] for s in summaries]
    t_coup = [s[1]["dynamics_coupled"]["median_T_couple"] for s in summaries]
    t_scene = [s[1]["dynamics_scene"]["median_T_couple"] for s in summaries]
    sp_r = [s[1]["speedup_reward_vs_scene"] for s in summaries]
    sp_85 = [s[1]["thresholds"]["0.85"]["speedup_vs_scene"] for s in summaries]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    x = np.arange(len(labels))
    w = 0.35

    # Panel A: Initial action gap eps_0
    axes[0].bar(x - w / 2, eps0_i, w, label="Indep z (Scene-Paired)", color="#DD8452")
    axes[0].bar(x + w / 2, eps0_c, w, label="Shared z (Coupled)", color="#4C72B0")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15)
    axes[0].set_ylabel("Median Initial Action Gap eps_0 (px)")
    axes[0].set_title("(A) Latent-to-Action Alignment")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    # Panel B: Coupling Horizon T_couple vs log(delta / eps_0)
    delta = 50.0
    log_ratio = [np.log(max(delta / max(e, 1e-3), 1.0)) for e in eps0_c]
    colors = ["#4C72B0", "#4C72B0", "#4C72B0", "#C44E52"]
    for i in range(len(labels)):
        axes[1].scatter(log_ratio[i], t_coup[i], s=90, color=colors[i], zorder=4)
        axes[1].annotate(labels[i], (log_ratio[i], t_coup[i]), textcoords="offset points", xytext=(6, 4), fontsize=8)
    # Also show scene-paired T_couple baseline
    axes[1].axhline(float(np.mean(t_scene)), color="#DD8452", ls="--", lw=1.5, label=f"Scene-Paired mean ({np.mean(t_scene):.1f})")
    axes[1].set_xlabel("log(delta / eps_0)  [delta = 50 px]")
    axes[1].set_ylabel("Median Coupling Horizon T_couple (steps)")
    axes[1].set_title("(B) Coupling Horizon vs Theory")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    # Panel C: Variance reduction speedup over Scene-Paired CRN
    axes[2].bar(x - w / 2, sp_r, w, label="Continuous Reward R", color="#4C72B0")
    axes[2].bar(x + w / 2, sp_85, w, label="Binary Success (R >= 0.85)", color="#55A868")
    axes[2].axhline(1.0, color="black", ls=":", lw=1.2)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=15)
    axes[2].set_ylabel("Speedup vs Scene-Paired CRN (higher = better)")
    axes[2].set_title("(C) Trial Speedup Beyond Scene Pairing")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"\nSaved Day-2 summary figure: {out_png}", flush=True)


def main():
    summaries = []
    for label, ckpt_a, ckpt_b, stem in PAIRS:
        print(f"\n================ {label} ================", flush=True)
        out_prefix = str(RES / stem)
        run_comparison(
            ckpt_a=str(ckpt_a),
            ckpt_b=str(ckpt_b),
            n_pairs=100,
            base_seed=10000,
            max_steps=300,
            n_ode_steps=10,
            out_prefix=out_prefix,
        )
        with open(f"{out_prefix}.json") as f:
            summaries.append((label, json.load(f)))

    # Save combined JSON and 3-panel plot
    with open(RES / "day2_summary.json", "w") as f:
        json.dump({label: s for label, s in summaries}, f, indent=2)
    plot_day2_summary(summaries, RES / "day2_summary.png")


if __name__ == "__main__":
    main()
