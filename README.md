# When and Why Latent Noise Coupling Reduces Closed-Loop Evaluation Variance of Generative Robot Policies

Code, results and LaTeX source for the paper **"Coupled Rollouts"**.

**Paper:** arXiv link coming soon (`arXiv:XXXX.XXXXX`) · [PDF in this repo](paper/main.pdf) · [LaTeX source](paper/main.tex)

## Overview

Across 28 state-based policy comparisons ($N = 500$ paired episodes each, 14,000 paired trials total) on 2D `PushT` and 3D 28-DoF `AdroitHandDoor-v1` covering ODE Flow Matching, 50-step Stochastic DDPM, DDIM ($\eta = 0$) controls, and deployment modifications, closed-loop variance reduction over Scene-Paired Common Random Numbers (CRN) tracks the normalized zero-rollout coupled action gap $\tilde{\varepsilon}_0 = \varepsilon_0 / \varepsilon_{\text{indep}} \in [0, 1]$, computed offline on ~100 cached initial states in under 0.1 s without environment rollouts (pooled Spearman $\rho = -0.934$, 6-suite cluster-bootstrap 95% CI $[-0.975, -0.885]$, per-suite $\rho \in [-1.00, -0.83]$), whereas the performance gap $|\Delta|$ shows weak partial rank correlation once $\tilde{\varepsilon}_0$ is fixed ($r = -0.249$).

Below an observed threshold $\tilde{\varepsilon}_0 \lesssim 0.25$ (nearby checkpoints, `INT8` quantization at 3.66×, smoothness fine-tuning at 2.95×), coupled trajectories stay aligned across the rollout horizon and yield 2.0×–7.9× continuous (up to 3.75× binary) variance reductions over CRN before decaying to ~1.0× as $\tilde{\varepsilon}_0 \to 1$. In multi-step Stochastic DDPM, sharing only the initial Gaussian draw $z_S$ gives no gain (0.96×–1.08×); the full per-chunk denoising RNG sequence must be coupled.

## Repository layout

| Path | What it is |
| --- | --- |
| `coupled_rollouts.py` | Standalone utility: per-chunk RNG coupling (`CoupledNoiseStream`), offline $\tilde{\varepsilon}_0$ estimate (`estimate_normalized_eps0`), Empirical-Bernstein sequential test. Depends only on NumPy. |
| `policy.py`, `train_pusht.py` | Flow-Matching policy and PushT training script (CPU-friendly). |
| `eval_coupled.py`, `eval_ot_coupled.py`, `eval_partial_coupling.py`, `run_day2_sweep.py` | Local $N = 100$ PushT evaluations: coupled vs CRN, OT-coupled cross-seed, partial coupling, checkpoint-distance sweep. |
| `coupled_rollouts_*_gpu.ipynb` | Self-contained $N = 500$ GPU notebooks (Colab) for the four experiment suites in the paper. |
| `build_*_notebook.py` | Scripts that generate the notebooks above. |
| `stats_check.py` | Statistical audit of all 28 comparisons; writes `results_gpu/stats_audit_report.json` and the $\tilde{\varepsilon}_0$ predictor figure. |
| `checkpoints/` | Small (~0.5 MB each) PushT Flow-Matching checkpoints used by the local $N = 100$ runs. |
| `results/` | Outputs of the local $N = 100$ runs (JSON + PNG). |
| `results_gpu/`, `results_ddpm_gpu/`, `results_phase3_3d_gpu/`, `results_phase4_controls_gpu/` | Outputs of the GPU notebooks: summary JSON, per-episode arrays (`.npz`) and figures. |
| `paper/` | LaTeX source (`main.tex`, `references.bib`, `main.bbl`), figures and compiled `main.pdf`. |

## Setup

Python 3.11 was used.

```bash
git clone https://github.com/Suhesh-3011/coupled-rollouts.git
cd coupled-rollouts
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
# Install PyTorch for your platform first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

### Data

Nothing large is stored in this repository; datasets are downloaded from their public sources.

- **PushT** (`lerobot/pusht_keypoints` on Hugging Face) for the local scripts:
  ```bash
  python download_data.py           # writes data/pusht_keypoints/
  ```
- **AdroitHandDoor** (`D4RL/door/human-v2` via Minari) is downloaded automatically by the phase 3 and phase 4 notebooks.

The GPU notebooks download their own data and train their own checkpoints, so they need nothing from this repository.

## Reproducing the results

### Paper figures and tables (N = 500, GPU)

Each notebook runs end to end on a single GPU (it was run on Google Colab), writes its results folder, and zips it. Open it in Colab or Jupyter and run all cells.

| Paper result | Notebook | Output folder in this repo |
| --- | --- | --- |
| Fig. 1–3: PushT Flow-Matching checkpoint sweep, divergence, partial coupling | `coupled_rollouts_gpu.ipynb` | `results_gpu/` |
| Fig. 4: PushT 50-step Stochastic DDPM sweep | `coupled_rollouts_ddpm_gpu.ipynb` | `results_ddpm_gpu/` |
| Fig. 5–6: 3D AdroitHandDoor sweep, divergence and partial coupling | `coupled_rollouts_phase3_3d_gpu.ipynb` | `results_phase3_3d_gpu/` |
| Fig. 7: deployment modifications (INT8, smoothness fine-tuning), real gaps, DDIM controls | `coupled_rollouts_phase4_controls_gpu.ipynb` | `results_phase4_controls_gpu/` |

The tables in the paper are read from the summary JSON files in those folders. To regenerate a notebook from its builder script:

```bash
python build_colab_notebook.py              # -> coupled_rollouts_gpu.ipynb
python build_ddpm_notebook.py               # -> coupled_rollouts_ddpm_gpu.ipynb
python build_phase3_3d_notebook.py          # -> coupled_rollouts_phase3_3d_gpu.ipynb
python build_phase4_controls_notebook.py    # -> coupled_rollouts_phase4_controls_gpu.ipynb
```

### Statistical audit and Fig. 8 (CPU, seconds)

Uses the committed result JSON files; no GPU or simulator needed.

```bash
python stats_check.py
# -> results_gpu/stats_audit_report.json
# -> results_phase4_controls_gpu/fig_universal_eps0_law.png  (paper Fig. 8)
```

### Local PushT runs (N = 100, CPU)

The checkpoints in `checkpoints/` are included, so you can skip training. To retrain them:

```bash
python train_pusht.py --seed 0 --epochs 120 --save-epochs 50 120
python train_pusht.py --seed 1 --epochs 120 --save-epochs 80 100 110 120
```

Evaluations (each writes `<out-prefix>.json` and `<out-prefix>.png`):

```bash
# Checkpoint-distance sweep + cross-seed breakdown -> results/s1_ep*_vs_ep120.*, results/s0_ep120_vs_s1_ep120.*, results/day2_summary.*
python run_day2_sweep.py

# Single coupled-vs-CRN comparison, e.g. results/s0_ep50_vs_ep120.*
python eval_coupled.py --ckpt-a checkpoints/flow_s0_ep50.pt --ckpt-b checkpoints/flow_s0_ep120.pt \
    --n-pairs 100 --out-prefix results/s0_ep50_vs_ep120

# 10-epoch verified comparison -> results/verified_10ep.json
python eval_coupled.py --ckpt-a checkpoints/flow_s1_ep110.pt --ckpt-b checkpoints/flow_s1_ep120.pt \
    --n-pairs 100 --out-prefix results/verified_10ep

# OT-coupled cross-seed comparison (K = 8) -> results/ot_cross_seed_k8.*
python eval_ot_coupled.py --ckpt-a checkpoints/flow_s0_ep120.pt --ckpt-b checkpoints/flow_s1_ep120.pt \
    --K 8 --out-prefix results/ot_cross_seed_k8

# Partial coupling sweep -> results/partial_coupling_10ep.*
python eval_partial_coupling.py --ckpt-a checkpoints/flow_s1_ep110.pt --ckpt-b checkpoints/flow_s1_ep120.pt \
    --out-prefix results/partial_coupling_10ep
```

### Using the coupling utility in your own evaluation

```python
from coupled_rollouts import CoupledNoiseStream, estimate_normalized_eps0

# Same stream_seed for policies A and B (with matched initial states) = fully coupled.
# Different stream_seed values = Scene-Paired CRN.
noise = CoupledNoiseStream(stream_seed=episode_id).sample_chunk_noise(
    chunk_idx=t, batch_size=1, sample_shape=(pred_horizon, act_dim))
```

Run `estimate_normalized_eps0` on ~100 cached initial observations before any rollouts: if $\tilde{\varepsilon}_0 \lesssim 0.25$, coupling is likely to give a large variance reduction over CRN.

### Building the paper

```bash
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Citation

If you use this code or results, please cite:

```bibtex
@article{s2026coupledrollouts,
  title   = {When and Why Latent Noise Coupling Reduces Closed-Loop Evaluation Variance of Generative Robot Policies},
  author  = {S, Suhesh},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## License

- **Code** (all `.py` and `.ipynb` files): [MIT License](LICENSE).
- **Paper, figures and other non-code content** (everything in `paper/`, plus the figures and result files): [Creative Commons Attribution 4.0 International (CC BY 4.0)](paper/LICENSE).
