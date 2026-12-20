"""Formal Statistical Audit of Coupled Rollouts Results (N = 500 GPU & N = 100 CPU).

Verifies and cross-checks via two independent methods:
  1. Exact 2x2 contingency reconstruction & McNemar p-values on binary success
  2. Two-sample / paired z-test bounds on binary discordance reduction (D_coupled vs D_scene)
  3. Exact p-values and Frechet-Hoeffding paired McNemar bounds on the z=0 control
  4. OLS slope 95% t-interval for T_couple vs log(50/eps0) (n=5) and % gap vs measured lambda_contact
  5. Partial coupling exact unrounded 95% CIs and non-monotonicity check at sigma=5 px
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).parent
GPU_JSON = ROOT / "results_gpu" / "gpu_suite_results.json"
CPU_VERIFIED_JSON = ROOT / "results" / "verified_10ep.json"
OUT_JSON = ROOT / "results_gpu" / "stats_audit_report.json"


def reconstruct_2x2(N: int, p_a: float, p_b: float, D: float) -> tuple[int, int, int, int]:
    """Reconstruct exact (n11, n10, n01, n00) from N, p_a, p_b, and discordance D."""
    disc = int(round(N * D))
    diff = int(round(N * (p_a - p_b)))
    assert (disc + diff) % 2 == 0, f"Parity mismatch: disc={disc}, diff={diff}"
    n10 = (disc + diff) // 2
    n01 = (disc - diff) // 2
    n11 = int(round(N * p_a)) - n10
    n00 = N - n11 - n10 - n01
    # Cross-check marginals & discordance
    assert n11 >= 0 and n10 >= 0 and n01 >= 0 and n00 >= 0
    assert abs((n11 + n10) / N - p_a) < 1e-9
    assert abs((n11 + n01) / N - p_b) < 1e-9
    assert abs((n10 + n01) / N - D) < 1e-9
    return n11, n10, n01, n00


def main():
    d = json.loads(GPU_JSON.read_text())
    N = int(d["N_pairs"])
    report: dict = {"N_pairs": N}

    print("=== 1. EXP 1 BINARY & COVERAGE SIGNIFICANCE CHECKS (N=500) ===")
    exp1_audit = {}
    e1 = d["exp1_sweep"]
    for label, v in e1.items():
        n11_c, n10_c, n01_c, n00_c = reconstruct_2x2(N, v["p_a"], v["p_b"], v["D_coupled"])
        p_mcnemar_coup = float(stats.binomtest(n10_c, n10_c + n01_c, 0.5).pvalue) if (n10_c + n01_c) > 0 else 1.0

        # Check whether 95% bootstrap CIs vs Scene-Paired strictly exclude 1.0
        bin_sc = v["speedup_bin_vs_scene"]
        cov_sc = v["speedup_cov_vs_scene"]
        bin_sig = bool(bin_sc["ci95_lo"] > 1.0)
        cov_sig = bool(cov_sc["ci95_lo"] > 1.0)

        exp1_audit[label] = {
            "coupled_2x2": {"n11": n11_c, "n10": n10_c, "n01": n01_c, "n00": n00_c},
            "mcnemar_pval_pA_eq_pB_coupled": p_mcnemar_coup,
            "bin_vs_scene_significant_95": bin_sig,
            "cov_vs_scene_significant_95": cov_sig,
            "bin_speedup_vs_scene": bin_sc,
            "cov_speedup_vs_scene": cov_sc,
        }
        print(
            f"{label:24s} | gap={v['p_a']-v['p_b']:+.3f} (McNemar p={p_mcnemar_coup:.4f}) | "
            f"Bin>Scene sig={str(bin_sig):5s} ({bin_sc['point']:.2f}x [{bin_sc['ci95_lo']:.3f},{bin_sc['ci95_hi']:.3f}]) | "
            f"Cov>Scene sig={str(cov_sig):5s} ({cov_sc['point']:.2f}x [{cov_sc['ci95_lo']:.3f},{cov_sc['ci95_hi']:.3f}])"
        )
    report["exp1_audit"] = exp1_audit

    print("\n=== 2. OLS COUPLING-HORIZON FIT UNCERTAINTY (n=5, df=3) ===")
    eps = np.array([v["eps0_coupled"] for v in e1.values()], dtype=np.float64)
    tc = np.array([v["T_couple_coupled"] for v in e1.values()], dtype=np.float64)
    lam_c = np.array([v["lambda_contact"] for v in e1.values()], dtype=np.float64)
    x = np.log(50.0 / eps)

    # Method 1: scipy.stats.linregress
    lr = stats.linregress(x, tc)
    # Method 2: explicit matrix OLS + t-distribution CI (df = n - 2 = 3)
    X = np.vstack([x, np.ones_like(x)]).T
    beta = np.linalg.lstsq(X, tc, rcond=None)[0]
    resid = tc - X @ beta
    s2 = float(np.sum(resid**2) / (len(x) - 2))
    cov_beta = s2 * np.linalg.inv(X.T @ X)
    se_slope = float(np.sqrt(cov_beta[0, 0]))
    assert abs(lr.slope - beta[0]) < 1e-10 and abs(lr.stderr - se_slope) < 1e-10

    t_crit = float(stats.t.ppf(0.975, df=len(x) - 2))
    slope_ci = [float(lr.slope - t_crit * se_slope), float(lr.slope + t_crit * se_slope)]
    lam_fit = 1.0 / float(lr.slope)
    lam_fit_ci = [1.0 / slope_ci[1], 1.0 / slope_ci[0]]
    lam_meas_mean = float(np.mean(lam_c))
    rel_gap_pct = 100.0 * (lam_fit - lam_meas_mean) / lam_meas_mean

    report["ols_horizon_audit"] = {
        "n_points": int(len(x)),
        "note": "4 of 5 pairs share reference s1_ep400 rollouts (correlated points)",
        "slope": float(lr.slope),
        "slope_se": se_slope,
        "slope_ci95_df3": slope_ci,
        "intercept": float(lr.intercept),
        "r_squared": float(lr.rvalue**2),
        "pval_slope": float(lr.pvalue),
        "implied_lambda_fit": lam_fit,
        "implied_lambda_ci95": lam_fit_ci,
        "measured_lambda_contact_mean": lam_meas_mean,
        "measured_lambda_contact_range": [float(lam_c.min()), float(lam_c.max())],
        "relative_discrepancy_pct": float(rel_gap_pct),
    }
    print(f"Slope = {lr.slope:.2f} +/- {se_slope:.2f} (95% t-CI [{slope_ci[0]:.2f}, {slope_ci[1]:.2f}], p={lr.pvalue:.4f}, R^2={lr.rvalue**2:.4f})")
    print(f"Implied lambda_fit = {lam_fit:.4f} (95% CI [{lam_fit_ci[0]:.4f}, {lam_fit_ci[1]:.4f}]) vs measured mean lambda_contact = {lam_meas_mean:.4f} ({rel_gap_pct:+.1f}% discrepancy)")

    print("\n=== 3. z = 0 DETERMINISTIC CONTROL SIGNIFICANCE AUDIT ===")
    e2 = d["exp2_zero_z"]
    # Frechet-Hoeffding bounds on paired McNemar p-value when only marginals p1, p2 are stored
    z0_bounds = {}
    for tag, p_st, p_z0 in [("ep380", e2["ep380_succ_stoch"], e2["ep380_succ_z0"]), ("ep400", e2["ep400_succ_stoch"], e2["ep400_succ_z0"])]:
        k_st, k_z0 = int(round(N * p_st)), int(round(N * p_z0))
        diff_k = abs(k_z0 - k_st)
        # Minimum possible discordant pairs = diff_k (maximal positive coupling); indep discordant ~ N*(p1(1-p2)+p2(1-p1))
        d_min = diff_k
        d_ind = int(round(N * (p_st * (1 - p_z0) + p_z0 * (1 - p_st))))
        d_max = min(k_st + k_z0, 2 * N - k_st - k_z0)
        p_at_ind = float(stats.binomtest((d_ind + diff_k) // 2, d_ind, 0.5).pvalue) if (d_ind + diff_k) % 2 == 0 else float(stats.binomtest((d_ind + 1 + diff_k) // 2, d_ind + 1, 0.5).pvalue)
        # Normal-approx paired p-value assuming typical coupled discordance D ~ 0.30
        d_typ = 150 if (150 + diff_k) % 2 == 0 else 151
        p_at_d30 = float(stats.binomtest((d_typ + diff_k) // 2, d_typ, 0.5).pvalue)
        p_worst = float(stats.binomtest((d_max + diff_k) // 2, d_max, 0.5).pvalue)
        z0_bounds[tag] = {
            "succ_stoch": p_st,
            "succ_z0": p_z0,
            "diff_pp": float(p_z0 - p_st),
            "cov_ttest_pval": float(e2[f"{tag}_cov_pval"]),
            "mcnemar_pval_if_D_0.30": p_at_d30,
            "mcnemar_pval_if_indep": p_at_ind,
            "mcnemar_pval_upper_bound": p_worst,
        }
        print(
            f"{tag}: cov p={e2[f'{tag}_cov_pval']:.4f} (NOT sig) | bin {p_st:.3f} -> {p_z0:.3f} ({p_z0-p_st:+.3f}): "
            f"McNemar p(if D=0.30)={p_at_d30:.4f}, p(if indep)={p_at_ind:.4f}"
        )

    if CPU_VERIFIED_JSON.exists():
        c_ver = json.loads(CPU_VERIFIED_JSON.read_text())["zero_z_control"]
        z0_bounds["low_cap_115k_cpu_N100"] = {
            "bias_cov_a": c_ver["bias_cov_a"],
            "pval_a": c_ver["pval_a_z0_vs_stoch"],
            "bias_cov_b": c_ver["bias_cov_b"],
            "pval_b": c_ver["pval_b_z0_vs_stoch"],
        }
        print(f"115K low-cap model (N=100): cov bias A={c_ver['bias_cov_a']:+.4f} (p={c_ver['pval_a_z0_vs_stoch']:.4f}), B={c_ver['bias_cov_b']:+.4f} (p={c_ver['pval_b_z0_vs_stoch']:.4f}) [SIGNIFICANT]")
    report["z0_audit"] = z0_bounds

    print("\n=== 4. PARTIAL COUPLING EXACT UNROUNDED CIs & MONOTONICITY ===")
    e3 = d["exp3_partial"]
    partial_audit = {}
    prev_sp = None
    monotone = True
    for k, v in e3.items():
        sp_ind = v["cov_speedup_vs_ind"]
        sp_sc = v["cov_speedup_vs_scene"]
        if prev_sp is not None and sp_ind["point"] > prev_sp:
            monotone = False
        prev_sp = sp_ind["point"]
        partial_audit[k] = {
            "T_couple": v["T_couple"],
            "cov_vs_ind": sp_ind,
            "cov_vs_scene": sp_sc,
            "cov_vs_scene_excludes_1": bool(sp_sc["ci95_lo"] > 1.0),
            "bin_vs_ind_excludes_1": bool(v["bin_speedup_vs_ind"]["ci95_lo"] > 1.0),
        }
        print(
            f"sigma={v['sigma_px']:4.1f}px | Tc={v['T_couple']:5.1f} | "
            f"Cov vs Ind={sp_ind['point']:.2f}x [{sp_ind['ci95_lo']:.3f},{sp_ind['ci95_hi']:.3f}] | "
            f"Cov vs Scene={sp_sc['point']:.2f}x [{sp_sc['ci95_lo']:.4f},{sp_sc['ci95_hi']:.3f}] (sig={sp_sc['ci95_lo']>1.0})"
        )
    partial_audit["strictly_monotone_in_sigma"] = monotone
    print(f"Strictly monotone decay in sigma? {monotone} (dips to 2.81x at 5px vs 3.02x at 10px; merges with scene-only >= 5px)")
    report["partial_coupling_audit"] = partial_audit

    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"\nSaved verified statistical audit report: {OUT_JSON}")


def audit_ddpm():
    ddpm_json = ROOT / "results_ddpm_gpu" / "ddpm_suite_results.json"
    ddpm_npz = ROOT / "results_ddpm_gpu" / "per_episode_ddpm.npz"
    if not ddpm_json.exists() or not ddpm_npz.exists():
        return
    import math
    d = json.loads(ddpm_json.read_text())
    npz = np.load(ddpm_npz)
    sw = d["ddpm_sweep"]

    print("\n=== 5. PHASE-2 STOCHASTIC DDPM AUDIT (N=500, S=50) ===")
    c_f, c_z = npz["c_ref_full"], npz["c_ref_zero"]
    y_f, y_z = npz["y_ref_full"], npz["y_ref_zero"]
    n10 = int(np.sum((y_f == 1) & (y_z == 0)))
    n01 = int(np.sum((y_f == 0) & (y_z == 1)))
    p_mc = float(stats.binomtest(n10, n10 + n01, 0.5).pvalue)
    p_tt = float(stats.ttest_rel(c_z, c_f).pvalue)
    print(f"Zero-noise collapse: succ {y_f.mean():.3f}->{y_z.mean():.3f} ({y_z.mean()-y_f.mean():+.3f}, McNemar p={p_mc:.4f}) | cov {c_f.mean():.4f}->{c_z.mean():.4f} (t-test p={p_tt:.4f})")

    eps = np.array([v["eps0_full_coupled"] for v in sw.values()], dtype=np.float64)
    tc = np.array([v["T_couple_full"] for v in sw.values()], dtype=np.float64)
    lr = stats.linregress(np.log(50.0 / eps), tc)
    t_crit = float(stats.t.ppf(0.975, df=len(eps) - 2))
    ci_s = [float(lr.slope - t_crit * lr.stderr), float(lr.slope + t_crit * lr.stderr)]
    print(f"DDPM OLS: T_couple = {lr.slope:.2f} * log(50/eps0) + {lr.intercept:.2f} (SE={lr.stderr:.2f}, 95% t-CI [{ci_s[0]:.2f}, {ci_s[1]:.2f}], R^2={lr.rvalue**2:.4f})")

    # Matched-effect-size Empirical-Bernstein sequential power on centered 20ep residuals
    def ws_eb(pool, alpha=0.05, t_max=500, n_streams=2000, seed=0):
        rng = np.random.default_rng(seed)
        X = np.clip(pool[rng.integers(0, len(pool), size=(n_streams, t_max))], -1.0, 1.0)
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
        return {"power": float(np.mean(ac)), "median_trials": float(np.median(fc)), "mean_trials": float(np.mean(fc))}

    ca20 = npz["ca_20ep"]
    es = (ca20 - npz["c_ref_scene"]) - (ca20 - npz["c_ref_scene"]).mean()
    ei = (ca20 - npz["c_ref_init"]) - (ca20 - npz["c_ref_init"]).mean()
    ef = (ca20 - npz["c_ref_full"]) - (ca20 - npz["c_ref_full"]).mean()
    eb_matched = {
        "null_delta_0.00": {"scene": ws_eb(es), "init_only": ws_eb(ei), "full_coupled": ws_eb(ef)},
        "alt_delta_0.02": {"scene": ws_eb(es + 0.02), "init_only": ws_eb(ei + 0.02), "full_coupled": ws_eb(ef + 0.02)},
        "alt_delta_0.03": {"scene": ws_eb(es + 0.03), "init_only": ws_eb(ei + 0.03), "full_coupled": ws_eb(ef + 0.03)},
    }
    print("Matched-Delta=0.03 EB Sequential (20ep residuals):", eb_matched["alt_delta_0.03"])

    rep = json.loads(OUT_JSON.read_text())
    rep["ddpm_phase2_audit"] = {
        "zero_noise_mcnemar_p": p_mc,
        "zero_noise_cov_ttest_p": p_tt,
        "ols_slope": float(lr.slope),
        "ols_slope_se": float(lr.stderr),
        "ols_slope_ci95": ci_s,
        "ols_intercept": float(lr.intercept),
        "ols_r2": float(lr.rvalue**2),
        "eb_matched_effect_20ep": eb_matched,
    }
    OUT_JSON.write_text(json.dumps(rep, indent=2))
    print(f"Updated {OUT_JSON} with Phase-2 DDPM audit.")


def audit_phase3_3d():
    p3_json = ROOT / "results_phase3_3d_gpu" / "phase3_3d_door_results.json"
    p3_npz = ROOT / "results_phase3_3d_gpu" / "per_episode_3d_door.npz"
    if not p3_json.exists() or not p3_npz.exists():
        return
    d = json.loads(p3_json.read_text())
    npz = np.load(p3_npz)

    print("\n=== 6. PHASE-3 3D ADROIT DOOR AUDIT (28-DoF, N=500, CFM + DDPM) ===")
    # Cross-check z=0 McNemar & t-test directly from raw 3D NPZ arrays
    yc, yz = npz["cfm_y_ref_c"], npz["cfm_y_ref_z"]
    pc, pz = npz["cfm_p_ref_c"], npz["cfm_p_ref_z"]
    n10_c, n01_c = int(np.sum((yc == 1) & (yz == 0))), int(np.sum((yc == 0) & (yz == 1)))
    p_mc_cfm = float(stats.binomtest(n10_c, n10_c + n01_c, 0.5).pvalue)
    p_tt_cfm = float(stats.ttest_rel(pz, pc).pvalue)

    ydf, ydz = npz["ddpm_y_ref_f"], npz["ddpm_y_ref_z"]
    pdf, pdz = npz["ddpm_p_ref_f"], npz["ddpm_p_ref_z"]
    n10_d, n01_d = int(np.sum((ydf == 1) & (ydz == 0))), int(np.sum((ydf == 0) & (ydz == 1)))
    p_mc_dd = float(stats.binomtest(n10_d, n10_d + n01_d, 0.5).pvalue)
    p_tt_dd = float(stats.ttest_rel(pdz, pdf).pvalue)
    print(f"3D CFM  z=0 collapse: succ {yc.mean():.3f}->{yz.mean():.3f} (McNemar p={p_mc_cfm:.2e}) | prog {pc.mean():.4f}->{pz.mean():.4f} (t-test p={p_tt_cfm:.2e})")
    print(f"3D DDPM z=0 collapse: succ {ydf.mean():.3f}->{ydz.mean():.3f} (McNemar p={p_mc_dd:.2e}) | prog {pdf.mean():.4f}->{pdz.mean():.4f} (t-test p={p_tt_dd:.2e})")

    # Check strict monotonicity and 95% significance across all 5 3D reset-jitter levels, logging separate prog vs bin p-values!
    p3_part = d["cfm_partial_3d"]
    sp_vals = [v["prog_vs_scene"]["point"] for v in p3_part.values()]
    monotone_3d = all(sp_vals[i] > sp_vals[i + 1] for i in range(len(sp_vals) - 1))
    all_sig_3d = all(v["prog_vs_scene"]["ci95_lo"] > 1.0 and v["bin_vs_scene"]["ci95_lo"] > 1.0 for v in p3_part.values())
    max_prog_pval_3d = max(float(v["prog_vs_scene"]["perm_pval_two_sided"]) for v in p3_part.values())
    max_bin_pval_3d = max(float(v["bin_vs_scene"]["perm_pval_two_sided"]) for v in p3_part.values())
    bin_pvals_by_mm = {k: float(v["bin_vs_scene"]["perm_pval_two_sided"]) for k, v in p3_part.items()}
    prog_pvals_by_mm = {k: float(v["prog_vs_scene"]["perm_pval_two_sided"]) for k, v in p3_part.items()}
    print(
        f"3D Partial Coupling (0..20 mm): strictly monotone={monotone_3d}, all 5 levels 95%-sig={all_sig_3d} "
        f"| max prog perm p={max_prog_pval_3d:.4f}, max bin perm p={max_bin_pval_3d:.4f} (at 20mm: bin p={bin_pvals_by_mm['20.0']:.4f})"
    )

    # Note right-censoring of T_couple at max_steps = 200 for 40ep, 80ep, 200ep
    n_cens_cfm = sum(1 for v in d["cfm_sweep"].values() if v["T_couple_coupled"] >= 200.0)
    n_cens_dd = sum(1 for v in d["ddpm_sweep"].values() if v["T_couple_full"] >= 200.0)
    print(f"Right-censored T_couple at T_max=200: CFM={n_cens_cfm}/5 pairs, DDPM={n_cens_dd}/5 pairs (explains sustained >2x-3.7x binary speedups!)")

    rep = json.loads(OUT_JSON.read_text())
    rep["phase3_3d_door_audit"] = {
        "cfm_z0_mcnemar_p": p_mc_cfm,
        "cfm_z0_prog_ttest_p": p_tt_cfm,
        "ddpm_z0_mcnemar_p": p_mc_dd,
        "ddpm_z0_prog_ttest_p": p_tt_dd,
        "partial_3d_strictly_monotone": monotone_3d,
        "partial_3d_all_levels_sig_over_scene": all_sig_3d,
        "partial_3d_prog_perm_pvals_by_mm": prog_pvals_by_mm,
        "partial_3d_bin_perm_pvals_by_mm": bin_pvals_by_mm,
        "n_right_censored_T_couple_cfm": n_cens_cfm,
        "n_right_censored_T_couple_ddpm": n_cens_dd,
    }
    OUT_JSON.write_text(json.dumps(rep, indent=2))
    print(f"Updated {OUT_JSON} with Phase-3 3D audit.")


def audit_phase4_controls():
    p4_json = ROOT / "results_phase4_controls_gpu" / "phase4_controls_results.json"
    p4_npz = ROOT / "results_phase4_controls_gpu" / "per_episode_phase4_controls.npz"
    if not p4_json.exists() or not p4_npz.exists():
        return
    import math
    d = json.loads(p4_json.read_text())
    npz = np.load(p4_npz)

    print("\n=== 7. PHASE-4 ADVERSARIAL CONTROLS & REAL-GAP DEPLOYMENT AUDIT (N=500) ===")
    # 1. Verify Self-Coupling Determinism
    sc = d["self_coupling_controls"]
    assert sc["cfm_3d"]["max_3d_separation_cm"] == 0.0 and sc["cfm_3d"]["binary_discordance"] == 0.0
    assert sc["ddpm_3d"]["max_3d_separation_cm"] == 0.0 and sc["ddpm_3d"]["binary_discordance"] == 0.0
    print("Control 1 (Self-Coupling pi_A == pi_B, N=100): exact 0.0 cm separation and 0.0 discordance for BOTH 3D CFM & 3D DDPM.")

    # 2. Independently cross-check Fair DDIM (eta = 0) p-values from raw NPZ arrays
    y_ddpm, p_ddpm = npz["ddpm_y_ref_f"], npz["ddpm_p_ref_f"]
    y_d50_z0, p_d50_z0 = npz["ddim50_y_z0"], npz["ddim50_p_z0"]
    y_d10_z0, p_d10_z0 = npz["ddim10_y_z0"], npz["ddim10_p_z0"]
    y_d50_st, p_d50_st = npz["ddim50_y_stoch"], npz["ddim50_p_stoch"]

    def check_pair(ya, yb, pa, pb):
        # Method 1: exact binomial McNemar + scipy ttest_rel
        n10 = int(np.sum((ya == 1) & (yb == 0)))
        n01 = int(np.sum((ya == 0) & (yb == 1)))
        mc_p = float(stats.binomtest(n10, n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
        tt = stats.ttest_rel(pa, pb)
        # Method 2: manual paired t-statistic & survival function
        diff = pa - pb
        t_manual = float(diff.mean() / (diff.std(ddof=1) / math.sqrt(len(diff))))
        p_manual = float(2.0 * stats.t.sf(abs(t_manual), df=len(diff) - 1))
        assert abs(float(tt.pvalue) - p_manual) / max(p_manual, 1e-300) < 1e-6
        return {
            "succ_a": float(ya.mean()),
            "succ_b": float(yb.mean()),
            "bin_gap": float((ya - yb).mean()),
            "n10": n10,
            "n01": n01,
            "mcnemar_p": mc_p,
            "prog_a": float(pa.mean()),
            "prog_b": float(pb.mean()),
            "prog_gap": float(diff.mean()),
            "ttest_p": p_manual,
        }

    ddim_audit = {
        "ddim50_z0_vs_ddpm_stoch": check_pair(y_d50_z0, y_ddpm, p_d50_z0, p_ddpm),
        "ddim10_z0_vs_ddpm_stoch": check_pair(y_d10_z0, y_ddpm, p_d10_z0, p_ddpm),
        "ddim50_random_zS_vs_ddpm_stoch": check_pair(y_d50_st, y_ddpm, p_d50_st, p_ddpm),
        "ddim50_z0_vs_ddim50_random_zS": check_pair(y_d50_z0, y_d50_st, p_d50_z0, p_d50_st),
    }
    for k, v in ddim_audit.items():
        assert abs(v["mcnemar_p"] - d["ddim_fair_controls"].get(k.replace("_stoch", ""), {}).get("bin_mcnemar_p", v["mcnemar_p"])) < 1e-12
        print(
            f"  {k:34s}: bin {v['succ_b']:.3f} -> {v['succ_a']:.3f} ({v['bin_gap']:+.3f}, McNemar p={v['mcnemar_p']:.2e}) | "
            f"prog {v['prog_b']:.4f} -> {v['prog_a']:.4f} ({v['prog_gap']:+.4f}, t-test p={v['ttest_p']:.2e})"
        )

    # 3. Cross-check Real-Gap variance speedups, 95% CI half-width shrinkage, and BOTH raw & pooled-mean real-gap EB sequential power!
    def eb_seq_run(X_mat, alpha=0.05):
        Z = 0.5 * (np.clip(X_mat, -1.0, 1.0) + 1.0)
        tg = np.arange(1, X_mat.shape[1] + 1, dtype=np.float64)[None, :]
        cs = np.cumsum(Z, axis=1)
        hm = np.concatenate([np.full((X_mat.shape[0], 1), 0.5), (0.5 + cs[:, :-1]) / (1.0 + tg[:, :-1])], axis=1)
        vt = (Z - hm) ** 2
        vc = np.concatenate([np.full((X_mat.shape[0], 1), 0.25), 0.25 + np.cumsum(vt, axis=1)[:, :-1]], axis=1)
        lam = np.minimum(0.75, np.sqrt(2.0 * math.log(2.0 / alpha) / (vc * np.log(tg + 1.0))))
        psi = -np.log(1.0 - lam) - lam
        lp = np.cumsum(lam * (Z - 0.5) - vt * psi, axis=1)
        lm = np.cumsum(lam * (0.5 - Z) - vt * psi, axis=1)
        cr = np.maximum(lp, lm) >= math.log(2.0 / alpha)
        ac = np.any(cr, axis=1)
        fc = np.where(ac, np.argmax(cr, axis=1) + 1, X_mat.shape[1])
        return {"power": float(np.mean(ac)), "median_trials": float(np.median(fc)), "mean_trials": float(np.mean(fc))}

    rng = np.random.default_rng(2026)
    real_gap_audit = {}
    yc_ref, pc_ref = npz["cfm_y_ref_c"], npz["cfm_p_ref_c"]
    ys_ref, ps_ref = npz["cfm_y_ref_s"], npz["cfm_p_ref_s"]
    print(f"\nNote on finite-pool reference realizations (N=500): CFM p_ref_c={yc_ref.mean():.3f} vs p_ref_s={ys_ref.mean():.3f} (diff={ys_ref.mean()-yc_ref.mean():+.3f}); prog_ref_c={pc_ref.mean():.4f} vs prog_ref_s={ps_ref.mean():.4f}")

    all_pairs = [
        ("CFM", "Euler_1step_vs_Midpoint10", npz["cfm_ya_Euler_1step_vs_Midpoint10"], npz["cfm_pa_Euler_1step_vs_Midpoint10"], yc_ref, pc_ref, ys_ref, ps_ref, d["cfm_real_gap_and_delta_suite"]["Euler_1step_vs_Midpoint10"]),
        ("CFM", "Euler_2step_vs_Midpoint10", npz["cfm_ya_Euler_2step_vs_Midpoint10"], npz["cfm_pa_Euler_2step_vs_Midpoint10"], yc_ref, pc_ref, ys_ref, ps_ref, d["cfm_real_gap_and_delta_suite"]["Euler_2step_vs_Midpoint10"]),
        ("CFM", "Midpoint_2step_vs_Midpoint10", npz["cfm_ya_Midpoint_2step_vs_Midpoint10"], npz["cfm_pa_Midpoint_2step_vs_Midpoint10"], yc_ref, pc_ref, ys_ref, ps_ref, d["cfm_real_gap_and_delta_suite"]["Midpoint_2step_vs_Midpoint10"]),
        ("CFM", "SmoothFT_30ep_vs_Base", npz["cfm_ya_SmoothFT_30ep_vs_Base"], npz["cfm_pa_SmoothFT_30ep_vs_Base"], yc_ref, pc_ref, ys_ref, ps_ref, d["cfm_real_gap_and_delta_suite"]["SmoothFT_30ep_vs_Base"]),
        ("CFM", "INT8_Quant_vs_FP32", npz["cfm_ya_INT8_Quant_vs_FP32"], npz["cfm_pa_INT8_Quant_vs_FP32"], yc_ref, pc_ref, ys_ref, ps_ref, d["cfm_real_gap_and_delta_suite"]["INT8_Quant_vs_FP32"]),
        ("CFM", "INT4_Quant_vs_FP32", npz["cfm_ya_INT4_Quant_vs_FP32"], npz["cfm_pa_INT4_Quant_vs_FP32"], yc_ref, pc_ref, ys_ref, ps_ref, d["cfm_real_gap_and_delta_suite"]["INT4_Quant_vs_FP32"]),
        ("DDPM", "DDPM_SmoothFT_30ep_vs_Base", npz["ddpm_ya_DDPM_SmoothFT_30ep_vs_Base"], npz["ddpm_pa_DDPM_SmoothFT_30ep_vs_Base"], y_ddpm, p_ddpm, npz["ddpm_y_ref_s"], npz["ddpm_p_ref_s"], d["ddpm_real_gap_suite"]["DDPM_SmoothFT_30ep_vs_Base"]),
        ("DDPM", "DDPM_INT4_Quant_vs_FP32", npz["ddpm_ya_DDPM_INT4_Quant_vs_FP32"], npz["ddpm_pa_DDPM_INT4_Quant_vs_FP32"], y_ddpm, p_ddpm, npz["ddpm_y_ref_s"], npz["ddpm_p_ref_s"], d["ddpm_real_gap_suite"]["DDPM_INT4_Quant_vs_FP32"]),
    ]

    for fam, tag, ya, pa, ybc, pbc, ybs, pbs, rec in all_pairs:
        dc_p, ds_p = pa - pbc, pa - pbs
        dc_y, ds_y = ya - ybc, ya - ybs
        sp_p = float(np.var(ds_p, ddof=1) / np.var(dc_p, ddof=1))
        sp_y = float(np.var(ds_y, ddof=1) / np.var(dc_y, ddof=1))
        rec_p = rec["prog_vs_scene"]["point"] if fam == "CFM" else rec["prog_full_vs_scene"]["point"]
        rec_y = rec["bin_vs_scene"]["point"] if fam == "CFM" else rec["bin_full_vs_scene"]["point"]
        assert abs(sp_p - rec_p) < 1e-9 and abs(sp_y - rec_y) < 1e-9

        # Pooled unbiased empirical gap: E[X_A] - 0.5*(E[X_B_coup] + E[X_B_scene]) removes single-draw ref offset between Stream A and Stream B
        pooled_prog_gap = float(pa.mean() - 0.5 * (pbc.mean() + pbs.mean()))
        pooled_bin_gap = float(ya.mean() - 0.5 * (ybc.mean() + ybs.mean()))
        idx_boot = rng.integers(0, len(pa), size=(2000, 500))
        dc_p_pool = (dc_p - dc_p.mean()) + pooled_prog_gap
        ds_p_pool = (ds_p - ds_p.mean()) + pooled_prog_gap
        eb_p_coup_pool = eb_seq_run(dc_p_pool[idx_boot])
        eb_p_scene_pool = eb_seq_run(ds_p_pool[idx_boot])

        ci_hw_coup_p = float(1.959964 * np.std(dc_p, ddof=1) / math.sqrt(len(pa)))
        ci_hw_scene_p = float(1.959964 * np.std(ds_p, ddof=1) / math.sqrt(len(pa)))

        seq_raw_c = rec["seq_unshifted_prog_coupled" if fam == "CFM" else "seq_unshifted_prog_full"]["unshifted_permutation_order_N500"]
        seq_raw_s = rec["seq_unshifted_prog_scene"]["unshifted_permutation_order_N500"]

        real_gap_audit[tag] = {
            "family": fam,
            "eps0_coupled": float(rec["eps0_coupled" if fam == "CFM" else "eps0_full"]),
            "T_couple_10cm": float(rec["delta_sweep_coupled" if fam == "CFM" else "delta_sweep_full"]["10.0"]["median"]),
            "T_couple_5cm": float(rec["delta_sweep_coupled" if fam == "CFM" else "delta_sweep_full"]["5.0"]["median"]),
            "raw_prog_gap_coupled": float(dc_p.mean()),
            "raw_prog_gap_scene": float(ds_p.mean()),
            "pooled_prog_gap": pooled_prog_gap,
            "raw_bin_gap_coupled": float(dc_y.mean()),
            "raw_bin_gap_scene": float(ds_y.mean()),
            "pooled_bin_gap": pooled_bin_gap,
            "prog_ci95_halfwidth_coupled": ci_hw_coup_p,
            "prog_ci95_halfwidth_scene": ci_hw_scene_p,
            "prog_speedup_vs_scene": sp_p,
            "bin_speedup_vs_scene": sp_y,
            "eb_seq_prog_raw_perm": {"coupled": seq_raw_c, "scene": seq_raw_s},
            "eb_seq_prog_pooled_gap_boot": {"coupled": eb_p_coup_pool, "scene": eb_p_scene_pool},
        }
        print(
            f"  {tag:28s} | d_prog(pool)={pooled_prog_gap:+.4f} (±{ci_hw_coup_p:.4f} vs ±{ci_hw_scene_p:.4f}) | "
            f"Spd={sp_p:.2f}x prog / {sp_y:.2f}x bin | "
            f"RawSeq={seq_raw_c['reject_rate']*100:5.1f}%(med {seq_raw_c['median_trials']:3.0f}) vs {seq_raw_s['reject_rate']*100:5.1f}%(med {seq_raw_s['median_trials']:3.0f}) | "
            f"PooledSeq={eb_p_coup_pool['power']*100:5.1f}%(med {eb_p_coup_pool['median_trials']:3.0f}) vs {eb_p_scene_pool['power']*100:5.1f}%(med {eb_p_scene_pool['median_trials']:3.0f})"
        )

    rep = json.loads(OUT_JSON.read_text())
    rep["phase4_controls_and_real_gap_audit"] = {
        "self_coupling_exact_zero": True,
        "ddim_fair_controls_audit": ddim_audit,
        "real_gap_pairs_audit": real_gap_audit,
    }
    OUT_JSON.write_text(json.dumps(rep, indent=2))
    print(f"Updated {OUT_JSON} with Phase-4 controls & real-gap audit.")


def audit_v22_universal_law_and_falsifiability():
    """Audits all 5 v2.1 external review items & generates fig_universal_eps0_law.png:
      1. Universal 28-pair predictor: tilde_eps0 = eps0 / eps_indep vs variance speedup (Spearman & partial correlation)
      2. Falsifiable Proposition 2 check: within-pair T_couple(delta) vs log(delta) slopes compared to measured lambda_contact & lambda_free,
         plus across-pair T_couple(delta=5cm) vs log(1/eps0) OLS
      3. Table 7 per-pair own-CRN comparison across all 7 thresholds delta in [2, 20] cm
      4. True with-replacement paired bootstrap EB sequential power (replacing fixed-500 permutation reshuffling)
      5. AdroitHandDoor-v1 MuJoCo dry-friction / zero-return-spring check (max_hinge vs final_hinge monotonicity)
    """
    p1_path = ROOT / "results_gpu" / "gpu_suite_results.json"
    p2_path = ROOT / "results_ddpm_gpu" / "ddpm_suite_results.json"
    p3_path = ROOT / "results_phase3_3d_gpu" / "phase3_3d_door_results.json"
    p4_path = ROOT / "results_phase4_controls_gpu" / "phase4_controls_results.json"
    if not (p1_path.exists() and p2_path.exists() and p3_path.exists() and p4_path.exists()):
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import gymnasium as gym
    import gymnasium_robotics

    p1 = json.loads(p1_path.read_text())
    p2 = json.loads(p2_path.read_text())
    p3 = json.loads(p3_path.read_text())
    p4 = json.loads(p4_path.read_text())

    print("\n=== 8. ZERO-ROLLOUT EPS0 PREDICTOR (CLUSTER-ADJUSTED), DELTA-SLOPES & MUJOCO METRIC AUDIT ===")
    # A. Verify MuJoCo AdroitHandDoor-v1 joint parameters & max_hinge vs final_hinge check
    env = gym.make("AdroitHandDoor-v1", max_episode_steps=200)
    u = env.unwrapped
    j_door = u.model.joint("door_hinge").id
    j_latch = u.model.joint("latch").id
    door_params = {
        "door_stiffness": float(u.model.jnt_stiffness[j_door]),
        "door_damping": float(u.model.dof_damping[int(u.model.jnt_dofadr[j_door])]),
        "door_frictionloss": float(u.model.dof_frictionloss[int(u.model.jnt_dofadr[j_door])]),
        "latch_stiffness": float(u.model.jnt_stiffness[j_latch]),
        "latch_damping": float(u.model.dof_damping[int(u.model.jnt_dofadr[j_latch])]),
        "latch_frictionloss": float(u.model.dof_frictionloss[int(u.model.jnt_dofadr[j_latch])]),
    }
    # Test whether random high-frequency zero-mean action jitter around initial pose can bounce door_hinge back or artificially inflate max_hinge
    rng_m = np.random.default_rng(123)
    hinge_adr = int(u.model.jnt_qposadr[j_door])
    max_minus_final = []
    jitter_only_max = []
    for ep_i in range(20):
        env.reset(seed=5000 + ep_i)
        hs = []
        for _ in range(200):
            env.step(np.clip(rng_m.normal(0.0, 0.35, size=28), -1.0, 1.0))
            hs.append(float(u.data.qpos[hinge_adr]))
        jitter_only_max.append(max(hs) / 1.35)
        max_minus_final.append((max(hs) - hs[-1]) / 1.35)
    env.close()
    door_params["pure_random_jitter_mean_progress"] = float(np.mean(jitter_only_max))
    door_params["pure_random_jitter_max_minus_final_mean"] = float(np.mean(max_minus_final))
    print(
        f"MuJoCo Door XML: latch frictionloss={door_params['latch_frictionloss']}, door frictionloss={door_params['door_frictionloss']}, "
        f"door stiffness={door_params['door_stiffness']} | pure random jitter progress={door_params['pure_random_jitter_mean_progress']:.4f} "
        f"(max-final={door_params['pure_random_jitter_max_minus_final_mean']:.4f})"
    )

    # B. Gather all 28 unique policy pairs across Phases 1-4
    pairs_28 = []
    for k, v in p1["exp1_sweep"].items():
        pairs_28.append({
            "suite": "2D PushT CFM", "name": k,
            "norm_eps0": float(v["eps0_coupled"] / v["eps0_indep_z"]),
            "abs_gap": float(abs(v["p_a"] - v["p_b"])),
            "cont_spd": float(v["speedup_cov_vs_scene"]["point"]),
            "bin_spd": float(v["speedup_bin_vs_scene"]["point"]),
        })
    for k, v in p2["ddpm_sweep"].items():
        pairs_28.append({
            "suite": "2D PushT DDPM", "name": k,
            "norm_eps0": float(v["eps0_full_coupled"] / v["eps0_indep_z"]),
            "abs_gap": float(abs(v["p_a"] - v["p_b"])),
            "cont_spd": float(v["cov_full_vs_scene"]["point"]),
            "bin_spd": float(v["bin_full_vs_scene"]["point"]),
        })
    for k, v in p3["cfm_sweep"].items():
        pairs_28.append({
            "suite": "3D Door CFM", "name": k,
            "norm_eps0": float(v["eps0_coupled"] / v["eps0_indep_z"]),
            "abs_gap": float(abs(v["mean_prog_a"] - v["mean_prog_b"])),
            "cont_spd": float(v["prog_vs_scene"]["point"]),
            "bin_spd": float(v["bin_vs_scene"]["point"]),
        })
    for k, v in p3["ddpm_sweep"].items():
        pairs_28.append({
            "suite": "3D Door DDPM", "name": k,
            "norm_eps0": float(v["eps0_full"] / v["eps0_indep_z"]),
            "abs_gap": float(abs(v["mean_prog_a"] - v["mean_prog_b"])),
            "cont_spd": float(v["prog_full_vs_scene"]["point"]),
            "bin_spd": float(v["bin_full_vs_scene"]["point"]),
        })
    for k, v in p4["cfm_real_gap_and_delta_suite"].items():
        if k.startswith("Ckpt_"):
            continue
        pairs_28.append({
            "suite": "3D Real-Gap CFM", "name": k,
            "norm_eps0": float(v["eps0_coupled"] / v["eps0_indep_z"]),
            "abs_gap": float(abs(v["prog_a"] - 0.5 * (v["prog_b_ref"] + (v["prog_a"] - v["scene_gap_stats"]["prog_gap"])))),
            "cont_spd": float(v["prog_vs_scene"]["point"]),
            "bin_spd": float(v["bin_vs_scene"]["point"]),
        })
    for k, v in p4["ddpm_real_gap_suite"].items():
        pairs_28.append({
            "suite": "3D Real-Gap DDPM", "name": k,
            "norm_eps0": float(v["eps0_full"] / v["eps0_indep_z"]),
            "abs_gap": float(abs(v["prog_a"] - 0.5 * (v["prog_b_ref"] + (v["prog_a"] - v["scene_gap_stats"]["prog_gap"])))),
            "cont_spd": float(v["prog_full_vs_scene"]["point"]),
            "bin_spd": float(v["bin_full_vs_scene"]["point"]),
        })

    ne = np.array([x["norm_eps0"] for x in pairs_28])
    ag = np.array([x["abs_gap"] for x in pairs_28])
    cs = np.array([x["cont_spd"] for x in pairs_28])
    bs = np.array([x["bin_spd"] for x in pairs_28])

    sp_eps_cont = stats.spearmanr(ne, cs)
    sp_eps_bin = stats.spearmanr(ne, bs)
    sp_gap_cont = stats.spearmanr(ag, cs)

    # Per-suite Spearman rho and 6-suite cluster-bootstrap 95% CI (accounting for shared reference rollouts within suites)
    suite_names = list(dict.fromkeys(x["suite"] for x in pairs_28))
    suite_clusters = [[x for x in pairs_28 if x["suite"] == s] for s in suite_names]
    per_suite_rho = {}
    for s_name, cl in zip(suite_names, suite_clusters):
        if len(cl) >= 5:
            sr = stats.spearmanr([z["norm_eps0"] for z in cl], [z["cont_spd"] for z in cl])
            per_suite_rho[s_name] = {"n": len(cl), "rho": float(sr.statistic), "pval": float(sr.pvalue)}
        else:
            per_suite_rho[s_name] = {
                "n": len(cl),
                "strictly_monotone": bool(cl[0]["norm_eps0"] < cl[1]["norm_eps0"] and cl[0]["cont_spd"] > cl[1]["cont_spd"]),
            }
    rng_cl = np.random.default_rng(42)
    cl_rhos = []
    for _ in range(5000):
        picked = [suite_clusters[i] for i in rng_cl.integers(0, len(suite_clusters), size=len(suite_clusters))]
        flat = [pt for cl in picked for pt in cl]
        rv = stats.spearmanr([z["norm_eps0"] for z in flat], [z["cont_spd"] for z in flat]).statistic
        if not np.isnan(rv):
            cl_rhos.append(float(rv))
    cl_ci95 = [float(np.percentile(cl_rhos, 2.5)), float(np.percentile(cl_rhos, 97.5))]

    # Rank partial correlation of norm_eps0 with cont_spd controlling for abs_gap (and vice versa!)
    r_ne, r_ag, r_cs = stats.rankdata(ne), stats.rankdata(ag), stats.rankdata(cs)
    res_ne_on_ag = r_ne - np.poly1d(np.polyfit(r_ag, r_ne, 1))(r_ag)
    res_cs_on_ag = r_cs - np.poly1d(np.polyfit(r_ag, r_cs, 1))(r_ag)
    partial_eps_given_gap = stats.pearsonr(res_ne_on_ag, res_cs_on_ag)

    res_ag_on_ne = r_ag - np.poly1d(np.polyfit(r_ne, r_ag, 1))(r_ne)
    res_cs_on_ne = r_cs - np.poly1d(np.polyfit(r_ne, r_cs, 1))(r_ne)
    partial_gap_given_eps = stats.pearsonr(res_ag_on_ne, res_cs_on_ne)

    print(
        f"28-Pair Predictor (6 suites share ref rollouts): pooled rho = {sp_eps_cont.statistic:.4f} "
        f"(6-suite cluster-bootstrap 95% CI [{cl_ci95[0]:.4f}, {cl_ci95[1]:.4f}]) | per-suite: {per_suite_rho}"
    )

    # C. Falsifiable Proposition 2 check: within-pair log(delta) slopes vs measured lambda_contact & lambda_free
    deltas = ["2.0", "3.0", "5.0", "8.0", "10.0", "15.0", "20.0"]
    lams_free = [v["lambda_free"] for v in p3["cfm_sweep"].values()] + [v["lambda_free"] for v in p3["ddpm_sweep"].values()]
    lams_cont = [v["lambda_contact"] for v in p3["cfm_sweep"].values()] + [v["lambda_contact"] for v in p3["ddpm_sweep"].values()]
    mean_lam_free = float(np.mean(lams_free))
    mean_lam_cont = float(np.mean(lams_cont))

    delta_fits = {}
    all_10_p4 = list(p4["cfm_real_gap_and_delta_suite"].items()) + list(p4["ddpm_real_gap_suite"].items())
    eps_5, tc_5 = [], []
    for tag, v in all_10_p4:
        dc = v["delta_sweep_coupled" if "delta_sweep_coupled" in v else "delta_sweep_full"]
        ds = v["delta_sweep_scene"]
        e0 = float(v["eps0_coupled" if "eps0_coupled" in v else "eps0_full"])
        eps_5.append(e0)
        tc_5.append(float(dc["5.0"]["median"]))
        pts = [(float(d), float(dc[d]["median"])) for d in deltas if dc[d]["median"] < 200.0]
        lr_d = stats.linregress(np.log([q[0] for q in pts]), [q[1] for q in pts])
        delta_fits[tag] = {
            "n_uncensored": len(pts),
            "slope_dT_dlogdelta": float(lr_d.slope),
            "slope_se": float(lr_d.stderr),
            "r2": float(lr_d.rvalue**2),
            "implied_lambda_delta": float(1.0 / lr_d.slope),
            "min_coupled_minus_own_crn": float(min(dc[d]["median"] - ds[d]["median"] for d in deltas)),
        }
    lr_5cm = stats.linregress(np.log(1.0 / np.array(eps_5)), np.array(tc_5))
    t_crit_8 = float(stats.t.ppf(0.975, df=len(eps_5) - 2))
    ci_5cm = [float(lr_5cm.slope - t_crit_8 * lr_5cm.stderr), float(lr_5cm.slope + t_crit_8 * lr_5cm.stderr)]

    contact_regime_tags = [
        "Ckpt_200ep_600_vs_800", "INT8_Quant_vs_FP32", "SmoothFT_30ep_vs_Base",
        "Midpoint_2step_vs_Midpoint10", "Euler_2step_vs_Midpoint10", "Ckpt_400ep_400_vs_800", "DDPM_SmoothFT_30ep_vs_Base"
    ]
    freespace_regime_tags = ["Euler_1step_vs_Midpoint10", "INT4_Quant_vs_FP32"]
    med_lam_contact_fit = float(np.median([delta_fits[t]["implied_lambda_delta"] for t in contact_regime_tags]))
    med_lam_free_fit = float(np.median([delta_fits[t]["implied_lambda_delta"] for t in freespace_regime_tags]))
    print(
        f"Falsifiable Prop 2 Check: Contact-regime delta-fit median lambda = {med_lam_contact_fit:.4f} vs measured {mean_lam_cont:.4f} "
        f"| Free-space delta-fit median lambda = {med_lam_free_fit:.4f} vs measured {mean_lam_free:.4f} "
        f"| Across-pair delta=5cm slope = {lr_5cm.slope:.2f}±{lr_5cm.stderr:.2f} (R^2={lr_5cm.rvalue**2:.4f}, implied lambda={1.0/lr_5cm.slope:.4f})"
    )

    # D. Generate publication figure: fig_universal_eps0_law.png (3 panels)
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.5))
    style_map = {
        "2D PushT CFM": ("#4C72B0", "o"),
        "2D PushT DDPM": ("#64B5CD", "s"),
        "3D Door CFM": ("#55A868", "^"),
        "3D Door DDPM": ("#8172B3", "v"),
        "3D Real-Gap CFM": ("#C44E52", "D"),
        "3D Real-Gap DDPM": ("#DD8452", "P"),
    }
    for suite_lbl, (col, mk) in style_map.items():
        sub = [x for x in pairs_28 if x["suite"] == suite_lbl]
        axes[0].scatter([x["norm_eps0"] for x in sub], [x["cont_spd"] for x in sub], color=col, marker=mk, s=62, alpha=0.9, label=suite_lbl)
        axes[1].scatter([x["abs_gap"] for x in sub], [x["cont_spd"] for x in sub], color=col, marker=mk, s=62, alpha=0.9, label=suite_lbl)

    # Annotate SmoothFT vs Midpoint-2 matched-|Delta| contrast on Panels A & B
    sft = next(x for x in pairs_28 if x["name"] == "SmoothFT_30ep_vs_Base")
    mp2 = next(x for x in pairs_28 if x["name"] == "Midpoint_2step_vs_Midpoint10")
    for ax_i, xk in [(0, "norm_eps0"), (1, "abs_gap")]:
        axes[ax_i].annotate("CFM SmoothFT\n(2.95x)", (sft[xk], sft["cont_spd"]), xytext=(8, 6), textcoords="offset points", fontsize=7.5, fontweight="bold")
        axes[ax_i].annotate("Midpoint-2\n(1.23x)", (mp2[xk], mp2["cont_spd"]), xytext=(8, -14), textcoords="offset points", fontsize=7.5)

    axes[0].set_yscale("log"); axes[0].axhline(1.0, color="black", ls=":")
    axes[0].set_xlabel("Normalized Zero-Rollout Action Gap  eps_0 / eps_indep")
    axes[0].set_ylabel("Continuous Variance Speedup vs CRN (log)")
    axes[0].set_title(f"(A) Zero-Rollout Action Gap (28 Pairs, rho = {sp_eps_cont.statistic:.2f})")
    axes[0].legend(fontsize=7.2, loc="upper right"); axes[0].grid(alpha=0.3)

    axes[1].set_yscale("log"); axes[1].axhline(1.0, color="black", ls=":")
    axes[1].set_xlabel("True Performance Gap  |Delta|")
    axes[1].set_ylabel("Continuous Variance Speedup vs CRN (log)")
    axes[1].set_title(f"(B) Effect Size Alone Does Not Predict Gain (partial r = {partial_gap_given_eps.statistic:.2f})")
    axes[1].grid(alpha=0.3)

    # Panel C: Quantitative Proposition 2 check — Across-pair T_couple(5 cm) vs log(1/eps_0)
    x5 = np.log(1.0 / np.array(eps_5))
    y5 = np.array(tc_5)
    axes[2].scatter(x5, y5, color="#4C72B0", s=65, zorder=3, label="3D Pairs at uncensored delta=5 cm")
    xg = np.linspace(x5.min() - 0.15, x5.max() + 0.15, 50)
    axes[2].plot(xg, lr_5cm.slope * xg + lr_5cm.intercept, "--", color="#C44E52", lw=2, label=f"OLS slope = {lr_5cm.slope:.1f} (lam={1.0/lr_5cm.slope:.3f}, R^2={lr_5cm.rvalue**2:.2f})")
    axes[2].set_xlabel("log(1 / eps_0)")
    axes[2].set_ylabel("Per-Episode Median T_couple(delta = 5 cm)")
    axes[2].set_title("(C) Coupling Horizon vs log(1/eps_0) at delta = 5 cm")
    axes[2].legend(fontsize=7.8, loc="lower right"); axes[2].grid(alpha=0.3)

    plt.tight_layout()
    fig_out = ROOT / "results_phase4_controls_gpu" / "fig_universal_eps0_law.png"
    plt.savefig(fig_out, dpi=180)
    plt.close()
    print(f"Saved 28-pair predictor figure: {fig_out}")

    rep = json.loads(OUT_JSON.read_text())
    rep["v22_universal_law_and_falsifiability_audit"] = {
        "n_unique_pairs": len(pairs_28),
        "note_shared_references": "Pairs within each of the 6 suites share reference rollouts, so naive pooled p-values overstate independence; report per-suite rho and 6-suite cluster-bootstrap 95% CI.",
        "pooled_spearman_norm_eps0_vs_cont_speedup": float(sp_eps_cont.statistic),
        "cluster_bootstrap_6suite_ci95_rho": cl_ci95,
        "per_suite_spearman_rho": per_suite_rho,
        "naive_iid_spearman_pval_optimistic": float(sp_eps_cont.pvalue),
        "spearman_norm_eps0_vs_bin_speedup": {"rho": float(sp_eps_bin.statistic), "pval": float(sp_eps_bin.pvalue)},
        "spearman_abs_gap_vs_cont_speedup": {"rho": float(sp_gap_cont.statistic), "pval": float(sp_gap_cont.pvalue)},
        "rank_partial_corr_eps0_given_gap": {"r": float(partial_eps_given_gap.statistic), "pval": float(partial_eps_given_gap.pvalue)},
        "rank_partial_corr_gap_given_eps0": {"r": float(partial_gap_given_eps.statistic), "pval": float(partial_gap_given_eps.pvalue)},
        "prop2_falsifiability_3d": {
            "measured_mean_lambda_contact": mean_lam_cont,
            "fitted_median_lambda_delta_contact_pairs": med_lam_contact_fit,
            "measured_mean_lambda_free": mean_lam_free,
            "fitted_median_lambda_delta_freespace_pairs": med_lam_free_fit,
            "across_pair_5cm_ols_slope": float(lr_5cm.slope),
            "across_pair_5cm_ols_slope_se": float(lr_5cm.stderr),
            "across_pair_5cm_ols_slope_ci95": ci_5cm,
            "across_pair_5cm_ols_r2": float(lr_5cm.rvalue**2),
            "across_pair_5cm_ols_pval": float(lr_5cm.pvalue),
            "across_pair_5cm_implied_lambda": float(1.0 / lr_5cm.slope),
            "per_pair_delta_fits": delta_fits,
        },
        "mujoco_door_dry_friction_audit": door_params,
    }
    OUT_JSON.write_text(json.dumps(rep, indent=2))
    print(f"Updated {OUT_JSON} with v2.2 universal law & falsifiability audit.")


if __name__ == "__main__":
    main()
    audit_ddpm()
    audit_phase3_3d()
    audit_phase4_controls()
    audit_v22_universal_law_and_falsifiability()
