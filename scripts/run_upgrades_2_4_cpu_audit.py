"""
run_upgrades_2_4_cpu_audit.py

Reproducible CPU audit for Upgrade #2 (Cost-Aware Conformal Threshold) and
Upgrade #4 (Rolling/Periodic Recalibration Baseline vs Online ACI) in DualCoord-Wafer.

Outputs saved to conformal_wafer/results/option_b_audit/:
  1. cost_aware_threshold_audit.csv
  2. aci_recalibration_baseline.csv
"""

import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from conformal_wafer.src.conformal import ConformalPredictor
from conformal_wafer.src.dataset import CLASS_DEFINITIONS

OUT_DIR = os.path.join(ROOT_DIR, "conformal_wafer", "results", "option_b_audit")
NPZ_PATH = os.path.join(OUT_DIR, "trial02_audited_predictions.npz")
VECS = np.array([c[2] for c in CLASS_DEFINITIONS], dtype=np.int64)

# Cleanroom Scenario Cost Constants (SEMATECH Convention B)
C_E = 10000.0  # Catastrophic escape (compound defect or missed defect predicted as Normal)
C_C = 200.0    # Single-defect recipe confusion
C_S = 500.0    # Spurious maintenance trigger (hallucination or Normal false alarm)
C_R = 50.0     # Human SEM inline review fee

ALPHA_GRID = [
    0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015,
    0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25,
]


def build_cost_matrices():
    """
    Build 38x38 class-pair mistake cost matrices M[y_true, y_pred]:
      - M_4lvl: strictly in {0, c_c, c_s, c_e}
          0   if y_true == y_pred
          c_s if y_true == 0 (Normal false alarm) or single-defect over-prediction hallucination
          c_c if 1 <= y_true <= 8 and 1 <= y_pred <= 8 (non-hallucination single-defect confusion)
          c_e if y_true >= 9 or y_pred == 0 (compound escape or missed defect predicted as Normal)
      - M_det: matches Eq. (1) of the paper (L_base = 71*c_e + 9*c_c + 10*c_s = $716,800),
          where base error cost (c_s for y_true==0, c_c for 1<=y_true<=8, c_e for y_true>=9 or y_pred==0)
          is augmented by +c_s whenever an over-prediction hallucination occurs.
    """
    m_4lvl = np.zeros((38, 38), dtype=np.float64)
    m_det = np.zeros((38, 38), dtype=np.float64)
    for y in range(38):
        for yp in range(38):
            if y == yp:
                continue
            is_hal = bool(
                np.all(VECS[yp] >= VECS[y]) and np.sum(VECS[yp]) == np.sum(VECS[y]) + 1
            )
            if y == 0:
                m_4lvl[y, yp] = C_S
                m_det[y, yp] = C_S
            elif yp == 0 or y >= 9:
                m_4lvl[y, yp] = C_E
                m_det[y, yp] = C_E + (C_S if is_hal else 0.0)
            else:
                m_4lvl[y, yp] = C_S if is_hal else C_C
                m_det[y, yp] = C_C + (C_S if is_hal else 0.0)
    return m_4lvl, m_det


def score_decisions(y_true, defer_mask, pred_labels, m_4lvl, m_det):
    """Compute exact error counts and flat/detailed/4-level ledger losses."""
    n = len(y_true)
    n_def = int(np.sum(defer_mask))
    auto = ~defer_mask
    errs = auto & (pred_labels != y_true)
    err_idx = np.where(errs)[0]
    n_miss = len(err_idx)

    n_esc = 0
    n_conf = 0
    n_hal = 0
    n_norm_fa = 0
    for i in err_idx:
        yt_i, yp_i = int(y_true[i]), int(pred_labels[i])
        if yt_i == 0:
            n_norm_fa += 1
        elif yp_i == 0 or yt_i >= 9:
            n_esc += 1
        else:
            n_conf += 1
        if yt_i != 0 and np.all(VECS[yp_i] >= VECS[yt_i]) and np.sum(VECS[yp_i]) == np.sum(VECS[yt_i]) + 1:
            n_hal += 1

    flat_loss = n_miss * C_E + n_def * C_R
    det_loss = n_def * C_R + float(np.sum(m_det[y_true[err_idx], pred_labels[err_idx]]))
    lvl4_loss = n_def * C_R + float(np.sum(m_4lvl[y_true[err_idx], pred_labels[err_idx]]))
    return {
        "n_total": n,
        "defer": n_def,
        "defer_pct": n_def / n * 100.0,
        "miss": n_miss,
        "escapes": n_esc,
        "confusions": n_conf,
        "spurious_hal": n_hal,
        "normal_fa": n_norm_fa,
        "flat_loss": flat_loss,
        "det_loss": det_loss,
        "lvl4_loss": lvl4_loss,
    }


def eval_raps_fold(p_cal, y_cal, p_eval, y_eval, alpha, m_4lvl, m_det, seed=42):
    """Calibrate non-empty RAPS on (p_cal, y_cal) and evaluate on (p_eval, y_eval)."""
    cp = ConformalPredictor(
        method="raps", k_reg=1, lam=0.01, randomize=True, allow_empty=False, seed=seed
    )
    cp.calibrate(p_cal, y_cal, alphas=[alpha])
    q_hat = cp.q_hat[alpha]
    sets = cp.predict(p_eval, alpha=alpha)
    sizes = np.array([len(s) for s in sets])
    cov = np.array([int(y_eval[i]) in sets[i] for i in range(len(y_eval))])
    defer_mask = sizes != 1
    pred_labels = np.array([s[0] if len(s) == 1 else int(np.argmax(p_eval[i])) for i, s in enumerate(sets)])
    metrics = score_decisions(y_eval, defer_mask, pred_labels, m_4lvl, m_det)
    metrics["q_hat"] = q_hat
    metrics["cov_pct"] = float(np.mean(cov) * 100.0)
    metrics["sing_pct"] = float(np.mean(sizes == 1) * 100.0)
    return metrics


def eval_matched_softmax(probs, y_true, k_defer, m_4lvl, m_det):
    """Defer the k_defer wafers with lowest max-softmax probability."""
    max_p = np.max(probs, axis=1)
    order = np.argsort(max_p)
    defer_mask = np.zeros(len(y_true), dtype=bool)
    if k_defer > 0:
        defer_mask[order[:k_defer]] = True
    pred_labels = np.argmax(probs, axis=1)
    return score_decisions(y_true, defer_mask, pred_labels, m_4lvl, m_det)


def run_upgrade_2(data, m_4lvl, m_det):
    """Execute Upgrade #2: Validation-CV cost-aware threshold tuning vs baselines."""
    rows = []
    for tau_val, pk_val, pk_test in [
        (1.0, "p_val_tau1", "p_test_tau1"),
        (0.5, "p_val_tau05", "p_test_tau05"),
    ]:
        pv, yv = data[pk_val], data["y_val"]
        pt, yt = data[pk_test], data["y_test"]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        folds = list(skf.split(pv, yv))

        # 1. 5-fold CV over ALPHA_GRID strictly inside val
        cv_records = {}
        for alpha in ALPHA_GRID:
            agg = {"defer": 0, "miss": 0, "flat_loss": 0.0, "det_loss": 0.0, "lvl4_loss": 0.0}
            for tr, va in folds:
                res_f = eval_raps_fold(pv[tr], yv[tr], pv[va], yv[va], alpha, m_4lvl, m_det, seed=42)
                for k in agg:
                    agg[k] += res_f[k]
            cv_records[alpha] = agg

        alpha_star = min(ALPHA_GRID, key=lambda a: (cv_records[a]["det_loss"], a))

        # Evaluate full alpha sensitivity curve on test (fit q on full val)
        base_argmax = score_decisions(yt, np.zeros(len(yt), dtype=bool), np.argmax(pt, axis=1), m_4lvl, m_det)
        raps01_test = eval_raps_fold(pv, yv, pt, yt, 0.01, m_4lvl, m_det, seed=42)

        test_by_alpha = {}
        for alpha in ALPHA_GRID:
            res_t = eval_raps_fold(pv, yv, pt, yt, alpha, m_4lvl, m_det, seed=42)
            soft_m = eval_matched_softmax(pt, yt, res_t["defer"], m_4lvl, m_det)
            test_by_alpha[alpha] = (res_t, soft_m)
            cv_a = cv_records[alpha]
            rows.append({
                "tau": tau_val,
                "section": "alpha_sensitivity_curve",
                "policy": f"RAPS_alpha_{alpha}",
                "alpha": alpha,
                "p_threshold": np.nan,
                "q_hat": res_t["q_hat"],
                "cv_val_defer": cv_a["defer"],
                "cv_val_miss": cv_a["miss"],
                "cv_val_flat_loss": cv_a["flat_loss"],
                "cv_val_det_loss": cv_a["det_loss"],
                "cv_val_4lvl_loss": cv_a["lvl4_loss"],
                "test_cov_pct": res_t["cov_pct"],
                "test_sing_pct": res_t["sing_pct"],
                "test_defer": res_t["defer"],
                "test_defer_pct": res_t["defer_pct"],
                "test_miss": res_t["miss"],
                "test_escapes": res_t["escapes"],
                "test_confusions": res_t["confusions"],
                "test_spurious_hal": res_t["spurious_hal"],
                "test_normal_fa": res_t["normal_fa"],
                "test_flat_loss": res_t["flat_loss"],
                "test_det_loss": res_t["det_loss"],
                "test_4lvl_loss": res_t["lvl4_loss"],
                "matched_softmax_miss": soft_m["miss"],
                "matched_softmax_flat_loss": soft_m["flat_loss"],
                "matched_softmax_det_loss": soft_m["det_loss"],
                "matched_softmax_4lvl_loss": soft_m["lvl4_loss"],
                "savings_vs_argmax_det": base_argmax["det_loss"] - res_t["det_loss"],
                "savings_vs_raps01_det": raps01_test["det_loss"] - res_t["det_loss"],
                "gap_vs_matched_softmax_det": res_t["det_loss"] - soft_m["det_loss"],
            })

        # 2. 5-fold CV for Max-Softmax threshold p* strictly inside val
        max_pv = np.max(pv, axis=1)
        max_pt = np.max(pt, axis=1)
        p_grid = np.unique(np.concatenate([
            np.linspace(0.50, 0.99, 50),
            np.linspace(0.99, 0.99999, 150),
            np.sort(max_pv)[:400],
        ]))
        best_p, best_p_cv = None, None
        for p_thr in p_grid:
            agg = {"defer": 0, "miss": 0, "flat_loss": 0.0, "det_loss": 0.0, "lvl4_loss": 0.0}
            for _, va in folds:
                dm = max_pv[va] < p_thr
                sc = score_decisions(yv[va], dm, np.argmax(pv[va], axis=1), m_4lvl, m_det)
                for k in agg:
                    agg[k] += sc[k]
            if best_p_cv is None or agg["det_loss"] < best_p_cv["det_loss"]:
                best_p_cv = agg
                best_p = float(p_thr)

        soft_cv_test = score_decisions(yt, max_pt < best_p, np.argmax(pt, axis=1), m_4lvl, m_det)

        # 3. Bayes expected-loss rule (zero tuning, using actual confusion cost matrix)
        exp_4lvl = pt @ m_4lvl
        y_am = np.argmax(pt, axis=1)
        dm_bayes_4lvl_am = exp_4lvl[np.arange(len(pt)), y_am] > C_R
        bayes_4lvl_am = score_decisions(yt, dm_bayes_4lvl_am, y_am, m_4lvl, m_det)

        y_min_4lvl = np.argmin(exp_4lvl, axis=1)
        dm_bayes_4lvl_min = np.min(exp_4lvl, axis=1) > C_R
        bayes_4lvl_min = score_decisions(yt, dm_bayes_4lvl_min, y_min_4lvl, m_4lvl, m_det)

        exp_det = pt @ m_det
        dm_bayes_det_am = exp_det[np.arange(len(pt)), y_am] > C_R
        bayes_det_am = score_decisions(yt, dm_bayes_det_am, y_am, m_4lvl, m_det)

        # Helper to append policy comparison row
        def add_policy_row(name, test_m, alpha_v=np.nan, p_thr=np.nan, q_v=np.nan, cv_m=None, matched_m=None, cov_p=np.nan, sing_p=np.nan):
            rows.append({
                "tau": tau_val,
                "section": "policy_comparison",
                "policy": name,
                "alpha": alpha_v,
                "p_threshold": p_thr,
                "q_hat": q_v,
                "cv_val_defer": cv_m["defer"] if cv_m else np.nan,
                "cv_val_miss": cv_m["miss"] if cv_m else np.nan,
                "cv_val_flat_loss": cv_m["flat_loss"] if cv_m else np.nan,
                "cv_val_det_loss": cv_m["det_loss"] if cv_m else np.nan,
                "cv_val_4lvl_loss": cv_m["lvl4_loss"] if cv_m else np.nan,
                "test_cov_pct": cov_p,
                "test_sing_pct": sing_p,
                "test_defer": test_m["defer"],
                "test_defer_pct": test_m["defer_pct"],
                "test_miss": test_m["miss"],
                "test_escapes": test_m["escapes"],
                "test_confusions": test_m["confusions"],
                "test_spurious_hal": test_m["spurious_hal"],
                "test_normal_fa": test_m["normal_fa"],
                "test_flat_loss": test_m["flat_loss"],
                "test_det_loss": test_m["det_loss"],
                "test_4lvl_loss": test_m["lvl4_loss"],
                "matched_softmax_miss": matched_m["miss"] if matched_m else np.nan,
                "matched_softmax_flat_loss": matched_m["flat_loss"] if matched_m else np.nan,
                "matched_softmax_det_loss": matched_m["det_loss"] if matched_m else np.nan,
                "matched_softmax_4lvl_loss": matched_m["lvl4_loss"] if matched_m else np.nan,
                "savings_vs_argmax_det": base_argmax["det_loss"] - test_m["det_loss"],
                "savings_vs_raps01_det": raps01_test["det_loss"] - test_m["det_loss"],
                "gap_vs_matched_softmax_det": (test_m["det_loss"] - matched_m["det_loss"]) if matched_m else np.nan,
            })

        r_01, m_01 = test_by_alpha[0.01]
        r_star, m_star = test_by_alpha[alpha_star]
        add_policy_row("Unreviewed_Argmax", base_argmax, cov_p=(1 - base_argmax["miss"] / len(yt)) * 100.0, sing_p=100.0)
        add_policy_row("RAPS_Standard_alpha_0.01", r_01, alpha_v=0.01, q_v=r_01["q_hat"], cv_m=cv_records[0.01], matched_m=m_01, cov_p=r_01["cov_pct"], sing_p=r_01["sing_pct"])
        add_policy_row("Matched_Softmax_at_alpha_0.01", m_01, matched_m=m_01, cov_p=(1 - m_01["miss"] / len(yt)) * 100.0, sing_p=100.0 - m_01["defer_pct"])
        add_policy_row("RAPS_CostOpt_CV_alpha_star", r_star, alpha_v=alpha_star, q_v=r_star["q_hat"], cv_m=cv_records[alpha_star], matched_m=m_star, cov_p=r_star["cov_pct"], sing_p=r_star["sing_pct"])
        add_policy_row("Matched_Softmax_at_alpha_star", m_star, matched_m=m_star, cov_p=(1 - m_star["miss"] / len(yt)) * 100.0, sing_p=100.0 - m_star["defer_pct"])
        add_policy_row("MaxSoftmax_CV_p_star", soft_cv_test, p_thr=best_p, cv_m=best_p_cv, cov_p=(1 - soft_cv_test["miss"] / len(yt)) * 100.0, sing_p=100.0 - soft_cv_test["defer_pct"])
        add_policy_row("Bayes_ExpectedLoss_M4lvl_argmax", bayes_4lvl_am, cov_p=(1 - bayes_4lvl_am["miss"] / len(yt)) * 100.0, sing_p=100.0 - bayes_4lvl_am["defer_pct"])
        add_policy_row("Bayes_ExpectedLoss_M4lvl_minrisk", bayes_4lvl_min, cov_p=(1 - bayes_4lvl_min["miss"] / len(yt)) * 100.0, sing_p=100.0 - bayes_4lvl_min["defer_pct"])
        add_policy_row("Bayes_ExpectedLoss_Mdet_argmax", bayes_det_am, cov_p=(1 - bayes_det_am["miss"] / len(yt)) * 100.0, sing_p=100.0 - bayes_det_am["defer_pct"])

    df = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIR, "cost_aware_threshold_audit.csv")
    df.to_csv(out_csv, index=False)
    return df, out_csv


def _fifo_quantile(buf, alpha):
    sb = np.sort(buf)
    a_clip = float(np.clip(alpha, 0.002, 0.998))
    idx = min(max(int(np.ceil((len(sb) + 1) * (1.0 - a_clip))) - 1, 0), len(sb) - 1)
    return float(sb[idx])


def _raps_set_size(cs, sp, u_t, q):
    sz = 0
    for r in range(1, 39):
        sc_r = (cs[r - 2] if r > 1 else 0.0) + u_t * sp[r - 1] + 0.01 * max(0, r - 1)
        if sc_r <= q:
            sz += 1
        else:
            break
    return sz


def simulate_drift_baselines(pv, yv, pt, yt, scenario, target_alpha=0.10, gamma=0.02, w=500, seed=42):
    """
    Exact drift stream generator matching run_option_b_unified_audit.py, evaluating:
      Static_Split, Rolling_Recal_k1, Periodic_Recal_k50, Periodic_Recal_k250, Online_ACI.
    """
    rng = np.random.default_rng(seed)
    cp_base = ConformalPredictor(method="raps", k_reg=1, lam=0.01, randomize=True, allow_empty=True, seed=seed)
    raw_cal = cp_base._compute_scores(pv, yv)
    cal_sorted = np.sort(raw_cal)
    n_cal = len(yv)
    idx_s = min(max(int(np.ceil((n_cal + 1) * (1.0 - target_alpha))) - 1, 0), n_cal - 1)
    q_static = float(cal_sorted[idx_s])

    buf_aci = list(raw_cal[-w:])
    buf_roll = list(raw_cal[-w:])
    alpha_t = target_alpha
    q_k50 = q_static
    q_k250 = q_static

    T = len(yt)
    methods = ["Static_Split", "Rolling_Recal_k1", "Periodic_Recal_k50", "Periodic_Recal_k250", "Online_ACI"]
    cov = {m: np.zeros(T, dtype=np.float64) for m in methods}
    sz = {m: np.zeros(T, dtype=np.float64) for m in methods}

    for t in range(T):
        p_t = pt[t].copy()
        y_t = int(yt[t])
        if scenario == "primary" and 2500 <= t < 5500:
            if rng.random() < 0.22:
                p_t = np.roll(p_t, 1)
            p_t = 0.75 * p_t + rng.dirichlet(np.ones(38)) * 0.25
        elif scenario == "thermal" and 2000 <= t < 5000:
            inten = (t - 2000) / 3000.0
            if rng.random() < 0.26 * inten:
                p_t = np.roll(p_t, 1)
            p_t = (1.0 - 0.35 * inten) * p_t + rng.dirichlet(np.ones(38)) * (0.35 * inten)
        elif scenario == "maintenance" and 3000 <= t < 5500:
            if rng.random() < 0.30:
                p_t = np.roll(p_t, 2)
            p_t = 0.68 * p_t + rng.dirichlet(np.ones(38)) * 0.32
        p_t /= np.sum(p_t)

        sort_idx = np.argsort(-p_t)
        sp = p_t[sort_idx]
        cs = np.cumsum(sp)
        u_t = rng.uniform(0.0, 1.0)
        r_true = int(np.where(sort_idx == y_t)[0][0]) + 1
        sc_true = (cs[r_true - 2] if r_true > 1 else 0.0) + u_t * sp[r_true - 1] + 0.01 * max(0, r_true - 1)

        q_r1 = _fifo_quantile(buf_roll, target_alpha)
        if t % 50 == 0:
            q_k50 = q_r1
        if t % 250 == 0:
            q_k250 = q_r1
        q_aci = _fifo_quantile(buf_aci, alpha_t)

        q_map = {
            "Static_Split": q_static,
            "Rolling_Recal_k1": q_r1,
            "Periodic_Recal_k50": q_k50,
            "Periodic_Recal_k250": q_k250,
            "Online_ACI": q_aci,
        }
        for m, q_val in q_map.items():
            cov[m][t] = float(sc_true <= q_val)
            sz[m][t] = _raps_set_size(cs, sp, u_t, q_val)

        err_t = 1.0 - cov["Online_ACI"][t]
        alpha_t = float(np.clip(alpha_t + gamma * (target_alpha - err_t), 0.002, 0.50))
        buf_aci.pop(0)
        buf_aci.append(sc_true)
        buf_roll.pop(0)
        buf_roll.append(sc_true)

    return cov, sz


def summarize_stream(cov_arr, sz_arr, a, b):
    return {
        "phase1_cov_pct": float(np.mean(cov_arr[:a]) * 100.0),
        "phase2_cov_pct": float(np.mean(cov_arr[a:b]) * 100.0),
        "phase3_cov_pct": float(np.mean(cov_arr[b:]) * 100.0),
        "overall_cov_pct": float(np.mean(cov_arr) * 100.0),
        "phase2_onset200_cov_pct": float(np.mean(cov_arr[a : a + 200]) * 100.0),
        "phase2_onset500_cov_pct": float(np.mean(cov_arr[a : a + 500]) * 100.0),
        "phase2_steady_cov_pct": float(np.mean(cov_arr[a + 500 : b]) * 100.0),
        "phase1_size": float(np.mean(sz_arr[:a])),
        "phase2_size": float(np.mean(sz_arr[a:b])),
        "phase3_size": float(np.mean(sz_arr[b:])),
        "overall_size": float(np.mean(sz_arr)),
        "phase2_onset200_size": float(np.mean(sz_arr[a : a + 200])),
        "phase2_onset500_size": float(np.mean(sz_arr[a : a + 500])),
    }


def run_upgrade_4(data):
    """Execute Upgrade #4: Rolling/Periodic Recalibration vs Online ACI across 3 scenarios & 5 seeds."""
    pv, yv = data["p_val_tau1"], data["y_val"]
    pt, yt = data["p_test_tau1"], data["y_test"]
    scenarios = [
        ("primary", (2500, 5500)),
        ("thermal", (2000, 5000)),
        ("maintenance", (3000, 5500)),
    ]
    methods = ["Static_Split", "Rolling_Recal_k1", "Periodic_Recal_k50", "Periodic_Recal_k250", "Online_ACI"]
    seeds = [42, 43, 44, 45, 46]

    rows = []
    for scen, (a, b) in scenarios:
        per_seed = {m: [] for m in methods}
        for sd in seeds:
            cov, sz = simulate_drift_baselines(pv, yv, pt, yt, scenario=scen, target_alpha=0.10, gamma=0.02, w=500, seed=sd)
            for m in methods:
                stats_m = summarize_stream(cov[m], sz[m], a, b)
                per_seed[m].append(stats_m)
                if sd == 42:
                    rows.append({"scenario": scen, "method": m, "eval_type": "seed42", **stats_m})

        metric_keys = list(per_seed[methods[0]][0].keys())
        for m in methods:
            mean_row = {"scenario": scen, "method": m, "eval_type": "5seed_mean"}
            sd_row = {"scenario": scen, "method": m, "eval_type": "5seed_sd"}
            for k in metric_keys:
                vals = [r[k] for r in per_seed[m]]
                mean_row[k] = float(np.mean(vals))
                sd_row[k] = float(np.std(vals, ddof=1))
            rows.append(mean_row)
            rows.append(sd_row)

    df = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIR, "aci_recalibration_baseline.csv")
    df.to_csv(out_csv, index=False)
    return df, out_csv


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    data = np.load(NPZ_PATH)
    m_4lvl, m_det = build_cost_matrices()

    print("=" * 80)
    print("UPGRADE #2: COST-AWARE CONFORMAL THRESHOLD AUDIT (STRICT VAL CV -> TEST)")
    print("=" * 80)
    df2, csv2 = run_upgrade_2(data, m_4lvl, m_det)
    for tau_val in [1.0, 0.5]:
        sub = df2[(df2["tau"] == tau_val) & (df2["section"] == "policy_comparison")]
        cols = [
            "policy", "alpha", "p_threshold", "cv_val_det_loss", "test_defer",
            "test_miss", "test_flat_loss", "test_det_loss", "test_4lvl_loss",
            "savings_vs_argmax_det", "savings_vs_raps01_det", "gap_vs_matched_softmax_det",
        ]
        print(f"\n--- Policy Comparison (tau={tau_val}) ---")
        print(sub[cols].to_string(index=False))

        sens = df2[(df2["tau"] == tau_val) & (df2["section"] == "alpha_sensitivity_curve")]
        scols = [
            "alpha", "cv_val_defer", "cv_val_miss", "cv_val_det_loss",
            "test_defer", "test_miss", "test_flat_loss", "test_det_loss",
            "matched_softmax_miss", "matched_softmax_det_loss",
        ]
        print(f"\n--- Alpha Sensitivity Curve (tau={tau_val}) ---")
        print(sens[scols].to_string(index=False))
    print(f"\nSaved Upgrade #2 CSV: {csv2}")

    print("\n" + "=" * 80)
    print("UPGRADE #4: ROLLING / PERIODIC RECALIBRATION BASELINE VS ONLINE ACI")
    print("=" * 80)
    df4, csv4 = run_upgrade_4(data)
    for scen in ["primary", "thermal", "maintenance"]:
        print(f"\n--- Scenario: {scen} (seed=42) ---")
        s42 = df4[(df4["scenario"] == scen) & (df4["eval_type"] == "seed42")]
        scols = [
            "method", "phase1_cov_pct", "phase2_cov_pct", "phase2_onset200_cov_pct",
            "phase2_onset500_cov_pct", "phase2_steady_cov_pct", "phase3_cov_pct",
            "overall_cov_pct", "phase2_size", "overall_size",
        ]
        print(s42[scols].to_string(index=False))

        print(f"\n--- Scenario: {scen} (5-seed mean +/- sd, seeds 42..46) ---")
        sm = df4[(df4["scenario"] == scen) & (df4["eval_type"] == "5seed_mean")].reset_index(drop=True)
        ss = df4[(df4["scenario"] == scen) & (df4["eval_type"] == "5seed_sd")].reset_index(drop=True)
        for i in range(len(sm)):
            m = sm.loc[i, "method"]
            print(
                f"  {m:20s}: "
                f"P1={sm.loc[i,'phase1_cov_pct']:.2f}+/-{ss.loc[i,'phase1_cov_pct']:.2f}% | "
                f"P2={sm.loc[i,'phase2_cov_pct']:.2f}+/-{ss.loc[i,'phase2_cov_pct']:.2f}% "
                f"(onset500={sm.loc[i,'phase2_onset500_cov_pct']:.2f}+/-{ss.loc[i,'phase2_onset500_cov_pct']:.2f}%) | "
                f"P3={sm.loc[i,'phase3_cov_pct']:.2f}+/-{ss.loc[i,'phase3_cov_pct']:.2f}% | "
                f"Ov={sm.loc[i,'overall_cov_pct']:.2f}+/-{ss.loc[i,'overall_cov_pct']:.2f}% | "
                f"P2_sz={sm.loc[i,'phase2_size']:.2f}+/-{ss.loc[i,'phase2_size']:.2f}"
            )
    print(f"\nSaved Upgrade #4 CSV: {csv4}")


if __name__ == "__main__":
    main()
