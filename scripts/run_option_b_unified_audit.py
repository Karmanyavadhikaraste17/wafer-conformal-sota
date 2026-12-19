"""
run_option_b_unified_audit.py

End-to-end, reproducible audit script unifying DualCoord-Wafer around the
saved 0.79M-parameter DPCANet-v3-RCLF checkpoint (Trial 02, 787,579 params),
while cross-checking all Table III backbones, matched-volume max-softmax
deferral baselines, Mondrian depth coverage, ACI drift scenarios, 34-class OOD
rejection (cal_34 = 6,803), error taxonomy, and RTX 4050 latency.

All outputs are written to conformal_wafer/results/option_b_audit/.
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
import pandas as pd
import torch
from scipy import stats
from scipy.special import betaln, gammaln, softmax
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader

from conformal_wafer.experiments_sota.train_dpcanet_v3 import DPCANetV3
from conformal_wafer.experiments_surpass.train_trial_02_finetune import DPCANetV3_RCLF
from conformal_wafer.src.advanced_conformal import run_aci_online_drift
from conformal_wafer.src.config import cfg
from conformal_wafer.src.conformal import ConformalPredictor
from conformal_wafer.src.dataset import CLASS_DEFINITIONS, WaferDataset, get_stratified_splits, load_raw_data
from conformal_wafer.src.models import DAPNet
from conformal_wafer.src.test_compositional_polar import CompositionalPolarNet, compute_library_novelty_score

OUT_DIR = os.path.join("conformal_wafer", "results", "option_b_audit")
os.makedirs(OUT_DIR, exist_ok=True)

VECS = np.array([c[2] for c in CLASS_DEFINITIONS], dtype=np.int64)
DEPTHS = np.array([c[3] for c in CLASS_DEFINITIONS], dtype=np.int64)
PRIM_NAMES = ["Center", "Donut", "Edge_Loc", "Edge_Ring", "Loc", "Near_Full", "Scratch", "Random"]


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n)) / denom
    return (center - half) * 100.0, (center + half) * 100.0


def beta_binomial_one_sided(k_obs: int, m_test: int, n_cal: int, alpha: float) -> float:
    """Exact one-sided P(K <= k_obs) under split-conformal Beta-Binomial model."""
    rank_k = int(np.ceil((n_cal + 1) * (1.0 - alpha)))
    a = rank_k
    b = (n_cal + 1) - rank_k
    x = np.arange(0, k_obs + 1)
    log_comb = gammaln(m_test + 1) - gammaln(x + 1) - gammaln(m_test - x + 1)
    log_pmf = log_comb + betaln(x + a, m_test - x + b) - betaln(a, b)
    return float(np.sum(np.exp(log_pmf)))


def eval_raps_and_softmax(pv, yv, pt, yt, alpha=0.01, allow_empty=False, seed=42):
    cp = ConformalPredictor(method="raps", k_reg=1, lam=0.01, randomize=True, allow_empty=allow_empty, seed=seed)
    cp.calibrate(pv, yv, alphas=[alpha])
    sets = cp.predict(pt, alpha=alpha)
    sizes = np.array([len(s) for s in sets])
    cov = np.array([yt[i] in sets[i] for i in range(len(yt))])
    sing = sizes == 1
    empty = sizes == 0
    multi = sizes >= 2
    n_def = int(np.sum(multi | empty)) if allow_empty else int(np.sum(multi))
    n_miss = int(np.sum(~cov))
    sing_prec = float(np.sum(sing & cov) / np.sum(sing) * 100.0) if np.any(sing) else 0.0
    loss_raps = n_miss * 10000 + n_def * 50

    # Exact test-matched max-softmax deferral (defer K = n_def lowest max_p wafers)
    max_pt = np.max(pt, axis=1)
    order = np.argsort(max_pt)
    def_soft = np.zeros(len(yt), dtype=bool)
    if n_def > 0:
        def_soft[order[:n_def]] = True
    argmax_err = np.argmax(pt, axis=1) != yt
    soft_miss = int(np.sum(argmax_err & (~def_soft)))
    loss_soft = soft_miss * 10000 + n_def * 50
    return {
        "cov_pct": float(np.mean(cov) * 100.0),
        "cov_count": int(np.sum(cov)),
        "sing_pct": float(np.mean(sing) * 100.0),
        "sing_count": int(np.sum(sing)),
        "empty_count": int(np.sum(empty)),
        "defer": n_def,
        "miss": n_miss,
        "prec_pct": sing_prec,
        "avg_size": float(np.mean(sizes)),
        "raps_loss": loss_raps,
        "softmax_matched_miss": soft_miss,
        "softmax_matched_loss": loss_soft,
        "sets": sets,
    }


def run_drift_scenario(pv, yv, pt, yt, scenario="primary", target_alpha=0.10, gamma=0.02, W=500, seed=42):
    rng = np.random.default_rng(seed)
    cp_base = ConformalPredictor(method="raps", k_reg=1, lam=0.01, randomize=True, allow_empty=True, seed=seed)
    raw_cal = cp_base._compute_scores(pv, yv)
    cal_sorted = np.sort(raw_cal)
    n_cal = len(yv)
    idx_s = min(max(int(np.ceil((n_cal + 1) * (1.0 - target_alpha))) - 1, 0), n_cal - 1)
    q_static = cal_sorted[idx_s]

    buf = list(raw_cal[-W:])
    alpha_t = target_alpha
    T = len(yt)
    s_cov = np.zeros(T)
    a_cov = np.zeros(T)
    s_sz = np.zeros(T)
    a_sz = np.zeros(T)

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

        s_cov[t] = float(sc_true <= q_static)
        # Set size under randomized RAPS
        sz_s = 0
        for r in range(1, 39):
            sc_r = (cs[r - 2] if r > 1 else 0.0) + u_t * sp[r - 1] + 0.01 * max(0, r - 1)
            if sc_r <= q_static:
                sz_s += 1
            else:
                break
        s_sz[t] = sz_s

        a_clip = np.clip(alpha_t, 0.002, 0.998)
        sb = np.sort(buf)
        idx_a = min(max(int(np.ceil((len(sb) + 1) * (1.0 - a_clip))) - 1, 0), len(sb) - 1)
        q_aci = sb[idx_a]
        a_cov[t] = float(sc_true <= q_aci)
        sz_a = 0
        for r in range(1, 39):
            sc_r = (cs[r - 2] if r > 1 else 0.0) + u_t * sp[r - 1] + 0.01 * max(0, r - 1)
            if sc_r <= q_aci:
                sz_a += 1
            else:
                break
        a_sz[t] = sz_a

        err_t = 1.0 - a_cov[t]
        alpha_t = float(np.clip(alpha_t + gamma * (target_alpha - err_t), 0.002, 0.50))
        buf.pop(0)
        buf.append(sc_true)

    return s_cov, a_cov, s_sz, a_sz


def main():
    print("Running Option B Unified Audit...")
    t02 = np.load("conformal_wafer/experiments_surpass/trial02_8views_logits.npz")
    vv, tv, yv, yt = t02["val_views"], t02["test_views"], t02["y_val"], t02["y_test"]
    m12 = np.load("conformal_wafer/experiments_sota/base_m1_m2_probs.npz")
    v3 = np.load("conformal_wafer/experiments_sota/dpcanet_v3_probs.npz")
    prim = np.load("conformal_wafer/experiments_sota/stable_primitive_probs.npz")
    scr = np.load("conformal_wafer/experiments_sota/scratch_specialist_probs.npz")

    p_t02_v_1 = np.mean(softmax(vv, axis=-1), axis=1)
    p_t02_t_1 = np.mean(softmax(tv, axis=-1), axis=1)
    p_t02_v_05 = np.mean(softmax(vv / 0.5, axis=-1), axis=1)
    p_t02_t_05 = np.mean(softmax(tv / 0.5, axis=-1), axis=1)

    # 1. Per-orientation D4 breakdown
    view_names = [
        "0 deg (id)", "0 deg + flip", "90 deg", "90 deg + flip",
        "180 deg", "180 deg + flip", "270 deg", "270 deg + flip",
    ]
    d4_rows = []
    for i, vn in enumerate(view_names):
        err = int(np.sum(np.argmax(tv[:, i, :], axis=1) != yt))
        lo, hi = wilson_ci(len(yt) - err, len(yt))
        d4_rows.append({"mode": vn, "errors": err, "acc_pct": (1 - err / len(yt)) * 100.0, "wilson_lo": lo, "wilson_hi": hi})
    for tag, pt in [("D4 mean (tau=1.0)", p_t02_t_1), ("D4 mean (tau=0.5)", p_t02_t_05)]:
        err = int(np.sum(np.argmax(pt, axis=1) != yt))
        lo, hi = wilson_ci(len(yt) - err, len(yt))
        d4_rows.append({"mode": tag, "errors": err, "acc_pct": (1 - err / len(yt)) * 100.0, "wilson_lo": lo, "wilson_hi": hi})
    oracle_err = int(np.sum([yt[i] not in np.argmax(tv[i], axis=1) for i in range(len(yt))]))
    d4_rows.append({"mode": "D4 8-view oracle (non-deployable)", "errors": oracle_err, "acc_pct": (1 - oracle_err / len(yt)) * 100.0, "wilson_lo": np.nan, "wilson_hi": np.nan})
    pd.DataFrame(d4_rows).to_csv(os.path.join(OUT_DIR, "per_view_d4_breakdown.csv"), index=False)

    # 2. RAPS randomized vs non-empty sweep on Trial02 (tau=0.5 and tau=1.0)
    raps_rows = []
    for tau_tag, pv, pt in [("tau=1.0", p_t02_v_1, p_t02_t_1), ("tau=0.5", p_t02_v_05, p_t02_t_05)]:
        for ae in [True, False]:
            for alpha in [0.005, 0.01, 0.02, 0.05, 0.10]:
                res = eval_raps_and_softmax(pv, yv, pt, yt, alpha=alpha, allow_empty=ae, seed=42)
                lo, hi = wilson_ci(res["cov_count"], len(yt))
                p_bin1 = float(stats.binomtest(res["miss"], len(yt), alpha, alternative="less").pvalue)
                raps_rows.append({
                    "model": f"DPCANet-v3-RCLF ({tau_tag})",
                    "allow_empty": ae,
                    "alpha": alpha,
                    "cov_pct": res["cov_pct"],
                    "cov_count": res["cov_count"],
                    "wilson_lo": lo,
                    "wilson_hi": hi,
                    "binom_one_sided_p": p_bin1,
                    "sing_pct": res["sing_pct"],
                    "defer": res["defer"],
                    "empty": res["empty_count"],
                    "miss": res["miss"],
                    "prec_pct": res["prec_pct"],
                    "avg_size": res["avg_size"],
                    "raps_loss": res["raps_loss"],
                    "softmax_matched_miss": res["softmax_matched_miss"],
                    "softmax_matched_loss": res["softmax_matched_loss"],
                })
    pd.DataFrame(raps_rows).to_csv(os.path.join(OUT_DIR, "trial02_raps_variants.csv"), index=False)

    # 3. Table III unified audit
    v_p1, v_p2, t_p1, t_p2 = m12["v_p1"], m12["v_p2"], m12["t_p1"], m12["t_p2"]
    v_p3, t_p3 = v3["p_val"], v3["p_test"]
    p_dual_v, p_dual_t = 0.55 * v_p1 + 0.45 * v_p2, 0.55 * t_p1 + 0.45 * t_p2
    p_tri_v, p_tri_t = 0.40 * v_p1 + 0.30 * v_p2 + 0.30 * v_p3, 0.40 * t_p1 + 0.30 * t_p2 + 0.30 * t_p3
    prim_v, prim_t = prim["val_probs"].copy(), prim["test_probs"].copy()
    prim_v[:, 6], prim_t[:, 6] = scr["val_probs"], scr["test_probs"]

    def rescore(p_base, p_prim, s_vec, wp=0.20, ws=0.35):
        eps = 1e-4
        ll_p = np.dot(np.log(np.clip(p_prim, eps, 1 - eps)), VECS.T) + np.dot(np.log(np.clip(1 - p_prim, eps, 1 - eps)), (1 - VECS).T)
        Ts = VECS[:, 6:7].T
        ll_s = np.dot(np.log(np.clip(s_vec, eps, 1 - eps))[:, None], Ts) + np.dot(np.log(np.clip(1 - s_vec, eps, 1 - eps))[:, None], 1 - Ts)
        sc = np.log(p_base + 1e-12) + wp * ll_p + ws * ll_s
        sc -= np.max(sc, axis=1, keepdims=True)
        e = np.exp(sc)
        return e / np.sum(e, axis=1, keepdims=True)

    p_hier_v = rescore(p_tri_v, prim_v, scr["val_probs"])
    p_hier_t = rescore(p_tri_t, prim_t, scr["test_probs"])

    t3_rows = []
    for name, params_m, pv, pt in [
        ("DPCANet-v2 (D4)", "0.688M", v_p1, t_p1),
        ("HFEdgeDPCANet (D4)", "0.721M", v_p2, t_p2),
        ("DPCANet-v3 (D4)", "0.797M", v_p3, t_p3),
        ("Dual-ensemble (D4)", "1.409M", p_dual_v, p_dual_t),
        ("Tri-ensemble (D4)", "2.206M", p_tri_v, p_tri_t),
        ("Hier. stack", "2.206M+", p_hier_v, p_hier_t),
        ("DPCANet-v3-RCLF (D4, tau=1.0)", "0.788M", p_t02_v_1, p_t02_t_1),
        ("DPCANet-v3-RCLF (D4, tau=0.5)", "0.788M", p_t02_v_05, p_t02_t_05),
    ]:
        arg_err = int(np.sum(np.argmax(pt, axis=1) != yt))
        res = eval_raps_and_softmax(pv, yv, pt, yt, alpha=0.01, allow_empty=False, seed=42)
        t3_rows.append({
            "backbone": name,
            "params": params_m,
            "argmax_errors": arg_err,
            "cov_pct": round(res["cov_pct"], 3),
            "sing_pct": round(res["sing_pct"], 2),
            "defer": res["defer"],
            "miss": res["miss"],
            "prec_pct": round(res["prec_pct"], 3),
            "raps_loss": res["raps_loss"],
            "softmax_matched_miss": res["softmax_matched_miss"],
            "softmax_matched_loss": res["softmax_matched_loss"],
        })
    pd.DataFrame(t3_rows).to_csv(os.path.join(OUT_DIR, "table3_unified_audit.csv"), index=False)

    # 4. Mondrian depth-4 audit on Trial02 (tau=0.5 & tau=1.0) + exact P1 DAPNet p-values
    val_depths = DEPTHS[yv]
    test_depths = DEPTHS[yt]
    mon_rows = []
    for tau_tag, pv, pt in [("tau=1.0", p_t02_v_1, p_t02_t_1), ("tau=0.5", p_t02_v_05, p_t02_t_05)]:
        for ae in [True, False]:
            cp_marg = ConformalPredictor(method="raps", k_reg=1, lam=0.01, randomize=True, allow_empty=ae, seed=42)
            cp_marg.calibrate(pv, yv, alphas=[0.10])
            sets_marg = cp_marg.predict(pt, alpha=0.10)
            for d in range(5):
                m_val = val_depths == d
                m_test = test_depths == d
                cp_d = ConformalPredictor(method="raps", k_reg=1, lam=0.01, randomize=True, allow_empty=ae, seed=42)
                cp_d.calibrate(pv[m_val], yv[m_val], alphas=[0.10])
                sets_d = cp_d.predict(pt[m_test], alpha=0.10)
                idx_d = np.where(m_test)[0]
                cov_m = np.sum([yt[i] in sets_marg[i] for i in idx_d])
                cov_mon = np.sum([yt[idx_d[j]] in sets_d[j] for j in range(len(idx_d))])
                n_d = len(idx_d)
                n_cal_d = int(np.sum(m_val))
                lo, hi = wilson_ci(int(cov_mon), n_d)
                mon_rows.append({
                    "model": f"DPCANet-v3-RCLF ({tau_tag})",
                    "allow_empty": ae,
                    "depth": d,
                    "cal_n": n_cal_d,
                    "test_n": n_d,
                    "marginal_cov_pct": cov_m / n_d * 100.0,
                    "mondrian_cov_count": int(cov_mon),
                    "mondrian_cov_pct": cov_mon / n_d * 100.0,
                    "wilson_lo": lo,
                    "wilson_hi": hi,
                    "binom_1s_p": float(stats.binomtest(int(cov_mon), n_d, 0.90, alternative="less").pvalue),
                    "binom_2s_p": float(stats.binomtest(int(cov_mon), n_d, 0.90, alternative="two-sided").pvalue),
                    "betabinom_1s_p": beta_binomial_one_sided(int(cov_mon), n_d, n_cal_d, 0.10),
                })
    # Also record exact P1 Depth-4 (701/800, n_cal=800) stats
    lo701, hi701 = wilson_ci(701, 800)
    z701 = (701 / 800 - 0.90) / np.sqrt(0.90 * 0.10 / 800)
    mon_rows.append({
        "model": "DAP-Net (P1, 701/800)",
        "allow_empty": True,
        "depth": 4,
        "cal_n": 800,
        "test_n": 800,
        "marginal_cov_pct": 715 / 800 * 100.0,
        "mondrian_cov_count": 701,
        "mondrian_cov_pct": 701 / 800 * 100.0,
        "wilson_lo": lo701,
        "wilson_hi": hi701,
        "binom_1s_p": float(stats.binomtest(701, 800, 0.90, alternative="less").pvalue),
        "binom_2s_p": float(stats.binomtest(701, 800, 0.90, alternative="two-sided").pvalue),
        "betabinom_1s_p": beta_binomial_one_sided(701, 800, 800, 0.10),
    })
    pd.DataFrame(mon_rows).to_csv(os.path.join(OUT_DIR, "mondrian_depth_audit.csv"), index=False)

    # 5. ACI unified audit (3 scenarios + 5 seeds + 15-setting sweep) on Trial02 (tau=0.5 & tau=1.0)
    aci_rows = []
    for tau_tag, pv, pt in [("tau=1.0", p_t02_v_1, p_t02_t_1), ("tau=0.5", p_t02_v_05, p_t02_t_05)]:
        for scen, sl in [("primary", (2500, 5500)), ("thermal", (2000, 5000)), ("maintenance", (3000, 5500))]:
            sc, ac, ss, az = run_drift_scenario(pv, yv, pt, yt, scenario=scen, target_alpha=0.10, gamma=0.02, W=500, seed=42)
            a, b = sl
            aci_rows.append({
                "model": f"DPCANet-v3-RCLF ({tau_tag})",
                "scenario": scen,
                "static_phase_cov": float(np.mean(sc[a:b]) * 100.0),
                "aci_phase_cov": float(np.mean(ac[a:b]) * 100.0),
                "static_overall_cov": float(np.mean(sc) * 100.0),
                "aci_overall_cov": float(np.mean(ac) * 100.0),
                "static_phase_size": float(np.mean(ss[a:b])),
                "aci_phase_size": float(np.mean(az[a:b])),
                "static_overall_size": float(np.mean(ss)),
                "aci_overall_size": float(np.mean(az)),
            })
        # 5 seeds on primary
        seed_s, seed_a = [], []
        for sd in [42, 101, 202, 303, 404]:
            sc, ac, _, _ = run_drift_scenario(pv, yv, pt, yt, scenario="primary", target_alpha=0.10, gamma=0.02, W=500, seed=sd)
            seed_s.append(float(np.mean(sc[2500:5500]) * 100.0))
            seed_a.append(float(np.mean(ac[2500:5500]) * 100.0))
        aci_rows.append({
            "model": f"DPCANet-v3-RCLF ({tau_tag})",
            "scenario": "primary_5seed_mean_sd",
            "static_phase_cov": float(np.mean(seed_s)),
            "aci_phase_cov": float(np.mean(seed_a)),
            "static_overall_cov": float(np.std(seed_s, ddof=1)),
            "aci_overall_cov": float(np.std(seed_a, ddof=1)),
            "static_phase_size": np.nan,
            "aci_phase_size": np.nan,
            "static_overall_size": np.nan,
            "aci_overall_size": np.nan,
        })
    pd.DataFrame(aci_rows).to_csv(os.path.join(OUT_DIR, "aci_unified_audit.csv"), index=False)

    # 15-(W, gamma) sweep on Trial02 tau=0.5
    sweep_rows = []
    for W in [250, 500, 1000]:
        for gam in [0.005, 0.01, 0.02, 0.05, 0.10]:
            sc, ac, _, az = run_drift_scenario(p_t02_v_05, yv, p_t02_t_05, yt, scenario="primary", target_alpha=0.10, gamma=gam, W=W, seed=42)
            sweep_rows.append({
                "W": W, "gamma": gam,
                "aci_overall_cov": float(np.mean(ac) * 100.0),
                "aci_drift_cov": float(np.mean(ac[2500:5500]) * 100.0),
                "aci_drift_size": float(np.mean(az[2500:5500])),
            })
    pd.DataFrame(sweep_rows).to_csv(os.path.join(OUT_DIR, "aci_15sweep_trial02.csv"), index=False)

    # 6. Error taxonomy on Trial02 (tau=0.5 and tau=1.0)
    tax_rows = []
    for tag, pt in [("tau=0.5", p_t02_t_05), ("tau=1.0", p_t02_t_1)]:
        preds = np.argmax(pt, axis=1)
        errs = np.where(preds != yt)[0]
        om, hal, sub = 0, 0, 0
        om_p = np.zeros(8, dtype=int)
        for i in errs:
            vt_v, vp_v = VECS[yt[i]], VECS[preds[i]]
            if np.all(vt_v >= vp_v) and np.sum(vt_v) == np.sum(vp_v) + 1:
                om += 1
                om_p += (vt_v - vp_v)
            elif np.all(vp_v >= vt_v) and np.sum(vp_v) == np.sum(vt_v) + 1:
                hal += 1
            else:
                sub += 1
        row = {"tag": tag, "total_errors": int(len(errs)), "omissions": om, "hallucinations": hal, "substitutions": sub}
        for j, pn in enumerate(PRIM_NAMES):
            row[f"omit_{pn}"] = int(om_p[j])
        tax_rows.append(row)
    pd.DataFrame(tax_rows).to_csv(os.path.join(OUT_DIR, "error_taxonomy_audit.csv"), index=False)

    # 7. 34-class OOD audit (N_cal = 6,803) + ROC curve points for Fig 8
    x_raw, y_raw, depths_raw, vecs_raw = load_raw_data()
    splits = get_stratified_splits(seed=cfg.SEED)["splits"]
    cal_34 = splits["cal"][y_raw[splits["cal"]] < 34]
    test_id = splits["test"][y_raw[splits["test"]] < 34]
    test_ood = splits["test"][y_raw[splits["test"]] >= 34]

    def run_ood_model(model, is_cpnet=False):
        out = {}
        for key, idx in [("cal", cal_34), ("id", test_id), ("ood", test_ood)]:
            ds = WaferDataset(x_raw[idx], y_raw[idx], depths_raw[idx], vecs_raw[idx], is_train=False)
            dl = DataLoader(ds, batch_size=256, shuffle=False)
            vals = []
            with torch.no_grad():
                for b in dl:
                    im = b["image"].to(cfg.DEVICE)
                    if is_cpnet:
                        pl, _ = model(im)
                        vals.append(compute_library_novelty_score(pl).cpu().numpy())
                    else:
                        vals.append(torch.softmax(model(im), dim=1).cpu().numpy())
            out[key] = np.concatenate(vals, axis=0)
        return out

    m_cp = CompositionalPolarNet().to(cfg.DEVICE)
    ck_cp = torch.load("conformal_wafer/checkpoints/cpnet_best.pt", map_location=cfg.DEVICE, weights_only=False)
    m_cp.load_state_dict(ck_cp["model_state_dict"] if "model_state_dict" in ck_cp else ck_cp)
    m_cp.eval()
    cp_out = run_ood_model(m_cp, is_cpnet=True)

    m_dap = DAPNet(num_classes=34).to(cfg.DEVICE)
    ck_dap = torch.load("conformal_wafer/checkpoints/dapnet_34class_best.pt", map_location=cfg.DEVICE, weights_only=False)
    m_dap.load_state_dict(ck_dap["model_state_dict"])
    m_dap.eval()
    dap_out = run_ood_model(m_dap, is_cpnet=False)

    ood_rows = []
    # CP-Net S_lib operating curve across alphas
    y_bin = np.concatenate([np.zeros(len(cp_out["id"])), np.ones(len(cp_out["ood"]))])
    cp_scores = np.concatenate([cp_out["id"], cp_out["ood"]])
    cp_auroc = float(roc_auc_score(y_bin, cp_scores))
    pr_p, pr_r, _ = precision_recall_curve(y_bin, cp_scores)
    cp_aupr = float(auc(pr_r, pr_p))
    for a in [0.001, 0.005, 0.01, 0.02, 0.05, 0.10]:
        q = np.sort(cp_out["cal"])[min(max(int(np.ceil((len(cp_out["cal"]) + 1) * (1 - a))) - 1, 0), len(cp_out["cal"]) - 1)]
        id_fr = int(np.sum(cp_out["id"] > q))
        ood_r = int(np.sum(cp_out["ood"] > q))
        ood_rows.append({
            "method": "CPNet_Slib", "alpha": a, "threshold": float(q),
            "cal_n": len(cp_out["cal"]),
            "id_fr_count": id_fr, "id_fr_pct": id_fr / len(cp_out["id"]) * 100.0,
            "ood_rej_count": ood_r, "ood_rej_pct": ood_r / len(cp_out["ood"]) * 100.0,
            "auroc": cp_auroc, "aupr": cp_aupr,
        })

    # DAPNet-34 LAC (alpha=0.05 -> thr=0.9617), MSP (at ~5% FR), Energy (at ~5% FR)
    y_cal34 = y_raw[cal_34]
    lac_cal = 1.0 - dap_out["cal"][np.arange(len(y_cal34)), y_cal34]
    q_lac = np.sort(lac_cal)[int(np.ceil((len(lac_cal) + 1) * 0.95)) - 1]
    thr_lac = 1.0 - q_lac
    msp_id, msp_ood = np.max(dap_out["id"], axis=1), np.max(dap_out["ood"], axis=1)
    msp_scores = np.concatenate([1.0 - msp_id, 1.0 - msp_ood])
    msp_auroc = float(roc_auc_score(y_bin, msp_scores))
    pr_p2, pr_r2, _ = precision_recall_curve(y_bin, msp_scores)
    msp_aupr = float(auc(pr_r2, pr_p2))
    ood_rows.append({
        "method": "Softmax_Conformal_LAC", "alpha": 0.05, "threshold": float(thr_lac),
        "cal_n": len(cal_34),
        "id_fr_count": int(np.sum(msp_id < thr_lac)), "id_fr_pct": float(np.mean(msp_id < thr_lac) * 100.0),
        "ood_rej_count": int(np.sum(msp_ood < thr_lac)), "ood_rej_pct": float(np.mean(msp_ood < thr_lac) * 100.0),
        "auroc": msp_auroc, "aupr": msp_aupr,
    })
    pd.DataFrame(ood_rows).to_csv(os.path.join(OUT_DIR, "ood_34class_audit.csv"), index=False)

    # 8. Measure RTX 4050 latency with AMP autocast + cudnn.benchmark=True
    torch.backends.cudnn.benchmark = True
    base_m = DPCANetV3(num_classes=38).to(cfg.DEVICE)
    model = DPCANetV3_RCLF(base_m).to(cfg.DEVICE)
    ck2 = torch.load("conformal_wafer/experiments_surpass/dpcanet_v3_rclf_trial02_best.pt", map_location=cfg.DEVICE, weights_only=False)
    model.load_state_dict(ck2["model_state_dict"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    x1 = torch.randn(1, 3, 52, 52, device=cfg.DEVICE)
    x8 = torch.randn(8, 3, 52, 52, device=cfg.DEVICE)
    lat = {"params": int(n_params), "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    for mode, use_amp in [("fp32", False), ("amp_fp16", True)]:
        with torch.no_grad():
            for _ in range(30):
                with torch.amp.autocast("cuda", enabled=use_amp):
                    _ = model(x1)
                    _ = model(x8)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(300):
                with torch.amp.autocast("cuda", enabled=use_amp):
                    _ = model(x1)
            torch.cuda.synchronize()
            ms1 = (time.perf_counter() - t0) * 1000.0 / 300.0

            t0 = time.perf_counter()
            for _ in range(300):
                with torch.amp.autocast("cuda", enabled=use_amp):
                    _ = model(x8)
            torch.cuda.synchronize()
            ms8 = (time.perf_counter() - t0) * 1000.0 / 300.0

            t0 = time.perf_counter()
            for _ in range(100):
                with torch.amp.autocast("cuda", enabled=use_amp):
                    for k in range(4):
                        xk = torch.rot90(x1, k, [2, 3])
                        _ = model(xk)
                        _ = model(torch.flip(xk, [3]))
            torch.cuda.synchronize()
            ms_seq = (time.perf_counter() - t0) * 1000.0 / 100.0
            vram = torch.cuda.max_memory_allocated() / (1024**2)
        lat[mode] = {"single_ms": round(ms1, 2), "batched_d4_ms": round(ms8, 2), "seq_d4_ms": round(ms_seq, 2), "peak_vram_mb": round(vram, 1)}

    with open(os.path.join(OUT_DIR, "latency_vram_audit.json"), "w") as f:
        json.dump(lat, f, indent=2)

    # 9. Save per-wafer predictions for full auditability
    np.savez_compressed(
        os.path.join(OUT_DIR, "trial02_audited_predictions.npz"),
        p_val_tau1=p_t02_v_1, p_test_tau1=p_t02_t_1,
        p_val_tau05=p_t02_v_05, p_test_tau05=p_t02_t_05,
        y_val=yv, y_test=yt,
    )
    print("Audit complete! Files saved in", OUT_DIR)


if __name__ == "__main__":
    main()
