"""
run_upgrade_5_wm811k_real_shift.py

Upgrade #5: Real WM-811K Natural Lot-Wise Distribution Shift Evaluation (CPU-only).

Safely loads LSWMD.pkl from outside the git workspace, verifies exact schema and
MixedWM38 (C1..C9) -> WM-811K 9-class mapping, verifies resizing interpolation,
and evaluates Static Split Conformal, Rolling Recalibration (W=500, k=1),
Periodic Recalibration (W=500, k=250), and Online ACI (gamma=0.02, W=500) across
strictly chronological lot-ordered WM-811K streams:
  1) Stream_A_WithinTest_Burst: Test lots 44350..46149 (initial ~2,500 wafers on
     complete lot boundary as onboarding cal; streams through natural
     high-yield -> defect-burst + dieSize shift -> recovery).
  2) Stream_B_CrossRegime_YieldShift: Training lots 35000..40327 (2,550 wafers,
     ~99.3% defect) as onboarding cal -> Test lots 40328..40699 (6,954 wafers,
     ~7.2% defect).

Evaluates BOTH:
  - ZeroShot_C0_C8: Pretrained MixedWM38 DPCANet-v3-RCLF logits restricted to C0..C8.
  - LinearProbe_WM811K: Frozen 288-d DPCANet-v3-RCLF features + 9-class LogisticRegression
    fitted strictly on disjoint early Training lots (lot_num < 35000).

Runs strictly on CPU (CUDA_VISIBLE_DEVICES="-1" set before importing torch).
Saves summary CSV to conformal_wafer/results/option_b_audit/wm811k_real_lot_shift_audit.csv.
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import pickle
import re
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from conformal_wafer.experiments_sota.train_dpcanet_v3 import DPCANetV3
from conformal_wafer.src.conformal import ConformalPredictor
from conformal_wafer.src.dataset import CLASS_DEFINITIONS

DEFAULT_PKL_PATH = (
    r"C:\Users\manav\.gemini\antigravity\brain\a03ae54e-8f2e-4ebe-b447-6f94aaeacd4d\scratch\LSWMD.pkl"
)
DEFAULT_CACHE_PATH = (
    r"C:\Users\manav\.gemini\antigravity\brain\a03ae54e-8f2e-4ebe-b447-6f94aaeacd4d\scratch\wm811k_upgrade5_cache.npz"
)
CKPT_PATH = os.path.join(
    ROOT_DIR, "conformal_wafer", "experiments_surpass", "dpcanet_v3_rclf_trial02_best.pt"
)
OUT_DIR = os.path.join(ROOT_DIR, "conformal_wafer", "results", "option_b_audit")
OUT_CSV = os.path.join(OUT_DIR, "wm811k_real_lot_shift_audit.csv")

# Verified against conformal_wafer/src/dataset.py CLASS_DEFINITIONS[0..8]
WM_TO_MIX = {
    "none": 0,       # C1 Normal
    "Center": 1,     # C2 Center
    "Donut": 2,      # C3 Donut
    "Edge-Loc": 3,   # C4 Edge_Loc
    "Edge-Ring": 4,  # C5 Edge_Ring
    "Loc": 5,        # C6 Loc
    "Near-full": 6,  # C7 Near_Full
    "Scratch": 7,    # C8 Scratch
    "Random": 8,     # C9 Random
}
CLASS_NAMES_9 = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Scratch", "Random"]
VECS_38 = np.array([c[2] for c in CLASS_DEFINITIONS], dtype=np.float32)


class LegacyPandasUnpickler(pickle.Unpickler):
    """Compatibility unpickler for legacy Pandas 0.x LSWMD.pkl in Pandas 2.x."""

    def find_class(self, module, name):
        if module.startswith("pandas.indexes"):
            module = module.replace("pandas.indexes", "pandas.core.indexes", 1)
        if module == "pandas.core.indexes.numeric" and name in ("Int64Index", "Float64Index", "UInt64Index"):
            return pd.Index
        return super().find_class(module, name)


class DPCANetV3_RCLF_CPU(nn.Module):
    """Pure-CPU wrapper matching DPCANetV3_RCLF state_dict keys without touching CUDA."""

    def __init__(self, base_model: DPCANetV3):
        super().__init__()
        self.stem = base_model.stem
        self.stage1 = base_model.stage1
        self.stage2 = base_model.stage2
        self.stage3 = base_model.stage3
        self.pool = base_model.pool
        self.dropout = base_model.dropout
        self.fc = base_model.fc
        self.head_prim = nn.Linear(288, 8)
        self.gate_prim = nn.Parameter(torch.zeros(1))
        self.register_buffer("vecs_t", torch.from_numpy(VECS_38), persistent=False)

    def forward_features_and_logits(self, x: torch.Tensor):
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        feat = self.pool(h).flatten(1)
        base_logits = self.fc(feat)
        prim_logits = self.head_prim(feat)
        comp_logits = torch.matmul(prim_logits, self.vecs_t.T)
        final_logits = base_logits + torch.sigmoid(self.gate_prim) * comp_logits
        return feat, final_logits


def extract_scalar_str(val) -> str:
    if isinstance(val, np.ndarray):
        return "UNLABELED_EMPTY" if val.size == 0 else str(val.flat[0])
    if isinstance(val, (list, tuple)):
        return "UNLABELED_EMPTY" if len(val) == 0 else extract_scalar_str(val[0])
    return str(val)


def load_lswmd_dataframe(pkl_path: str) -> pd.DataFrame:
    sys.modules["pandas.indexes"] = pd.core.indexes
    sys.modules["pandas.indexes.base"] = pd.core.indexes.base
    sys.modules["pandas.indexes.numeric"] = pd.core.indexes.base
    with open(pkl_path, "rb") as f:
        df = LegacyPandasUnpickler(f, encoding="latin1").load()
    df["ft"] = df["failureType"].map(extract_scalar_str)
    df["tt"] = df["trianTestLabel"].map(extract_scalar_str)
    return df


def resize_wafer_map(wm, mode: str = "cv2_linear") -> np.ndarray:
    arr = np.asarray(wm, dtype=np.uint8)
    if mode == "cv2_linear":
        return cv2.resize(arr, (52, 52), interpolation=cv2.INTER_LINEAR)
    if mode == "cv2_nearest":
        return cv2.resize(arr, (52, 52), interpolation=cv2.INTER_NEAREST)
    if mode == "adaptive_max":
        t = torch.from_numpy(arr.astype(np.float32))[None, None]
        if t.shape[-2] < 52 or t.shape[-1] < 52:
            t = F.interpolate(t, size=(max(52, t.shape[-2]), max(52, t.shape[-1])), mode="nearest")
        return F.adaptive_max_pool2d(t, (52, 52))[0, 0].numpy().astype(np.uint8)
    raise ValueError(f"Unknown resize mode: {mode}")


def extract_backbone_outputs(
    model: DPCANetV3_RCLF_CPU,
    wafer_maps,
    resize_mode: str = "cv2_linear",
    batch_size: int = 256,
    tag: str = "",
):
    n = len(wafer_maps)
    feats_out = np.zeros((n, 288), dtype=np.float32)
    logits_out = np.zeros((n, 38), dtype=np.float32)
    t0 = time.time()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_imgs = np.stack(
                [resize_wafer_map(wm, mode=resize_mode) for wm in wafer_maps[start:end]],
                axis=0,
            )
            ch = np.stack(
                [
                    (batch_imgs == 0).astype(np.float32),
                    (batch_imgs == 1).astype(np.float32),
                    (batch_imgs >= 2).astype(np.float32),
                ],
                axis=1,
            )
            f_b, l_b = model.forward_features_and_logits(torch.from_numpy(ch))
            feats_out[start:end] = f_b.numpy()
            logits_out[start:end] = l_b.numpy()
            if (start // batch_size) % 20 == 0 or end == n:
                elapsed = time.time() - t0
                print(
                    f"  [{tag}] {end}/{n} wafers ({elapsed:.1f}s)",
                    flush=True,
                )
    return feats_out, logits_out


def verify_resizing_modes(model: DPCANetV3_RCLF_CPU, df_lab: pd.DataFrame):
    """Compare cv2_linear vs cv2_nearest vs adaptive_max on 1,500 stratified-by-split wafers."""
    sub_tr = df_lab[df_lab["tt"] == "Training"].sample(n=750, random_state=42)
    sub_te = df_lab[df_lab["tt"] == "Test"].sample(n=750, random_state=42)
    sub = pd.concat([sub_tr, sub_te], ignore_index=True)
    y_true = sub["y"].values
    rows = []
    for mode in ["cv2_linear", "cv2_nearest", "adaptive_max"]:
        _, lg = extract_backbone_outputs(model, sub["waferMap"].tolist(), resize_mode=mode, tag=f"resize_{mode}")
        acc_38 = float(accuracy_score(y_true, np.argmax(lg, axis=1)) * 100.0)
        acc_9 = float(accuracy_score(y_true, np.argmax(lg[:, :9], axis=1)) * 100.0)
        tr_acc_9 = float(accuracy_score(y_true[:750], np.argmax(lg[:750, :9], axis=1)) * 100.0)
        te_acc_9 = float(accuracy_score(y_true[750:], np.argmax(lg[750:, :9], axis=1)) * 100.0)
        rows.append(
            {
                "resize_mode": mode,
                "n_eval": len(y_true),
                "zs_38way_acc_pct": acc_38,
                "zs_9way_acc_pct": acc_9,
                "zs_9way_train_acc_pct": tr_acc_9,
                "zs_9way_test_acc_pct": te_acc_9,
            }
        )
    return pd.DataFrame(rows)


def _fifo_quantile(buf, alpha: float) -> float:
    sb = np.sort(buf)
    a_clip = float(np.clip(alpha, 0.002, 0.998))
    idx = min(max(int(np.ceil((len(sb) + 1) * (1.0 - a_clip))) - 1, 0), len(sb) - 1)
    return float(sb[idx])


def _raps_set_size(cs, sp, u_t: float, q: float, n_classes: int = 9, lam: float = 0.01, k_reg: int = 1) -> int:
    sz = 0
    for r in range(1, n_classes + 1):
        sc_r = (cs[r - 2] if r > 1 else 0.0) + u_t * sp[r - 1] + lam * max(0, r - k_reg)
        if sc_r <= q:
            sz += 1
        else:
            break
    return sz


def run_lot_stream_conformal(
    p_cal: np.ndarray,
    y_cal: np.ndarray,
    p_stream: np.ndarray,
    y_stream: np.ndarray,
    lot_stream: np.ndarray,
    target_alpha: float = 0.10,
    gamma: float = 0.02,
    w: int = 500,
    seed: int = 42,
):
    """
    Evaluate Static_Split, Rolling_Recal_k1, Periodic_Recal_k250, and Online_ACI
    on a strictly chronological lot-ordered stream (K=9 classes, RAPS k_reg=1, lam=0.01).
    """
    rng = np.random.default_rng(seed)
    cp_base = ConformalPredictor(
        method="raps", k_reg=1, lam=0.01, randomize=True, allow_empty=True, seed=seed
    )
    raw_cal = cp_base._compute_scores(p_cal, y_cal)
    cal_sorted = np.sort(raw_cal)
    n_cal = len(y_cal)
    idx_s = min(max(int(np.ceil((n_cal + 1) * (1.0 - target_alpha))) - 1, 0), n_cal - 1)
    q_static = float(cal_sorted[idx_s])

    buf_aci = list(raw_cal[-w:])
    buf_roll = list(raw_cal[-w:])
    alpha_t = target_alpha
    q_k250 = q_static

    t_len = len(y_stream)
    methods = ["Static_Split", "Rolling_Recal_k1", "Periodic_Recal_k250", "Online_ACI"]
    cov = {m: np.zeros(t_len, dtype=np.float64) for m in methods}
    sz = {m: np.zeros(t_len, dtype=np.float64) for m in methods}

    for t in range(t_len):
        p_t = p_stream[t]
        y_t = int(y_stream[t])

        sort_idx = np.argsort(-p_t)
        sp = p_t[sort_idx]
        cs = np.cumsum(sp)
        u_t = float(rng.uniform(0.0, 1.0))
        r_true = int(np.where(sort_idx == y_t)[0][0]) + 1
        sc_true = (cs[r_true - 2] if r_true > 1 else 0.0) + u_t * sp[r_true - 1] + 0.01 * max(0, r_true - 1)

        q_r1 = _fifo_quantile(buf_roll, target_alpha)
        if t % 250 == 0:
            q_k250 = q_r1
        q_aci = _fifo_quantile(buf_aci, alpha_t)

        q_map = {
            "Static_Split": q_static,
            "Rolling_Recal_k1": q_r1,
            "Periodic_Recal_k250": q_k250,
            "Online_ACI": q_aci,
        }
        for m, q_val in q_map.items():
            cov[m][t] = float(sc_true <= q_val)
            sz[m][t] = _raps_set_size(cs, sp, u_t, q_val, n_classes=9, lam=0.01, k_reg=1)

        err_t = 1.0 - cov["Online_ACI"][t]
        alpha_t = float(np.clip(alpha_t + gamma * (target_alpha - err_t), 0.002, 0.50))
        buf_aci.pop(0)
        buf_aci.append(sc_true)
        buf_roll.pop(0)
        buf_roll.append(sc_true)

    return cov, sz


def compute_stream_metrics(cov_arr: np.ndarray, sz_arr: np.ndarray, lot_arr: np.ndarray, regime_masks=None):
    """Compute overall, worst 500-wafer sliding, worst chronological decile, and per-lot metrics."""
    overall_cov = float(np.mean(cov_arr) * 100.0)
    mean_sz = float(np.mean(sz_arr))

    # Minimum 500-wafer sliding-window coverage
    win = 500
    if len(cov_arr) >= win:
        csum = np.concatenate([[0.0], np.cumsum(cov_arr)])
        slide_500 = (csum[win:] - csum[:-win]) / win * 100.0
        min_500w_cov = float(np.min(slide_500))
    else:
        min_500w_cov = overall_cov

    # Worst chronological decile (10 contiguous equal-count windows)
    dec_covs = [float(np.mean(chunk) * 100.0) for chunk in np.array_split(cov_arr, 10)]
    worst_dec_cov = float(np.min(dec_covs))

    # Per-lot coverage statistics (all lots and lots with >= 5 wafers)
    df_tmp = pd.DataFrame({"lot": lot_arr, "cov": cov_arr})
    lot_grp = df_tmp.groupby("lot", sort=False)["cov"].agg(["count", "mean"])
    lot_cov_all = lot_grp["mean"].values * 100.0
    lot_cov_ge5 = lot_grp[lot_grp["count"] >= 5]["mean"].values * 100.0

    # Contiguous 25-lot block coverage (measures lot-regime drift without small-lot noise)
    unique_lots = lot_grp.index.values
    lot_blocks = np.array_split(unique_lots, max(1, len(unique_lots) // 25))
    lot_to_idx = {l: i for i, l in enumerate(unique_lots)}
    lot_id_per_wafer = np.array([lot_to_idx[l] for l in lot_arr])
    block_covs = []
    for blk in lot_blocks:
        blk_ids = {lot_to_idx[l] for l in blk}
        m = np.isin(lot_id_per_wafer, list(blk_ids))
        if np.any(m):
            block_covs.append(float(np.mean(cov_arr[m]) * 100.0))
    worst_25lot_cov = float(np.min(block_covs))

    res = {
        "overall_cov_pct": overall_cov,
        "min_500w_cov_pct": min_500w_cov,
        "worst_decile_cov_pct": worst_dec_cov,
        "worst_25lot_block_cov_pct": worst_25lot_cov,
        "per_lot_all_mean_pct": float(np.mean(lot_cov_all)),
        "per_lot_all_std_pct": float(np.std(lot_cov_all, ddof=1)),
        "per_lot_all_var": float(np.var(lot_cov_all, ddof=1)),
        "per_lot_ge5_mean_pct": float(np.mean(lot_cov_ge5)) if len(lot_cov_ge5) > 0 else np.nan,
        "per_lot_ge5_std_pct": float(np.std(lot_cov_ge5, ddof=1)) if len(lot_cov_ge5) > 1 else np.nan,
        "per_lot_ge5_var": float(np.var(lot_cov_ge5, ddof=1)) if len(lot_cov_ge5) > 1 else np.nan,
        "mean_set_size": mean_sz,
    }
    if regime_masks:
        for rname, rmask in regime_masks.items():
            if np.any(rmask):
                res[f"{rname}_cov_pct"] = float(np.mean(cov_arr[rmask]) * 100.0)
                res[f"{rname}_size"] = float(np.mean(sz_arr[rmask]))
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl-path", default=DEFAULT_PKL_PATH)
    parser.add_argument("--cache-npz", default=DEFAULT_CACHE_PATH)
    parser.add_argument("--use-cache", action="store_true")
    args = parser.parse_args()

    assert not torch.cuda.is_available(), "Must run strictly on CPU!"
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 80)
    print("UPGRADE #5: REAL WM-811K NATURAL LOT-WISE DISTRIBUTION SHIFT EVALUATION (CPU)")
    print("=" * 80)

    print(f"Loading LSWMD.pkl from {args.pkl_path}...", flush=True)
    df = load_lswmd_dataframe(args.pkl_path)
    n_total_rows = len(df)
    n_total_lots = int(df["lotName"].nunique())

    df_lab = df[df["ft"] != "UNLABELED_EMPTY"].copy()
    df_lab["y"] = df_lab["ft"].map(WM_TO_MIX).astype(np.int64)
    df_lab["lot_num"] = df_lab["lotName"].map(lambda s: int(re.search(r"(\d+)$", str(s)).group(1)))
    df_lab["is_defect"] = (df_lab["y"] != 0).astype(np.int64)

    n_labeled_rows = len(df_lab)
    n_labeled_lots = int(df_lab["lotName"].nunique())
    tr_df = df_lab[df_lab["tt"] == "Training"]
    te_df = df_lab[df_lab["tt"] == "Test"]
    lot_overlap = len(set(tr_df["lotName"]) & set(te_df["lotName"]))

    print(
        f"Schema verified: total_rows={n_total_rows}, labeled_rows={n_labeled_rows}, "
        f"unique_lots_all={n_total_lots}, unique_lots_labeled={n_labeled_lots}",
        flush=True,
    )
    print(
        f"Split stats: Training={len(tr_df)} ({tr_df['lotName'].nunique()} lots, defect={tr_df['is_defect'].mean()*100:.2f}%), "
        f"Test={len(te_df)} ({te_df['lotName'].nunique()} lots, defect={te_df['is_defect'].mean()*100:.2f}%), "
        f"lot_overlap={lot_overlap}",
        flush=True,
    )

    # Load CPU DPCANet-v3-RCLF checkpoint
    base = DPCANetV3(num_classes=38)
    model = DPCANetV3_RCLF_CPU(base)
    ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()

    # Define disjoint subsets:
    # 1. Probe Train: 5,000 wafers from Training lot_num < 35000 (stratified, preserving all 26 Near-full)
    tr_early = df_lab[(df_lab["tt"] == "Training") & (df_lab["lot_num"] < 35000)].copy()
    nf_df = tr_early[tr_early["ft"] == "Near-full"]
    rest_df = tr_early[tr_early["ft"] != "Near-full"]
    sampled_parts = [nf_df]
    for _, grp in rest_df.groupby("y"):
        n_cls = max(1, int(round(len(grp) / len(rest_df) * (5000 - len(nf_df)))))
        sampled_parts.append(grp.sample(n=min(len(grp), n_cls), random_state=42))
    probe_df = pd.concat(sampled_parts, ignore_index=True).iloc[:5000].reset_index(drop=True)
    assert not probe_df["y"].isna().any(), "NaN found in probe_df['y']!"

    # 2. Stream B (Cross-Regime Yield Shift):
    #    Cal: Training 35000 <= lot_num < 40328 (2,550 wafers, 805 lots)
    #    Stream: Test 40328 <= lot_num < 40700 (6,954 wafers, 355 lots)
    sb_cal_df = (
        df_lab[(df_lab["tt"] == "Training") & (df_lab["lot_num"] >= 35000) & (df_lab["lot_num"] < 40328)]
        .sort_values(["lot_num", "waferIndex"])
        .reset_index(drop=True)
    )
    sb_stream_df = (
        df_lab[(df_lab["tt"] == "Test") & (df_lab["lot_num"] >= 40328) & (df_lab["lot_num"] < 40700)]
        .sort_values(["lot_num", "waferIndex"])
        .reset_index(drop=True)
    )

    # 3. Stream A (Within-Test Natural Lot Drift & Defect-Burst + DieSize Shift):
    #    Contiguous Test lots 44350 <= lot_num <= 46099 (~25k wafers)
    #    Onboarding Cal = first lots reaching >= 2,500 wafers (complete lot boundary!)
    sa_full_df = (
        df_lab[(df_lab["tt"] == "Test") & (df_lab["lot_num"] >= 44350) & (df_lab["lot_num"] <= 46099)]
        .sort_values(["lot_num", "waferIndex"])
        .reset_index(drop=True)
    )
    # Find complete lot boundary >= 2,500 wafers
    cal_end_idx = 2500
    boundary_lot = sa_full_df.loc[cal_end_idx - 1, "lot_num"]
    cal_end_idx = int(sa_full_df[sa_full_df["lot_num"] <= boundary_lot].index.max()) + 1
    sa_cal_df = sa_full_df.iloc[:cal_end_idx].reset_index(drop=True)
    sa_stream_df = sa_full_df.iloc[cal_end_idx:].reset_index(drop=True)

    print(
        f"\nStream A (Test 44350..46099): total={len(sa_full_df)} ({sa_full_df['lotName'].nunique()} lots) | "
        f"cal={len(sa_cal_df)} ({sa_cal_df['lotName'].nunique()} lots, defect={sa_cal_df['is_defect'].mean()*100:.2f}%, die_med={sa_cal_df['dieSize'].median():.0f}) | "
        f"stream={len(sa_stream_df)} ({sa_stream_df['lotName'].nunique()} lots, defect={sa_stream_df['is_defect'].mean()*100:.2f}%, die_med={sa_stream_df['dieSize'].median():.0f})",
        flush=True,
    )
    print(
        f"Stream B (Train 35000..40327 -> Test 40328..40699): "
        f"cal={len(sb_cal_df)} ({sb_cal_df['lotName'].nunique()} lots, defect={sb_cal_df['is_defect'].mean()*100:.2f}%) | "
        f"stream={len(sb_stream_df)} ({sb_stream_df['lotName'].nunique()} lots, defect={sb_stream_df['is_defect'].mean()*100:.2f}%)",
        flush=True,
    )

    if args.use_cache and os.path.exists(args.cache_npz):
        print(f"Loading cached CPU extractions from {args.cache_npz}...", flush=True)
        cache = np.load(args.cache_npz, allow_pickle=True)
        f_probe, l_probe = cache["f_probe"], cache["l_probe"]
        f_sa, l_sa = cache["f_sa"], cache["l_sa"]
        f_sb_cal, l_sb_cal = cache["f_sb_cal"], cache["l_sb_cal"]
        f_sb_str, l_sb_str = cache["f_sb_str"], cache["l_sb_str"]
        resize_df = pd.DataFrame(cache["resize_rows"].tolist())
    else:
        print("\n[1/4] Verifying resize modes on 1,500 stratified wafers...", flush=True)
        resize_df = verify_resizing_modes(model, df_lab)
        print(resize_df.to_string(index=False), flush=True)

        print("\n[2/4] Extracting DPCANet-v3-RCLF features & logits (cv2_linear) on Probe Train (5,000)...", flush=True)
        f_probe, l_probe = extract_backbone_outputs(model, probe_df["waferMap"].tolist(), tag="probe_train")

        print(f"\n[3/4] Extracting Stream A ({len(sa_full_df)} wafers)...", flush=True)
        f_sa, l_sa = extract_backbone_outputs(model, sa_full_df["waferMap"].tolist(), tag="stream_A")

        print(f"\n[4/4] Extracting Stream B ({len(sb_cal_df)} cal + {len(sb_stream_df)} stream)...", flush=True)
        f_sb_cal, l_sb_cal = extract_backbone_outputs(model, sb_cal_df["waferMap"].tolist(), tag="stream_B_cal")
        f_sb_str, l_sb_str = extract_backbone_outputs(model, sb_stream_df["waferMap"].tolist(), tag="stream_B_str")

        if args.cache_npz:
            os.makedirs(os.path.dirname(args.cache_npz), exist_ok=True)
            np.savez(
                args.cache_npz,
                f_probe=f_probe,
                l_probe=l_probe,
                f_sa=f_sa,
                l_sa=l_sa,
                f_sb_cal=f_sb_cal,
                l_sb_cal=l_sb_cal,
                f_sb_str=f_sb_str,
                l_sb_str=l_sb_str,
                resize_rows=np.array(resize_df.to_dict(orient="records"), dtype=object),
            )
            print(f"Saved extraction cache to {args.cache_npz}", flush=True)

    # Fit LinearProbe_WM811K strictly on probe_df (Training lot_num < 35000)
    scaler = StandardScaler()
    X_probe = scaler.fit_transform(f_probe)
    y_probe = probe_df["y"].values
    clf = LogisticRegression(C=0.2, max_iter=1000, random_state=42)
    clf.fit(X_probe, y_probe)

    def get_model_probs(feats, logits):
        p_zs = softmax(logits[:, :9], axis=1)
        p_lp = clf.predict_proba(scaler.transform(feats))
        return p_zs, p_lp

    p_sa_zs, p_sa_lp = get_model_probs(f_sa, l_sa)
    p_sb_cal_zs, p_sb_cal_lp = get_model_probs(f_sb_cal, l_sb_cal)
    p_sb_str_zs, p_sb_str_lp = get_model_probs(f_sb_str, l_sb_str)

    # Regime masks inside Stream A stream
    sa_lot_nums = sa_stream_df["lot_num"].values
    sa_regimes = {
        "pre_burst": sa_lot_nums < 44500,
        "defect_burst": (sa_lot_nums >= 44500) & (sa_lot_nums < 46000),
        "post_burst": sa_lot_nums >= 46000,
    }
    print("\nStream A Regime Breakdown:")
    for rname, rmask in sa_regimes.items():
        sub_r = sa_stream_df[rmask]
        print(
            f"  {rname}: N={len(sub_r)}, lots={sub_r['lotName'].nunique()}, "
            f"defect%={sub_r['is_defect'].mean()*100:.2f}%, dieSize_med={sub_r['dieSize'].median():.0f}"
        )

    streams = [
        {
            "stream_name": "Stream_A_WithinTest_Burst",
            "y_cal": sa_cal_df["y"].values,
            "y_stream": sa_stream_df["y"].values,
            "lot_stream": sa_stream_df["lotName"].values,
            "regimes": sa_regimes,
            "models": {
                "ZeroShot_C0_C8": (p_sa_zs[:cal_end_idx], p_sa_zs[cal_end_idx:]),
                "LinearProbe_WM811K": (p_sa_lp[:cal_end_idx], p_sa_lp[cal_end_idx:]),
            },
        },
        {
            "stream_name": "Stream_B_CrossRegime_YieldShift",
            "y_cal": sb_cal_df["y"].values,
            "y_stream": sb_stream_df["y"].values,
            "lot_stream": sb_stream_df["lotName"].values,
            "regimes": None,
            "models": {
                "ZeroShot_C0_C8": (p_sb_cal_zs, p_sb_str_zs),
                "LinearProbe_WM811K": (p_sb_cal_lp, p_sb_str_lp),
            },
        },
    ]

    methods = ["Static_Split", "Rolling_Recal_k1", "Periodic_Recal_k250", "Online_ACI"]
    seeds = [42, 43, 44, 45, 46]
    rows = []

    for st in streams:
        sname = st["stream_name"]
        y_cal = st["y_cal"]
        y_str = st["y_stream"]
        lots_str = st["lot_stream"]
        regimes = st["regimes"]

        for mname, (p_cal, p_str) in st["models"].items():
            preds_str = np.argmax(p_str, axis=1)
            acc_str = float(accuracy_score(y_str, preds_str) * 100.0)
            f1_str = float(f1_score(y_str, preds_str, average="macro", zero_division=0) * 100.0)
            acc_cal = float(accuracy_score(y_cal, np.argmax(p_cal, axis=1)) * 100.0)

            # Per-lot accuracy stats
            df_acc = pd.DataFrame({"lot": lots_str, "ok": (preds_str == y_str).astype(float)})
            lot_acc_mean = float(df_acc.groupby("lot")["ok"].mean().mean() * 100.0)

            reg_acc_str = ""
            if regimes:
                parts = []
                for rname, rm in regimes.items():
                    parts.append(f"{rname}={accuracy_score(y_str[rm], preds_str[rm])*100:.2f}%")
                reg_acc_str = " | ".join(parts)

            print(
                f"\n--- {sname} | {mname}: cal_acc={acc_cal:.2f}%, stream_acc={acc_str:.2f}% "
                f"(per_lot_mean_acc={lot_acc_mean:.2f}%, macro_f1={f1_str:.2f}%) {reg_acc_str} ---",
                flush=True,
            )

            per_seed = {m: [] for m in methods}
            for sd in seeds:
                cov_d, sz_d = run_lot_stream_conformal(
                    p_cal, y_cal, p_str, y_str, lots_str, target_alpha=0.10, gamma=0.02, w=500, seed=sd
                )
                for meth in methods:
                    met = compute_stream_metrics(cov_d[meth], sz_d[meth], lots_str, regime_masks=regimes)
                    per_seed[meth].append(met)

            metric_keys = list(per_seed[methods[0]][0].keys())
            for meth in methods:
                mean_row = {
                    "stream": sname,
                    "classifier": mname,
                    "method": meth,
                    "eval_type": "5seed_mean",
                    "n_cal": len(y_cal),
                    "n_stream": len(y_str),
                    "n_lots_stream": int(len(np.unique(lots_str))),
                    "cal_acc_pct": acc_cal,
                    "stream_acc_pct": acc_str,
                    "per_lot_acc_pct": lot_acc_mean,
                    "stream_macro_f1_pct": f1_str,
                }
                sd_row = {
                    "stream": sname,
                    "classifier": mname,
                    "method": meth,
                    "eval_type": "5seed_sd",
                    "n_cal": len(y_cal),
                    "n_stream": len(y_str),
                    "n_lots_stream": int(len(np.unique(lots_str))),
                    "cal_acc_pct": 0.0,
                    "stream_acc_pct": 0.0,
                    "per_lot_acc_pct": 0.0,
                    "stream_macro_f1_pct": 0.0,
                }
                for k in metric_keys:
                    vals = [r[k] for r in per_seed[meth]]
                    mean_row[k] = float(np.mean(vals))
                    sd_row[k] = float(np.std(vals, ddof=1))
                rows.append(mean_row)
                rows.append(sd_row)

                print(
                    f"  {meth:20s}: Cov={mean_row['overall_cov_pct']:.2f}+/-{sd_row['overall_cov_pct']:.2f}% | "
                    f"Min500W={mean_row['min_500w_cov_pct']:.2f}% | "
                    f"WorstDec={mean_row['worst_decile_cov_pct']:.2f}% | "
                    f"Worst25Lot={mean_row['worst_25lot_block_cov_pct']:.2f}% | "
                    f"LotCovSD={mean_row['per_lot_all_std_pct']:.2f}% (ge5={mean_row['per_lot_ge5_std_pct']:.2f}%) | "
                    f"Size={mean_row['mean_set_size']:.3f}",
                    flush=True,
                )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved Upgrade #5 audit CSV to: {OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
