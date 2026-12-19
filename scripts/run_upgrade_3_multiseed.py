"""
run_upgrade_3_multiseed.py

Upgrade #3: Multi-seed independent training and audited evaluation of DPCANet-v3-RCLF
on the exact P2 split (27,370 train / 3,042 val+cal / 7,603 test, random_state=42).

Protocol:
- Seeds: [101, 202, 303]
- Stage 1: 26 epochs of DPCANetV3 (lr=9e-4, AdamW wd=1e-4, CosineAnnealingLR,
  CrossEntropyLoss(label_smoothing=0.015), AMP). Best Stage-1 checkpoint selected
  strictly by val_acc on the 3,042 validation set.
- Stage 2: 12 epochs of DPCANetV3_RCLF warm-started from Stage 1
  (lr=1.8e-4, w_confused=2.2, w_prim=0.3, differential LR 0.4x backbone / 2.0x head).
  Best Stage-2 checkpoint selected strictly by val_err (tie-breaker: val_loss)
  on the 3,042 validation set — NEVER using test_err.
- Evaluation: Deterministic D4 8-view averaging (tau=1.0) on val (3,042) and test (7,603):
  - D4 argmax error count, accuracy (%), macro-F1 (%)
  - Randomized RAPS (alpha=0.01, allow_empty=True)
  - Operational Non-Empty RAPS (alpha=0.01, allow_empty=False)
  - Flat ledger loss (c_e=10000, c_r=50) & detailed ledger loss (c_e=10000, c_c=200, c_s=500, c_r=50)
  - Matched-volume Max-Softmax misses & flat/detailed loss
  - Paired McNemar test vs saved trial02_audited_predictions.npz (tau=1.0, 80 errors)
  - Mean +/- sample SD across the 3 val-selected seeds

Outputs:
- Checkpoints (temporary, gitignored *.pt): conformal_wafer/results/option_b_audit/checkpoints/
- CSV audit: conformal_wafer/results/option_b_audit/multiseed_dpcanet_audit.csv
"""

import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from conformal_wafer.experiments_sota.train_dpcanet_v3 import DPCANetV3
from conformal_wafer.experiments_surpass.fast_data import WaferTensorDataset
from conformal_wafer.experiments_surpass.train_trial_02_finetune import (
    CONFUSED_CLASSES,
    DPCANetV3_RCLF,
)
from conformal_wafer.src.conformal import ConformalPredictor
from conformal_wafer.src.dataset import CLASS_DEFINITIONS
from scripts.run_upgrades_2_4_cpu_audit import build_cost_matrices, score_decisions

OUT_DIR = os.path.join(ROOT_DIR, "conformal_wafer", "results", "option_b_audit")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
DATA_PATH = os.path.join(ROOT_DIR, "conformal_wafer", "data", "Wafer_Map_Datasets.npz")
TRIAL02_NPZ = os.path.join(OUT_DIR, "trial02_audited_predictions.npz")
OUT_CSV = os.path.join(OUT_DIR, "multiseed_dpcanet_audit.csv")

SEEDS = [101, 202, 303]


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_device() -> str:
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.55)
        torch.backends.cudnn.benchmark = True
        return "cuda"
    return "cpu"


def load_p2_tensors():
    """Load Wafer_Map_Datasets.npz and verify exact P2 split against trial02_audited_predictions.npz."""
    raw = np.load(DATA_PATH, allow_pickle=True)
    images = raw["arr_0"]
    y_vecs = raw["arr_1"]

    vec_map = {tuple(vec): idx for idx, (_, _, vec, _) in enumerate(CLASS_DEFINITIONS)}
    y = np.array([vec_map[tuple(v.tolist())] for v in y_vecs], dtype=np.int64)

    n_total = len(images)
    train_full_idx, test_idx = train_test_split(
        np.arange(n_total), test_size=0.20, stratify=y, random_state=42
    )
    train_idx, val_idx = train_test_split(
        train_full_idx, test_size=0.10, stratify=y[train_full_idx], random_state=42
    )

    t02 = np.load(TRIAL02_NPZ)
    assert len(train_idx) == 27370 and len(val_idx) == 3042 and len(test_idx) == 7603
    assert np.array_equal(y[val_idx], t02["y_val"]), "P2 y_val mismatch vs trial02!"
    assert np.array_equal(y[test_idx], t02["y_test"]), "P2 y_test mismatch vs trial02!"
    print(
        f"Verified exact P2 split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)} "
        f"(matches trial02_audited_predictions.npz)",
        flush=True,
    )

    ch0 = (images == 0).astype(np.float32)
    ch1 = (images == 1).astype(np.float32)
    ch2 = (images >= 2).astype(np.float32)
    tensors = torch.from_numpy(np.stack([ch0, ch1, ch2], axis=1))
    labels = torch.from_numpy(y)
    prim_labels = torch.from_numpy(y_vecs.astype(np.float32))

    return {
        "train_ds": WaferTensorDataset(
            tensors[train_idx], labels[train_idx], prim_labels[train_idx], augment=True
        ),
        "val_ds": WaferTensorDataset(
            tensors[val_idx], labels[val_idx], prim_labels[val_idx], augment=False
        ),
        "test_ds": WaferTensorDataset(
            tensors[test_idx], labels[test_idx], prim_labels[test_idx], augment=False
        ),
        "y_val": y[val_idx],
        "y_test": y[test_idx],
        "trial02_test_tau1": t02["p_test_tau1"],
    }


def make_loaders(p2_data, seed: int, batch_size: int = 128):
    gen = torch.Generator()
    gen.manual_seed(seed)
    return {
        "train": DataLoader(
            p2_data["train_ds"],
            batch_size=batch_size,
            shuffle=True,
            pin_memory=True,
            generator=gen,
        ),
        "val": DataLoader(
            p2_data["val_ds"], batch_size=batch_size, shuffle=False, pin_memory=True
        ),
        "test": DataLoader(
            p2_data["test_ds"], batch_size=batch_size, shuffle=False, pin_memory=True
        ),
        "y_val": p2_data["y_val"],
        "y_test": p2_data["y_test"],
    }


def evaluate_d4_rclf(model, loader, device: str):
    """Deterministic D4 8-view probability averaging (tau=1.0) for DPCANetV3_RCLF."""
    model.eval()
    all_probs, targets = [], []
    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device, non_blocking=True)
            sum_p = torch.zeros((x.size(0), 38), dtype=torch.float32, device=device)
            for k in range(4):
                xk = torch.rot90(x, k, [2, 3])
                for flip in (False, True):
                    xv = torch.flip(xk, [3]) if flip else xk
                    with autocast("cuda", enabled=(device == "cuda")):
                        logits, _ = model(xv)
                    sum_p = sum_p + F.softmax(logits.float(), dim=1)
            all_probs.append((sum_p / 8.0).cpu().numpy())
            targets.append(y.numpy())
    probs = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(targets, axis=0)
    preds = np.argmax(probs, axis=1)
    acc = float(accuracy_score(y_true, preds))
    err = int(np.sum(preds != y_true))
    f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    return probs, y_true, acc, err, f1


def train_stage1(seed: int, loaders, device: str, epochs: int = 26, lr: float = 9e-4):
    print(f"\n[Seed {seed}] Stage 1: Training DPCANetV3 for {epochs} epochs (lr={lr})...", flush=True)
    model = DPCANetV3(num_classes=38).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Seed {seed}] DPCANetV3 trainable params: {n_params:,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = GradScaler("cuda", enabled=(device == "cuda"))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.015)

    best_val_acc = -1.0
    best_epoch = -1
    ckpt_path = os.path.join(CKPT_DIR, f"dpcanet_v3_seed{seed}_best.pt")

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        total_loss, n_samples = 0.0, 0
        for x, y, _ in loaders["train"]:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=(device == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * x.size(0)
            n_samples += x.size(0)

        scheduler.step()
        train_loss = total_loss / n_samples

        model.eval()
        val_preds = []
        with torch.no_grad():
            for x, _, _ in loaders["val"]:
                x = x.to(device, non_blocking=True)
                with autocast("cuda", enabled=(device == "cuda")):
                    logits = model(x)
                val_preds.append(torch.argmax(logits, dim=1).cpu().numpy())
        val_preds = np.concatenate(val_preds)
        val_acc = float(accuracy_score(loaders["y_val"], val_preds))

        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = ep
            torch.save(
                {"model_state_dict": model.state_dict(), "val_acc": val_acc, "epoch": ep, "seed": seed},
                ckpt_path,
            )
            marker = " *BEST*"
        if ep == 1 or ep % 5 == 0 or ep >= epochs - 2 or marker:
            print(
                f"  [S1][Seed {seed}] Ep {ep:02d}/{epochs:02d} | Loss {train_loss:.4f} | "
                f"Val Acc {val_acc*100:.2f}%{marker}",
                flush=True,
            )

    dt1 = time.time() - t0
    print(
        f"[Seed {seed}] Stage 1 finished in {dt1:.1f}s ({dt1/60:.2f} min) | "
        f"Best Val Acc: {best_val_acc*100:.3f}% @ ep {best_epoch}",
        flush=True,
    )
    return ckpt_path, best_val_acc, best_epoch, dt1


def train_stage2(
    seed: int,
    stage1_ckpt: str,
    loaders,
    device: str,
    epochs: int = 12,
    lr: float = 1.8e-4,
    w_confused: float = 2.2,
    w_prim: float = 0.3,
):
    print(
        f"\n[Seed {seed}] Stage 2: Fine-tuning DPCANetV3_RCLF for {epochs} epochs "
        f"(lr={lr}, w_confused={w_confused}, w_prim={w_prim})...",
        flush=True,
    )
    base_m = DPCANetV3(num_classes=38).to(device)
    ckpt = torch.load(stage1_ckpt, map_location=device, weights_only=False)
    base_m.load_state_dict(ckpt["model_state_dict"])

    model = DPCANetV3_RCLF(base_m).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Seed {seed}] DPCANetV3_RCLF trainable params: {n_params:,}", flush=True)

    backbone_params = [
        p for n, p in model.named_parameters() if "head_prim" not in n and "gate_prim" not in n
    ]
    head_params = [
        p for n, p in model.named_parameters() if "head_prim" in n or "gate_prim" in n
    ]
    optimizer = torch.optim.AdamW(
        [{"params": backbone_params, "lr": lr * 0.4}, {"params": head_params, "lr": lr * 2.0}],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = GradScaler("cuda", enabled=(device == "cuda"))
    bce_loss_fn = nn.BCEWithLogitsLoss()

    class_weights = torch.ones(38, dtype=torch.float32, device=device)
    for c in CONFUSED_CLASSES:
        class_weights[c] = w_confused

    def custom_loss(logits, prim_logits, y_target, prim_target):
        ce = F.cross_entropy(logits, y_target, reduction="none", label_smoothing=0.015)
        p = torch.exp(-ce)
        focal_w = (1.0 - p) ** 1.5
        w = class_weights[y_target]
        loss_ce = torch.mean(focal_w * w * ce)
        loss_bce = bce_loss_fn(prim_logits, prim_target)
        return loss_ce + w_prim * loss_bce

    best_key = (10**9, float("inf"))  # (val_err, val_loss) strictly on 3,042 val set
    best_val_err = 10**9
    best_val_acc = 0.0
    best_epoch = -1
    ckpt_path = os.path.join(CKPT_DIR, f"dpcanet_v3_rclf_seed{seed}_best.pt")

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        total_loss, n_samples = 0.0, 0
        for x, y, y_prim in loaders["train"]:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            y_prim = y_prim.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=(device == "cuda")):
                logits, prim_logits = model(x)
                loss = custom_loss(logits, prim_logits, y, y_prim)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * x.size(0)
            n_samples += x.size(0)

        scheduler.step()
        train_loss = total_loss / n_samples

        # Strict validation-only checkpoint selection
        model.eval()
        v_preds = []
        val_loss_sum = 0.0
        with torch.no_grad():
            for x, y, y_prim in loaders["val"]:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                y_prim = y_prim.to(device, non_blocking=True)
                with autocast("cuda", enabled=(device == "cuda")):
                    l, pl = model(x)
                    vl = custom_loss(l, pl, y, y_prim)
                val_loss_sum += float(vl.item()) * x.size(0)
                v_preds.append(torch.argmax(l, dim=1).cpu().numpy())
        v_preds = np.concatenate(v_preds)
        val_err = int(np.sum(v_preds != loaders["y_val"]))
        val_acc = (1.0 - val_err / len(loaders["y_val"])) * 100.0
        val_loss = val_loss_sum / len(loaders["y_val"])

        marker = ""
        if (val_err, val_loss) < best_key:
            best_key = (val_err, val_loss)
            best_val_err = val_err
            best_val_acc = val_acc
            best_epoch = ep
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "val_err": val_err,
                    "val_acc": val_acc,
                    "val_loss": val_loss,
                    "epoch": ep,
                    "seed": seed,
                },
                ckpt_path,
            )
            marker = " *BEST*"

        print(
            f"  [S2][Seed {seed}] Ep {ep:02d}/{epochs:02d} | Loss {train_loss:.4f} | "
            f"Val Loss {val_loss:.4f} | Val Errs {val_err:3d} ({val_acc:.2f}%){marker}",
            flush=True,
        )

    dt2 = time.time() - t0
    print(
        f"[Seed {seed}] Stage 2 finished in {dt2:.1f}s ({dt2/60:.2f} min) | "
        f"Best Val Errs: {best_val_err} ({best_val_acc:.3f}%) @ ep {best_epoch}",
        flush=True,
    )
    return ckpt_path, model, n_params, best_val_err, best_val_acc, best_epoch, dt2


def mcnemar_pair(pred_a_correct: np.ndarray, pred_b_correct: np.ndarray):
    """Exact binomial McNemar + continuity-corrected chi2 on paired boolean correctness arrays."""
    b = int(np.sum(pred_a_correct & (~pred_b_correct)))   # A right, B wrong
    c = int(np.sum((~pred_a_correct) & pred_b_correct))  # A wrong, B right
    n_disc = b + c
    if n_disc == 0:
        return b, c, 1.0, 0.0, 1.0
    p_exact = float(stats.binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    chi2_cc = float((max(abs(b - c) - 1.0, 0.0) ** 2) / n_disc)
    p_chi2_cc = float(stats.chi2.sf(chi2_cc, df=1))
    return b, c, p_exact, chi2_cc, p_chi2_cc


def evaluate_seed_audit(seed: int, pv, yv, pt, yt, trial02_pt, m_4lvl, m_det):
    preds = np.argmax(pt, axis=1)
    d4_err = int(np.sum(preds != yt))
    d4_acc = (1.0 - d4_err / len(yt)) * 100.0
    d4_f1 = float(f1_score(yt, preds, average="macro", zero_division=0) * 100.0)

    # 1. Randomized RAPS (allow_empty=True, alpha=0.01)
    cp_rand = ConformalPredictor(
        method="raps", k_reg=1, lam=0.01, randomize=True, allow_empty=True, seed=42
    )
    cp_rand.calibrate(pv, yv, alphas=[0.01])
    sets_rand = cp_rand.predict(pt, alpha=0.01)
    sizes_rand = np.array([len(s) for s in sets_rand])
    cov_rand = np.array([int(yt[i]) in sets_rand[i] for i in range(len(yt))])
    rand_cov_pct = float(np.mean(cov_rand) * 100.0)
    rand_avg_size = float(np.mean(sizes_rand))
    rand_sing_pct = float(np.mean(sizes_rand == 1) * 100.0)
    rand_empty_cnt = int(np.sum(sizes_rand == 0))

    # 2. Operational Non-Empty RAPS (allow_empty=False, alpha=0.01)
    cp_op = ConformalPredictor(
        method="raps", k_reg=1, lam=0.01, randomize=True, allow_empty=False, seed=42
    )
    cp_op.calibrate(pv, yv, alphas=[0.01])
    sets_op = cp_op.predict(pt, alpha=0.01)
    sizes_op = np.array([len(s) for s in sets_op])
    cov_op = np.array([int(yt[i]) in sets_op[i] for i in range(len(yt))])
    sing_op = sizes_op == 1
    defer_op = sizes_op >= 2
    pred_op = np.array([s[0] if len(s) == 1 else int(preds[i]) for i, s in enumerate(sets_op)])
    sc_raps = score_decisions(yt, defer_op, pred_op, m_4lvl, m_det)

    op_cov_pct = float(np.mean(cov_op) * 100.0)
    op_sing_pct = float(np.mean(sing_op) * 100.0)
    op_prec_pct = float(np.sum(sing_op & cov_op) / np.sum(sing_op) * 100.0) if np.any(sing_op) else 0.0
    op_avg_size = float(np.mean(sizes_op))

    # 3. Matched-volume Max-Softmax at K = defer_op
    k_def = sc_raps["defer"]
    max_pt = np.max(pt, axis=1)
    order = np.argsort(max_pt)
    soft_defer = np.zeros(len(yt), dtype=bool)
    if k_def > 0:
        soft_defer[order[:k_def]] = True
    sc_soft = score_decisions(yt, soft_defer, preds, m_4lvl, m_det)

    # 4. Paired McNemar vs trial02 (80 errors at tau=1.0)
    seed_ok = preds == yt
    t02_ok = np.argmax(trial02_pt, axis=1) == yt
    b, c, p_mc, chi2_cc, p_chi2 = mcnemar_pair(seed_ok, t02_ok)

    return {
        "d4_test_errors": d4_err,
        "d4_test_acc_pct": d4_acc,
        "d4_test_macro_f1_pct": d4_f1,
        "rand_raps_cov_pct": rand_cov_pct,
        "rand_raps_avg_size": rand_avg_size,
        "rand_raps_sing_pct": rand_sing_pct,
        "rand_raps_empty": rand_empty_cnt,
        "op_raps_cov_pct": op_cov_pct,
        "op_raps_sing_pct": op_sing_pct,
        "op_raps_defer": sc_raps["defer"],
        "op_raps_miss": sc_raps["miss"],
        "op_raps_prec_pct": op_prec_pct,
        "op_raps_avg_size": op_avg_size,
        "op_raps_flat_loss": sc_raps["flat_loss"],
        "op_raps_det_loss": sc_raps["det_loss"],
        "soft_matched_miss": sc_soft["miss"],
        "soft_matched_flat_loss": sc_soft["flat_loss"],
        "soft_matched_det_loss": sc_soft["det_loss"],
        "mcnemar_vs_t02_b_seed_only_ok": b,
        "mcnemar_vs_t02_c_t02_only_ok": c,
        "mcnemar_vs_t02_exact_p": p_mc,
        "mcnemar_vs_t02_chi2_cc": chi2_cc,
        "mcnemar_vs_t02_chi2_p": p_chi2,
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)
    device = configure_device()
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'})", flush=True)

    p2_data = load_p2_tensors()
    m_4lvl, m_det = build_cost_matrices()

    rows = []
    for seed in SEEDS:
        print("\n" + "=" * 80, flush=True)
        print(f"RUNNING UPGRADE #3 INDEPENDENT SEED = {seed}", flush=True)
        print("=" * 80, flush=True)
        set_all_seeds(seed)
        loaders = make_loaders(p2_data, seed=seed, batch_size=128)

        s1_ckpt, s1_val_acc, s1_ep, dt1 = train_stage1(seed, loaders, device, epochs=26, lr=9e-4)
        s2_ckpt, _, n_params, s2_val_err, s2_val_acc, s2_ep, dt2 = train_stage2(
            seed, s1_ckpt, loaders, device, epochs=12, lr=1.8e-4, w_confused=2.2, w_prim=0.3
        )

        # Load best val-selected Stage-2 checkpoint for D4 evaluation
        base_m = DPCANetV3(num_classes=38).to(device)
        best_m = DPCANetV3_RCLF(base_m).to(device)
        ck2 = torch.load(s2_ckpt, map_location=device, weights_only=False)
        best_m.load_state_dict(ck2["model_state_dict"])

        pv, yv, val_d4_acc, val_d4_err, _ = evaluate_d4_rclf(best_m, loaders["val"], device)
        pt, yt, test_d4_acc, test_d4_err, test_d4_f1 = evaluate_d4_rclf(best_m, loaders["test"], device)

        audit = evaluate_seed_audit(
            seed, pv, yv, pt, yt, p2_data["trial02_test_tau1"], m_4lvl, m_det
        )
        row = {
            "row_type": "seed",
            "seed": str(seed),
            "params": n_params,
            "s1_best_epoch": s1_ep,
            "s1_best_val_acc_pct": s1_val_acc * 100.0,
            "s1_time_s": dt1,
            "s2_best_epoch": s2_ep,
            "s2_best_val_err": s2_val_err,
            "s2_best_val_acc_pct": s2_val_acc,
            "s2_time_s": dt2,
            "total_time_s": dt1 + dt2,
            "val_d4_errors": val_d4_err,
            "val_d4_acc_pct": val_d4_acc * 100.0,
            **audit,
        }
        rows.append(row)
        print(
            f"\n[Seed {seed} Summary] D4 Val Err={val_d4_err} | D4 Test Err={test_d4_err} "
            f"({test_d4_acc:.3f}%) | Rand RAPS Cov={audit['rand_raps_cov_pct']:.3f}% (sz={audit['rand_raps_avg_size']:.3f}) | "
            f"Op RAPS Cov={audit['op_raps_cov_pct']:.3f}%, Sing={audit['op_raps_sing_pct']:.2f}%, "
            f"Def={audit['op_raps_defer']}, Miss={audit['op_raps_miss']}, "
            f"FlatLoss={audit['op_raps_flat_loss']:.0f}, DetLoss={audit['op_raps_det_loss']:.0f} | "
            f"SoftMiss={audit['soft_matched_miss']}, SoftDetLoss={audit['soft_matched_det_loss']:.0f} | "
            f"McNemar vs T02: b={audit['mcnemar_vs_t02_b_seed_only_ok']}, c={audit['mcnemar_vs_t02_c_t02_only_ok']}, p={audit['mcnemar_vs_t02_exact_p']:.4f}",
            flush=True,
        )

    df_seeds = pd.DataFrame(rows)
    numeric_cols = [c for c in df_seeds.columns if c not in ("row_type", "seed")]
    mean_row = {"row_type": "summary", "seed": "mean"}
    sd_row = {"row_type": "summary", "seed": "sample_sd"}
    for c in numeric_cols:
        vals = df_seeds[c].astype(float).values
        mean_row[c] = float(np.mean(vals))
        sd_row[c] = float(np.std(vals, ddof=1))

    df_out = pd.concat([df_seeds, pd.DataFrame([mean_row, sd_row])], ignore_index=True)
    df_out.to_csv(OUT_CSV, index=False)
    print("\n" + "=" * 80, flush=True)
    print(f"Saved multi-seed audit CSV to: {OUT_CSV}", flush=True)
    print(df_out.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
