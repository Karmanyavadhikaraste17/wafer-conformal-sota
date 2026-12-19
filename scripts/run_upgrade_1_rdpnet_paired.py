"""
run_upgrade_1_rdpnet_paired.py

Upgrade #1: Paired RDP-Net (Liu & Wang 2025 / ZuhaFatima96 implementation) trained
from scratch in FP32 on the EXACT P2 split (27,370 train / 3,042 val+cal / 7,603 test,
random_state=42), wrapped in Constrained 38-Class Valid-Combo Decoding + RAPS, and
compared via exact paired McNemar test against DPCANet-v3-RCLF (trial02, tau=1.0, 80 errors).

Protocol:
- Architecture: RDPNet(output_dim=8, in_channels=1, apply_sigmoid=False, use_dpm=True)
- Loss: AsymmetricLoss(gamma_neg=4, gamma_pos=1, clip=0.05) in FP32
- Optimizer: Adam(lr=1e-3), batch_size=128, 100 epochs (matching ZuhaFatima96 --asl --fp32)
- Strict validation-only checkpoint selection on the 3,042 val set (never touching test).
- Evaluation on 7,603 test set:
  1. Threshold (>= 0.5) 8-bit exact-match micro & macro (C1..C38) accuracy + C0 count
  2. Constrained valid-combo decoding over 38 class vectors V via normalized product prob
  3. Split-conformal RAPS (alpha=0.01, randomized allow_empty=True & operational allow_empty=False)
  4. Matched-volume Max-Softmax deferral & cleanroom ledger loss (flat & detailed)
  5. Exact paired McNemar test (binomtest + continuity-corrected chi2) vs trial02 (tau=1.0)

Outputs:
- Checkpoint (temporary, gitignored *.pt): conformal_wafer/results/option_b_audit/checkpoints/rdpnet_p2_best.pt
- CSV: conformal_wafer/results/option_b_audit/rdpnet_paired_audit.csv
- Predictions NPZ (<5MB): conformal_wafer/results/option_b_audit/rdpnet_paired_predictions.npz
"""

from collections import OrderedDict
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset, TensorDataset

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from conformal_wafer.src.conformal import ConformalPredictor
from conformal_wafer.src.dataset import CLASS_DEFINITIONS
from scripts.run_upgrades_2_4_cpu_audit import build_cost_matrices, score_decisions

OUT_DIR = os.path.join(ROOT_DIR, "conformal_wafer", "results", "option_b_audit")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
DATA_PATH = os.path.join(ROOT_DIR, "conformal_wafer", "data", "Wafer_Map_Datasets.npz")
TRIAL02_NPZ = os.path.join(OUT_DIR, "trial02_audited_predictions.npz")
OUT_CSV = os.path.join(OUT_DIR, "rdpnet_paired_audit.csv")
OUT_NPZ = os.path.join(OUT_DIR, "rdpnet_paired_predictions.npz")


# ---------------------------------------------------------------------------
# Exact ZuhaFatima96 RDPNet & AsymmetricLoss definitions (self-contained)
# ---------------------------------------------------------------------------
def label2name_rdpnet(label):
    """Exact label2name mapping from ZuhaFatima96 rdpnet/utils.py."""
    name = "C0"
    if label == [0, 0, 0, 0, 0, 0, 0, 0]: name = "C1"
    elif label == [1, 0, 0, 0, 0, 0, 0, 0]: name = "C2"
    elif label == [0, 1, 0, 0, 0, 0, 0, 0]: name = "C3"
    elif label == [0, 0, 1, 0, 0, 0, 0, 0]: name = "C4"
    elif label == [0, 0, 0, 1, 0, 0, 0, 0]: name = "C5"
    elif label == [0, 0, 0, 0, 1, 0, 0, 0]: name = "C6"
    elif label == [0, 0, 0, 0, 0, 1, 0, 0]: name = "C7"
    elif label == [0, 0, 0, 0, 0, 0, 1, 0]: name = "C8"
    elif label == [0, 0, 0, 0, 0, 0, 0, 1]: name = "C9"
    elif label == [1, 0, 1, 0, 0, 0, 0, 0]: name = "C10"
    elif label == [1, 0, 0, 1, 0, 0, 0, 0]: name = "C11"
    elif label == [1, 0, 0, 0, 1, 0, 0, 0]: name = "C12"
    elif label == [1, 0, 0, 0, 0, 0, 1, 0]: name = "C13"
    elif label == [0, 1, 1, 0, 0, 0, 0, 0]: name = "C14"
    elif label == [0, 1, 0, 1, 0, 0, 0, 0]: name = "C15"
    elif label == [0, 1, 0, 0, 1, 0, 0, 0]: name = "C16"
    elif label == [0, 1, 0, 0, 0, 0, 1, 0]: name = "C17"
    elif label == [0, 0, 1, 0, 1, 0, 0, 0]: name = "C18"
    elif label == [0, 0, 1, 0, 0, 0, 1, 0]: name = "C19"
    elif label == [0, 0, 0, 1, 1, 0, 0, 0]: name = "C20"
    elif label == [0, 0, 0, 1, 0, 0, 1, 0]: name = "C21"
    elif label == [0, 0, 0, 0, 1, 0, 1, 0]: name = "C22"
    elif label == [1, 0, 1, 0, 1, 0, 0, 0]: name = "C23"
    elif label == [1, 0, 1, 0, 0, 0, 1, 0]: name = "C24"
    elif label == [1, 0, 0, 1, 1, 0, 0, 0]: name = "C25"
    elif label == [1, 0, 0, 1, 0, 0, 1, 0]: name = "C26"
    elif label == [1, 0, 0, 0, 1, 0, 1, 0]: name = "C27"
    elif label == [0, 1, 1, 0, 1, 0, 0, 0]: name = "C28"
    elif label == [0, 1, 1, 0, 0, 0, 1, 0]: name = "C29"
    elif label == [0, 1, 0, 1, 1, 0, 0, 0]: name = "C30"
    elif label == [0, 1, 0, 1, 0, 0, 1, 0]: name = "C31"
    elif label == [0, 1, 0, 0, 1, 0, 1, 0]: name = "C32"
    elif label == [0, 0, 1, 0, 1, 0, 1, 0]: name = "C33"
    elif label == [0, 0, 0, 1, 1, 0, 1, 0]: name = "C34"
    elif label == [1, 0, 1, 0, 1, 0, 1, 0]: name = "C35"
    elif label == [1, 0, 0, 1, 1, 0, 1, 0]: name = "C36"
    elif label == [0, 1, 1, 0, 1, 0, 1, 0]: name = "C37"
    elif label == [0, 1, 0, 1, 1, 0, 1, 0]: name = "C38"
    return name


class SKAttention(nn.Module):
    def __init__(self, channel: int = 512, kernels=(1, 3, 5, 7), reduction: int = 16, group: int = 1, L: int = 32):
        super().__init__()
        self.d = max(L, channel // reduction)
        self.convs = nn.ModuleList([
            nn.Sequential(OrderedDict([
                ("conv", nn.Conv2d(channel, channel, kernel_size=k, padding=k // 2, groups=group)),
                ("bn", nn.BatchNorm2d(channel)),
                ("relu", nn.ReLU()),
            ]))
            for k in kernels
        ])
        self.fc = nn.Linear(channel, self.d)
        self.fcs = nn.ModuleList([nn.Linear(self.d, channel) for _ in kernels])
        self.softmax = nn.Softmax(dim=0)

        self.conv1 = nn.Conv2d(channel, 1, kernel_size=1)
        self.conv2 = nn.Conv2d(1, 4, kernel_size=3, padding=1)
        self.activation = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bs, c, _, _ = x.size()
        conv_outs = [conv(x) for conv in self.convs]
        feats = torch.stack(conv_outs, 0)
        U = sum(conv_outs)
        S = U.mean(-1).mean(-1)
        Z = self.fc(S)
        weights = [fc(Z).view(bs, c, 1, 1) for fc in self.fcs]
        attention_weights = self.softmax(torch.stack(weights, 0))
        V = (attention_weights * feats).sum(0)

        US = self.conv1(V)
        US = self.conv2(US)
        US = self.activation(US)
        US = torch.unsqueeze(US, 2)
        US = torch.permute(US, [1, 0, 2, 3, 4])
        VS = (US * feats).sum(0)
        return V + VS


class BasicBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int, use_dpm: bool = True):
        super().__init__()
        self.stride = stride
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.skattention = SKAttention(channel=out_ch, reduction=16) if use_dpm else nn.Identity()
        self.bn2 = nn.BatchNorm2d(out_ch)

        self.downsample = None
        if stride == 2 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x) if self.downsample is not None else x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.skattention(self.conv2(out)))
        out += identity
        return self.relu(out)


class RDPNet(nn.Module):
    def __init__(self, output_dim: int = 8, in_channels: int = 1, apply_sigmoid: bool = False, use_dpm: bool = True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.block_1_1 = BasicBlock(64, 64, stride=1, use_dpm=use_dpm)
        self.block_1_2 = BasicBlock(64, 64, stride=1, use_dpm=use_dpm)
        self.block_2_1 = BasicBlock(64, 128, stride=2, use_dpm=use_dpm)
        self.block_2_2 = BasicBlock(128, 128, stride=1, use_dpm=use_dpm)
        self.block_3_1 = BasicBlock(128, 256, stride=2, use_dpm=use_dpm)
        self.block_3_2 = BasicBlock(256, 256, stride=1, use_dpm=use_dpm)
        self.block_4_1 = BasicBlock(256, 512, stride=2, use_dpm=use_dpm)
        self.block_4_2 = BasicBlock(512, 512, stride=1, use_dpm=use_dpm)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, output_dim)
        self._apply_sigmoid = apply_sigmoid
        self._sigmoid = nn.Sigmoid()

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.block_1_2(self.block_1_1(x))
        x = self.block_2_2(self.block_2_1(x))
        x = self.block_3_2(self.block_3_1(x))
        x = self.block_4_2(self.block_4_1(x))
        x = torch.flatten(self.avgpool(x), 1)
        x = self.fc(x)
        if self._apply_sigmoid:
            x = self._sigmoid(x)
        return x


class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg=4, gamma_pos=1, clip=0.05, eps=1e-8, disable_torch_grad_focal_loss=True):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.disable_torch_grad_focal_loss = disable_torch_grad_focal_loss
        self.eps = eps

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_sigmoid = torch.sigmoid(x)
        xs_pos = x_sigmoid
        xs_neg = 1 - x_sigmoid

        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)

        los_pos = y * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1 - y) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        if self.gamma_neg > 0 or self.gamma_pos > 0:
            if self.disable_torch_grad_focal_loss:
                torch.set_grad_enabled(False)
            pt0 = xs_pos * y
            pt1 = xs_neg * (1 - y)
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * y + self.gamma_neg * (1 - y)
            one_sided_w = torch.pow(1 - pt, one_sided_gamma)
            if self.disable_torch_grad_focal_loss:
                torch.set_grad_enabled(True)
            loss *= one_sided_w

        return -loss.sum()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def verify_and_build_p2_loaders(batch_size: int = 128, seed: int = 42):
    # Verify exact 38-class ordering correspondence between CLASS_DEFINITIONS and label2name_rdpnet
    for idx, (cid, name, vec, depth) in enumerate(CLASS_DEFINITIONS):
        rdp_cid = label2name_rdpnet(vec)
        assert cid == rdp_cid, f"Class ordering mismatch at {idx}: {cid} vs {rdp_cid}"
    print("Verified 38-class ordering: CLASS_DEFINITIONS matches RDPNet label2name C1..C38 1-to-1!", flush=True)

    raw = np.load(DATA_PATH, allow_pickle=True)
    maps = raw["arr_0"].astype(np.float32)  # raw {0, 1, 2}, shape (N, 52, 52)
    y_vecs = raw["arr_1"]

    vec_map = {tuple(vec): idx for idx, (_, _, vec, _) in enumerate(CLASS_DEFINITIONS)}
    y = np.array([vec_map[tuple(v.tolist())] for v in y_vecs], dtype=np.int64)

    n_total = len(maps)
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
        f"Verified exact P2 split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}",
        flush=True,
    )

    dataset = TensorDataset(torch.from_numpy(maps), torch.from_numpy(y_vecs.astype(np.float32)))
    gen = torch.Generator()
    gen.manual_seed(seed)

    train_loader = DataLoader(
        Subset(dataset, train_idx), batch_size=batch_size, shuffle=True, pin_memory=True, generator=gen
    )
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=batch_size, shuffle=False, pin_memory=True)
    test_loader = DataLoader(Subset(dataset, test_idx), batch_size=batch_size, shuffle=False, pin_memory=True)

    vecs = np.array([c[2] for c in CLASS_DEFINITIONS], dtype=np.float64)  # (38, 8)
    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "y_val": y[val_idx],
        "y_test": y[test_idx],
        "vecs": vecs,
        "vec_map": vec_map,
        "trial02_test_tau1": t02["p_test_tau1"],
    }


def predict_rdpnet_probs(model, loader, device: str, vecs: np.ndarray, vec_map: dict):
    """Run FP32 inference and compute 8-bit sigmoid probs + normalized 38-class product probs."""
    model.eval()
    bit_probs_list = []
    with torch.no_grad():
        for x, _ in loader:
            x = x.unsqueeze(1).to(device, non_blocking=True)
            logits = model(x).float()
            bit_probs_list.append(torch.sigmoid(logits).cpu().numpy())
    bit_probs = np.concatenate(bit_probs_list, axis=0)  # (N, 8)

    # Threshold >= 0.5 predictions mapped to 0..37 or -1 for C0 impossible
    bits_05 = (bit_probs >= 0.5).astype(np.int64)
    pred_05 = np.array([vec_map.get(tuple(b.tolist()), -1) for b in bits_05], dtype=np.int64)

    # Constrained valid-combo product probabilities over 38 classes (log-space normalized)
    p_clip = np.clip(bit_probs.astype(np.float64), 1e-7, 1.0 - 1e-7)
    log_p = np.log(p_clip) @ vecs.T + np.log(1.0 - p_clip) @ (1.0 - vecs).T  # (N, 38)
    log_p -= np.max(log_p, axis=1, keepdims=True)
    exp_p = np.exp(log_p)
    class_probs = (exp_p / np.sum(exp_p, axis=1, keepdims=True)).astype(np.float64)
    return bit_probs, pred_05, class_probs


def compute_macro_acc_38(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    accs = []
    for c in range(38):
        mask = y_true == c
        if np.any(mask):
            accs.append(float(np.mean(y_pred[mask] == c)))
    return float(np.mean(accs) * 100.0)


def mcnemar_pair(pred_a_correct: np.ndarray, pred_b_correct: np.ndarray):
    b = int(np.sum(pred_a_correct & (~pred_b_correct)))   # A right, B wrong
    c = int(np.sum((~pred_a_correct) & pred_b_correct))  # A wrong, B right
    n_disc = b + c
    if n_disc == 0:
        return b, c, 1.0, 0.0, 1.0
    p_exact = float(stats.binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    chi2_cc = float((max(abs(b - c) - 1.0, 0.0) ** 2) / n_disc)
    p_chi2_cc = float(stats.chi2.sf(chi2_cc, df=1))
    return b, c, p_exact, chi2_cc, p_chi2_cc


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)

    train_seed = 42
    epochs = 100
    lr = 1e-3
    batch_size = 128

    set_all_seeds(train_seed)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.80)
        torch.backends.cudnn.benchmark = True
        device = "cuda"
    else:
        device = "cpu"
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'})", flush=True)

    data = verify_and_build_p2_loaders(batch_size=batch_size, seed=train_seed)
    vecs = data["vecs"]
    vec_map = data["vec_map"]
    y_val = data["y_val"]
    y_test = data["y_test"]

    model = RDPNet(output_dim=8, in_channels=1, apply_sigmoid=False, use_dpm=True).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"RDPNet (DPM+ASL, in_channels=1, FP32) Trainable Params: {n_params:,}", flush=True)

    criterion = AsymmetricLoss(gamma_neg=4, gamma_pos=1, clip=0.05)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_key = (-1.0, -1.0, -1.0)  # (val_valid_micro_acc, val_valid_macro_acc, val_05_micro_acc)
    best_stats = {}
    ckpt_path = os.path.join(CKPT_DIR, "rdpnet_p2_best.pt")

    t_start = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        ep_t0 = time.time()
        loss_sum = 0.0
        n_batches = 0
        for x, y_bits in data["train"]:
            x = x.unsqueeze(1).to(device, non_blocking=True)
            y_bits = y_bits.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits.float(), y_bits)
            loss.backward()
            optimizer.step()

            loss_sum += float(loss.item())
            n_batches += 1

        if not np.isfinite(loss_sum):
            print(f"Non-finite loss at epoch {ep}, stopping early!", flush=True)
            break

        # Strict validation-only evaluation (3,042 val set)
        _, pred_05_v, p_valid_v = predict_rdpnet_probs(model, data["val"], device, vecs, vec_map)
        pred_valid_v = np.argmax(p_valid_v, axis=1)

        val_05_micro = float(np.mean(pred_05_v == y_val) * 100.0)
        val_05_macro = compute_macro_acc_38(y_val, pred_05_v)
        val_valid_micro = float(np.mean(pred_valid_v == y_val) * 100.0)
        val_valid_macro = compute_macro_acc_38(y_val, pred_valid_v)
        val_c0 = int(np.sum(pred_05_v == -1))

        key = (val_valid_micro, val_valid_macro, val_05_micro)
        marker = ""
        if key > best_key:
            best_key = key
            best_stats = {
                "epoch": ep,
                "val_valid_micro_acc_pct": val_valid_micro,
                "val_valid_macro_acc_pct": val_valid_macro,
                "val_05_micro_acc_pct": val_05_micro,
                "val_05_macro_acc_pct": val_05_macro,
                "val_05_c0_impossible": val_c0,
            }
            torch.save({"model_state_dict": model.state_dict(), **best_stats}, ckpt_path)
            marker = " *BEST*"

        dt_ep = time.time() - ep_t0
        if ep == 1 or ep % 5 == 0 or ep >= epochs - 2 or marker:
            print(
                f"  Ep {ep:03d}/{epochs:03d} ({dt_ep:.1f}s) | Loss {loss_sum/n_batches:.4f} | "
                f"Val>=0.5 micro={val_05_micro:.2f}% macro={val_05_macro:.2f}% (C0={val_c0}) | "
                f"ValValid38 micro={val_valid_micro:.2f}% macro={val_valid_macro:.2f}%{marker}",
                flush=True,
            )

    total_train_s = time.time() - t_start
    print(
        f"\nRDPNet training finished in {total_train_s:.1f}s ({total_train_s/60:.2f} min) | "
        f"Best Val @ Ep {best_stats['epoch']}: Valid38 micro={best_stats['val_valid_micro_acc_pct']:.3f}%, "
        f">=0.5 micro={best_stats['val_05_micro_acc_pct']:.3f}%, >=0.5 macro={best_stats['val_05_macro_acc_pct']:.3f}%",
        flush=True,
    )

    # Load best validation-selected checkpoint and evaluate on 3,042 val + 7,603 test
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])

    bit_v, pred05_v, pv = predict_rdpnet_probs(model, data["val"], device, vecs, vec_map)
    bit_t, pred05_t, pt = predict_rdpnet_probs(model, data["test"], device, vecs, vec_map)

    pred_valid_t = np.argmax(pt, axis=1)
    n_test = len(y_test)

    # Metrics for >=0.5 threshold decoding
    err_05 = int(np.sum(pred05_t != y_test))
    c0_05 = int(np.sum(pred05_t == -1))
    micro_05 = (1.0 - err_05 / n_test) * 100.0
    macro_05 = compute_macro_acc_38(y_test, pred05_t)
    # Macro F1 over C1..C38 (treat C0 as an out-of-set class so labels=[0..37] scores C1..C38 cleanly)
    f1_05 = float(f1_score(y_test, pred05_t, labels=list(range(38)), average="macro", zero_division=0) * 100.0)

    # Metrics for Constrained-38 valid-combo decoding
    err_valid = int(np.sum(pred_valid_t != y_test))
    micro_valid = (1.0 - err_valid / n_test) * 100.0
    macro_valid = compute_macro_acc_38(y_test, pred_valid_t)
    f1_valid = float(f1_score(y_test, pred_valid_t, labels=list(range(38)), average="macro", zero_division=0) * 100.0)

    # Split-conformal RAPS wrapping on constrained-38 product probabilities (alpha=0.01)
    m_4lvl, m_det = build_cost_matrices()

    cp_rand = ConformalPredictor(method="raps", k_reg=1, lam=0.01, randomize=True, allow_empty=True, seed=42)
    cp_rand.calibrate(pv, y_val, alphas=[0.01])
    sets_rand = cp_rand.predict(pt, alpha=0.01)
    sizes_rand = np.array([len(s) for s in sets_rand])
    cov_rand = np.array([int(y_test[i]) in sets_rand[i] for i in range(n_test)])

    cp_op = ConformalPredictor(method="raps", k_reg=1, lam=0.01, randomize=True, allow_empty=False, seed=42)
    cp_op.calibrate(pv, y_val, alphas=[0.01])
    sets_op = cp_op.predict(pt, alpha=0.01)
    sizes_op = np.array([len(s) for s in sets_op])
    cov_op = np.array([int(y_test[i]) in sets_op[i] for i in range(n_test)])
    sing_op = sizes_op == 1
    defer_op = sizes_op >= 2
    pred_op = np.array([s[0] if len(s) == 1 else int(pred_valid_t[i]) for i, s in enumerate(sets_op)])
    sc_raps = score_decisions(y_test, defer_op, pred_op, m_4lvl, m_det)

    # Matched-volume Max-Softmax deferral
    k_def = sc_raps["defer"]
    max_pt = np.max(pt, axis=1)
    order = np.argsort(max_pt)
    soft_defer = np.zeros(n_test, dtype=bool)
    if k_def > 0:
        soft_defer[order[:k_def]] = True
    sc_soft = score_decisions(y_test, soft_defer, pred_valid_t, m_4lvl, m_det)

    # Paired McNemar tests vs trial02 (tau=1.0, 80 errors)
    t02_ok = np.argmax(data["trial02_test_tau1"], axis=1) == y_test
    rdp05_ok = pred05_t == y_test
    rdp38_ok = pred_valid_t == y_test

    b05, c05, p05_ex, chi2_05, p05_chi = mcnemar_pair(rdp05_ok, t02_ok)
    b38, c38, p38_ex, chi2_38, p38_chi = mcnemar_pair(rdp38_ok, t02_ok)

    op_prec = float(np.sum(sing_op & cov_op) / np.sum(sing_op) * 100.0) if np.any(sing_op) else 0.0

    rows = [
        {
            "model": "RDPNet-P2 (threshold >= 0.5)",
            "params": n_params,
            "train_epochs": epochs,
            "train_time_s": total_train_s,
            "best_val_epoch": best_stats["epoch"],
            "val_acc_pct": best_stats["val_05_micro_acc_pct"],
            "test_errors": err_05,
            "test_micro_acc_pct": micro_05,
            "test_macro_acc_pct": macro_05,
            "test_macro_f1_pct": f1_05,
            "test_c0_impossible": c0_05,
            "rand_raps_cov_pct": np.nan,
            "rand_raps_avg_size": np.nan,
            "op_raps_cov_pct": np.nan,
            "op_raps_sing_pct": np.nan,
            "op_raps_defer": np.nan,
            "op_raps_miss": np.nan,
            "op_raps_prec_pct": np.nan,
            "op_raps_avg_size": np.nan,
            "op_raps_flat_loss": np.nan,
            "op_raps_det_loss": np.nan,
            "soft_matched_miss": np.nan,
            "soft_matched_flat_loss": np.nan,
            "soft_matched_det_loss": np.nan,
            "mcnemar_vs_t02_b_rdp_only_ok": b05,
            "mcnemar_vs_t02_c_t02_only_ok": c05,
            "mcnemar_vs_t02_exact_p": p05_ex,
            "mcnemar_vs_t02_chi2_cc": chi2_05,
            "mcnemar_vs_t02_chi2_p": p05_chi,
        },
        {
            "model": "RDPNet-P2 (constrained-38 product)",
            "params": n_params,
            "train_epochs": epochs,
            "train_time_s": total_train_s,
            "best_val_epoch": best_stats["epoch"],
            "val_acc_pct": best_stats["val_valid_micro_acc_pct"],
            "test_errors": err_valid,
            "test_micro_acc_pct": micro_valid,
            "test_macro_acc_pct": macro_valid,
            "test_macro_f1_pct": f1_valid,
            "test_c0_impossible": 0,
            "rand_raps_cov_pct": float(np.mean(cov_rand) * 100.0),
            "rand_raps_avg_size": float(np.mean(sizes_rand)),
            "op_raps_cov_pct": float(np.mean(cov_op) * 100.0),
            "op_raps_sing_pct": float(np.mean(sing_op) * 100.0),
            "op_raps_defer": sc_raps["defer"],
            "op_raps_miss": sc_raps["miss"],
            "op_raps_prec_pct": op_prec,
            "op_raps_avg_size": float(np.mean(sizes_op)),
            "op_raps_flat_loss": sc_raps["flat_loss"],
            "op_raps_det_loss": sc_raps["det_loss"],
            "soft_matched_miss": sc_soft["miss"],
            "soft_matched_flat_loss": sc_soft["flat_loss"],
            "soft_matched_det_loss": sc_soft["det_loss"],
            "mcnemar_vs_t02_b_rdp_only_ok": b38,
            "mcnemar_vs_t02_c_t02_only_ok": c38,
            "mcnemar_vs_t02_exact_p": p38_ex,
            "mcnemar_vs_t02_chi2_cc": chi2_38,
            "mcnemar_vs_t02_chi2_p": p38_chi,
        },
    ]

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    np.savez_compressed(
        OUT_NPZ,
        p_val=pv.astype(np.float32),
        p_test=pt.astype(np.float32),
        bit_probs_val=bit_v.astype(np.float32),
        bit_probs_test=bit_t.astype(np.float32),
        pred_thresh05_test=pred05_t,
        pred_valid38_test=pred_valid_t,
        correct_thresh05_test=rdp05_ok,
        correct_valid38_test=rdp38_ok,
        y_val=y_val,
        y_test=y_test,
    )
    npz_mb = os.path.getsize(OUT_NPZ) / (1024 ** 2)
    print(f"\nSaved RDPNet paired audit CSV: {OUT_CSV}", flush=True)
    print(f"Saved RDPNet paired predictions NPZ: {OUT_NPZ} ({npz_mb:.2f} MB)", flush=True)
    assert npz_mb < 5.0, f"NPZ exceeded 5MB limit: {npz_mb:.2f} MB"
    print("\n=== RDPNET-P2 PAIRED AUDIT SUMMARY ===", flush=True)
    print(df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
