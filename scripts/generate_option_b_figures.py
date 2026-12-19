"""
generate_option_b_figures.py

Generates clean, publication-grade IEEE figures directly from the audited
Option B CSVs in conformal_wafer/results/option_b_audit/ and Wafer_Map_Datasets.npz.
Uses pdf.fonttype=42 and DejaVu Sans to guarantee clean text extraction.
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11.0,
    "axes.titlesize": 12.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.0,
    "xtick.labelsize": 10.0,
    "ytick.labelsize": 10.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

AUDIT_DIR = os.path.join("conformal_wafer", "results", "option_b_audit")
FIG_DIR = os.path.join("overleaf_option_b", "figs")
os.makedirs(FIG_DIR, exist_ok=True)


def fig1_scratch_dilution():
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), dpi=300, gridspec_kw={"width_ratios": [1, 1, 1.35]})
    grid = np.zeros((15, 15))
    for i in range(2, 13):
        grid[i, i] = 1.0
    axes[0].imshow(grid, cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
    axes[0].set_title("(a) 1-die scratch (peak = 1.00)")
    axes[0].set_xticks([]); axes[0].set_yticks([])

    # 3x3 average pool
    pooled = np.zeros((13, 13))
    for r in range(13):
        for c in range(13):
            pooled[r, c] = np.mean(grid[r:r+3, c:c+3])
    axes[1].imshow(pooled, cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
    axes[1].set_title(f"(b) After 3x3 mean pool (peak = {pooled.max():.3f})")
    axes[1].set_xticks([]); axes[1].set_yticks([])

    ks = np.arange(1, 8)
    axes[2].plot(ks, 100.0 / (ks ** 2), "o-", color="#B91C1C", lw=2, label="Isolated die: $1/k^2$")
    axes[2].plot(ks, 100.0 / ks, "s-", color="#1D4ED8", lw=2, label="Line scratch: $1/k$")
    axes[2].annotate("33.3%", (3, 33.3), textcoords="offset points", xytext=(4, 5), fontsize=8.5, color="#1D4ED8")
    axes[2].annotate("11.1%", (3, 11.1), textcoords="offset points", xytext=(4, 4), fontsize=8.5, color="#B91C1C")
    axes[2].annotate("4.0%", (5, 4.0), textcoords="offset points", xytext=(4, 5), fontsize=8.5, color="#B91C1C")
    axes[2].set_xlabel("Pooling window k")
    axes[2].set_ylabel("Peak amplitude retained (%)")
    axes[2].set_title("(c) Peak-amplitude retention")
    axes[2].set_ylim(0, 108)
    axes[2].grid(True, ls=":", alpha=0.5)
    axes[2].legend(frameon=True, fontsize=8.5)
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_scratch_dilution.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig2_polar_unroll():
    raw = np.load(os.path.join("conformal_wafer", "data", "Wafer_Map_Datasets.npz"))
    X = raw["arr_0"]
    wafer = X[26000]  # Real Edge-Ring wafer from MixedWM38
    cmap = matplotlib.colors.ListedColormap(["#1E293B", "#CBD5E1", "#DC2626"])

    S, P = 32, 128
    polar = np.zeros((S, P))
    cx, cy = 25.5, 25.5
    for i in range(S):
        r = 25.0 * np.sqrt((i + 0.5) / S)
        for j in range(P):
            phi = 2.0 * np.pi * j / P
            x = int(round(cx + r * np.cos(phi)))
            y = int(round(cy + r * np.sin(phi)))
            if 0 <= x < 52 and 0 <= y < 52:
                polar[i, j] = wafer[y, x]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.3), dpi=300, gridspec_kw={"width_ratios": [1, 1.8]})
    ax1.imshow(wafer, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
    ax1.set_title("(a) Cartesian 52x52 (Edge-Ring)")
    ax1.set_xticks([]); ax1.set_yticks([])

    ax2.imshow(polar, cmap=cmap, vmin=0, vmax=2, aspect="auto", interpolation="nearest", extent=[0, 360, S, 0])
    ax2.set_xlabel("Azimuth phi (deg)")
    ax2.set_ylabel("Equal-area radial bin (center -> edge)")
    ax2.set_title("(b) Equal-area polar unrolling 32x128: ring -> band")
    ax2.set_xticks([0, 90, 180, 270, 360])
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_polar_unroll.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig3_architecture():
    fig, ax = plt.subplots(figsize=(10.5, 3.8), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#F8FAFC", ec="#1E293B", lw=1.2, fs=8.5):
        p = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.08", facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs, color="#0F172A")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.3, color="#334155"))

    # Closed-world triage path (top)
    box(0.2, 2.35, 1.5, 1.0, "Wafer Map\n52x52x3\n(one-hot)", fc="#EFF6FF", ec="#1D4ED8")
    box(2.1, 2.35, 2.2, 1.0, "DPCANet-v3-RCLF\n(0.79M params)\nMulti-scale + FastEPCA\n+ Primitive Head", fc="#ECFDF5", ec="#059669")
    box(4.7, 2.35, 1.7, 1.0, "D4 Averaging\n8 dihedral views\n(tau=1.0 primary)\n80 errors (98.95%)", fc="#F0FDF4", ec="#15803D")
    box(6.8, 2.35, 1.6, 1.0, "Conformal RAPS\n(cal on 3,042)\n+ ACI controller\nC_alpha(x)", fc="#FEFCE8", ec="#CA8A04")
    box(8.8, 2.15, 1.5, 1.4, "3-Tier Dispatch\n|C|=1: Auto (92.1%)\n|C|>=2: Review\n|C|=0: Hold (Rand.)", fc="#FFF7ED", ec="#C2410C")

    arrow(1.78, 2.85, 2.04, 2.85)
    arrow(4.38, 2.85, 4.64, 2.85)
    arrow(6.48, 2.85, 6.74, 2.85)
    arrow(8.48, 2.85, 8.74, 2.85)

    # Open-set compositional novelty path (bottom)
    box(2.1, 0.45, 2.2, 1.0, "CP-Net (34-class)\nEqual-area Polar 32x128\n+ Circular Conv", fc="#F5F3FF", ec="#6D28D9")
    box(4.7, 0.45, 2.0, 1.0, "Library Novelty S_lib\n-log sum_{z in V_known} q(z|x)\nCalibrated on 6,803 ID", fc="#FAF5FF", ec="#7E22CE")
    box(7.1, 0.45, 2.2, 1.0, "OOD Quarantine\nS_lib > q_hat_lib -> empty set\n76.5% unseen at 5.1% FR", fc="#FEF2F2", ec="#DC2626")

    arrow(0.95, 2.29, 0.95, 0.95)
    ax.plot([0.95, 2.04], [0.95, 0.95], color="#334155", lw=1.3)
    arrow(4.38, 0.95, 4.64, 0.95)
    arrow(6.78, 0.95, 7.04, 0.95)

    ax.text(5.25, 3.72, "Unified Closed-World Triage Pipeline (0.79M DPCANet-v3-RCLF) & Open-Set Polar Novelty Module", ha="center", fontsize=10, fontweight="bold", color="#0F172A")
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_architecture.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig4_d4_and_cost():
    d4 = pd.read_csv(os.path.join(AUDIT_DIR, "per_view_d4_breakdown.csv"))
    t3 = pd.read_csv(os.path.join(AUDIT_DIR, "table3_unified_audit.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=300, gridspec_kw={"width_ratios": [1.1, 1.1]})

    # Panel (a): 8 individual views + D4 means + RDP-Net + Oracle
    labels = ["0°", "0°+f", "90°", "90°+f", "180°", "180°+f", "270°", "270°+f", "D4\n(τ=1.0)", "D4\n(τ=0.5)"]
    errs = d4["errors"].values[:10]
    colors = ["#64748B"]*8 + ["#2563EB", "#059669"]
    bars = ax1.bar(labels, errs, color=colors, edgecolor="#0F172A", linewidth=0.7)
    for b, v in zip(bars, errs):
        ax1.text(b.get_x() + b.get_width()/2, v + 1.5, str(int(v)), ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax1.axhline(66, color="#DC2626", ls="--", lw=1.4, label="RDP-Net published (66)")
    ax1.axhline(60, color="#7C3AED", ls=":", lw=1.5, label="D4 8-view oracle bound (60, non-deployable)")
    ax1.set_ylabel("Errors on 7,603 test wafers")
    ax1.set_title("(a) Per-orientation D4 breakdown (0.79M model)")
    ax1.set_ylim(0, 138)
    ax1.tick_params(axis="x", labelsize=8)
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True)
    ax1.grid(axis="y", ls=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Deferrals vs Total Cost (RAPS vs Matched-Volume Max-Softmax)
    ax2.scatter(t3["defer"], t3["raps_loss"]/1000.0, s=65, color="#1D4ED8", marker="o", label="Conformal RAPS (alpha=0.01)", zorder=4)
    ax2.scatter(t3["defer"], t3["softmax_matched_loss"]/1000.0, s=65, color="#DC2626", marker="^", label="Matched-volume max-softmax", zorder=4)
    for _, r in t3.iterrows():
        ax2.plot([r["defer"], r["defer"]], [r["softmax_matched_loss"]/1000.0, r["raps_loss"]/1000.0], color="#94A3B8", lw=0.9, ls="-", zorder=2)
    # Annotate key rows cleanly
    ann = {
        "HFEdgeDPCANet (D4)": (1374, 358.7, (-65, 10)),
        "Tri-ensemble (D4)": (516, 405.8, (-52, -16)),
        "Hier. stack": (170, 508.5, (10, -4)),
        "DPCANet-v3-RCLF (D4, tau=1.0)": (599, 429.95, (10, 8)),
        "DPCANet-v3-RCLF (D4, tau=0.5)": (169, 548.45, (10, 6)),
    }
    short = {
        "HFEdgeDPCANet (D4)": "HFEdge",
        "Tri-ensemble (D4)": "Tri-ens",
        "Hier. stack": "Hier. stack",
        "DPCANet-v3-RCLF (D4, tau=1.0)": "0.79M (tau=1.0)",
        "DPCANet-v3-RCLF (D4, tau=0.5)": "0.79M (tau=0.5)",
    }
    for _, r in t3.iterrows():
        bn = r["backbone"]
        if bn in ann:
            x, y, off = ann[bn]
            ax2.annotate(short[bn], (x, y), textcoords="offset points", xytext=off, fontsize=7.8)
    ax2.set_xlabel("Deferred wafers (of 7,603)")
    ax2.set_ylabel("Total scenario loss ($k)")
    ax2.set_title("(b) Cost vs. review volume: RAPS vs. max-softmax")
    ax2.set_xlim(0, 1520)
    ax2.set_ylim(220, 590)
    ax2.grid(True, ls=":", alpha=0.5)
    ax2.legend(loc="lower left", fontsize=8, frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_d4_and_cost.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig5_raps_variants():
    df = pd.read_csv(os.path.join(AUDIT_DIR, "trial02_raps_variants.csv"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.25), dpi=300)

    for tag, ae, lbl, col, mk, lw in [
        ("tau=1.0", True, "tau=1.0 Randomized (Thm. 1)", "#1D4ED8", "o--", 2.1),
        ("tau=1.0", False, "tau=1.0 Non-empty", "#1D4ED8", "s-", 2.3),
        ("tau=0.5", True, "tau=0.5 Randomized", "#059669", "o:", 1.6),
        ("tau=0.5", False, "tau=0.5 Non-empty", "#059669", "s-.", 1.6),
    ]:
        sub = df[(df["model"] == f"DPCANet-v3-RCLF ({tag})") & (df["allow_empty"] == ae)].sort_values("alpha")
        ax1.plot(sub["alpha"], sub["cov_pct"], mk, color=col, lw=lw, ms=5.8, label=lbl)
        ax2.plot(sub["alpha"], sub["sing_pct"], mk, color=col, lw=lw, ms=5.8, label=lbl)

    alphas = np.array([0.005, 0.01, 0.02, 0.05, 0.10])
    ax1.plot(alphas, (1 - alphas) * 100, "k:", lw=1.7, label="Nominal 1 - alpha")
    ax1.set_xlabel("Significance level alpha", fontsize=11.5)
    ax1.set_ylabel("Empirical coverage (%)", fontsize=11.5)
    ax1.set_title("(a) Coverage: randomized vs. non-empty", fontsize=11.5)
    ax1.tick_params(labelsize=10.5)
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend(fontsize=9.2, loc="lower left")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.set_xlabel("Significance level alpha", fontsize=11.5)
    ax2.set_ylabel("Singleton automation rate (%)", fontsize=11.5)
    ax2.set_title("(b) Singleton rate (0.788M model)", fontsize=11.5)
    ax2.tick_params(labelsize=10.5)
    ax2.grid(True, ls=":", alpha=0.5)
    ax2.legend(fontsize=9.2, loc="lower right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(os.path.join(FIG_DIR, "fig5_raps_variants.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig6_aci_drift():
    t02 = np.load(os.path.join(AUDIT_DIR, "trial02_audited_predictions.npz"))
    p_v, p_t, yv, yt = t02["p_val_tau1"], t02["p_test_tau1"], t02["y_val"], t02["y_test"]
    from conformal_wafer.src.conformal import ConformalPredictor
    rng = np.random.default_rng(42)
    cp_base = ConformalPredictor(method="raps", k_reg=1, lam=0.01, randomize=True, allow_empty=True, seed=42)
    raw_cal = cp_base._compute_scores(p_v, yv)
    q_static = np.sort(raw_cal)[int(np.ceil((len(yv)+1)*0.90))-1]
    buf = list(raw_cal[-500:])
    alpha_t = 0.10
    T = len(yt)
    sc, ac, ss, az = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
    for t in range(T):
        p_t_i = p_t[t].copy()
        y_t_i = int(yt[t])
        if 2500 <= t < 5500:
            if rng.random() < 0.22:
                p_t_i = np.roll(p_t_i, 1)
            p_t_i = 0.75 * p_t_i + rng.dirichlet(np.ones(38)) * 0.25
        p_t_i /= np.sum(p_t_i)
        sidx = np.argsort(-p_t_i)
        sp = p_t_i[sidx]
        cs = np.cumsum(sp)
        u_t = rng.uniform(0.0, 1.0)
        r_t = int(np.where(sidx == y_t_i)[0][0]) + 1
        sc_true = (cs[r_t-2] if r_t > 1 else 0.0) + u_t * sp[r_t-1] + 0.01 * max(0, r_t - 1)
        sc[t] = float(sc_true <= q_static)
        sz_s = 0
        for r in range(1, 39):
            if (cs[r-2] if r > 1 else 0.0) + u_t * sp[r-1] + 0.01 * max(0, r - 1) <= q_static:
                sz_s += 1
            else:
                break
        ss[t] = sz_s
        sb = np.sort(buf)
        q_aci = sb[min(max(int(np.ceil((len(sb)+1)*(1.0 - np.clip(alpha_t, 0.002, 0.998))))-1, 0), len(sb)-1)]
        ac[t] = float(sc_true <= q_aci)
        sz_a = 0
        for r in range(1, 39):
            if (cs[r-2] if r > 1 else 0.0) + u_t * sp[r-1] + 0.01 * max(0, r - 1) <= q_aci:
                sz_a += 1
            else:
                break
        az[t] = sz_a
        alpha_t = float(np.clip(alpha_t + 0.02 * (0.10 - (1.0 - ac[t])), 0.002, 0.50))
        buf.pop(0); buf.append(sc_true)

    phases = [("Phase 1\nclean", 0, 2500), ("Phase 2\ndrift", 2500, 5500), ("Phase 3\nrecovery", 5500, T), ("Overall", 0, T)]
    st_c = [sc[a:b].mean()*100 for _, a, b in phases]
    ac_c = [ac[a:b].mean()*100 for _, a, b in phases]
    st_z = [ss[a:b].mean() for _, a, b in phases]
    ac_z = [az[a:b].mean() for _, a, b in phases]
    lbls = [p[0] for p in phases]
    x = np.arange(4); w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.25), dpi=300)
    b1 = ax1.bar(x - w/2, st_c, w, color="#991B1B", label="Static split conformal")
    b2 = ax1.bar(x + w/2, ac_c, w, color="#15803D", label="Online ACI")
    ax1.axhline(90.0, color="#0F172A", ls="--", lw=1.2)
    for b in list(b1) + list(b2):
        ax1.text(b.get_x()+b.get_width()/2, b.get_height()+0.5, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=9.4, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(lbls, fontsize=10.5)
    ax1.set_ylim(72, 96)
    ax1.set_ylabel("Empirical coverage (%)", fontsize=11.5)
    ax1.set_title("(a) Drift coverage (tau=1.0, target 90%)", fontsize=11.5)
    ax1.tick_params(axis="y", labelsize=10.5)
    ax1.legend(fontsize=9.5, loc="lower left")
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    b3 = ax2.bar(x - w/2, st_z, w, color="#991B1B", label="Static split conformal")
    b4 = ax2.bar(x + w/2, ac_z, w, color="#15803D", label="Online ACI")
    for b in list(b3) + list(b4):
        ax2.text(b.get_x()+b.get_width()/2, b.get_height()*1.08, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax2.set_yscale("log")
    ax2.set_xticks(x); ax2.set_xticklabels(lbls, fontsize=10.5)
    ax2.set_ylim(0.7, 50)
    ax2.set_ylabel("Mean set size (log scale)", fontsize=11.5)
    ax2.set_title("(b) Set inflation under drift", fontsize=11.5)
    ax2.tick_params(axis="y", labelsize=10.5)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(os.path.join(FIG_DIR, "fig6_aci_drift.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig7_ood_34class():
    df = pd.read_csv(os.path.join(AUDIT_DIR, "ood_34class_audit.csv"))
    cp_sb = pd.read_csv(os.path.join(AUDIT_DIR, "cpnet_same_backbone_ood.csv"))
    cp = df[df["method"] == "CPNet_Slib"].sort_values("alpha")
    lac = df[df["method"] == "Softmax_Conformal_LAC"].iloc[0]
    cp_msp = cp_sb[cp_sb["method"] == "CPNet_MSP"].sort_values("alpha")
    cp_en = cp_sb[cp_sb["method"] == "CPNet_Energy"].sort_values("alpha")

    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=300)
    ax.plot(cp["id_fr_pct"], cp["ood_rej_pct"], "o-", color="#1D4ED8", lw=2.2, ms=6.5, label="CP-Net S_lib (AUROC 0.9658)")
    for _, r in cp.iterrows():
        ax.annotate(f"a={r['alpha']}", (r["id_fr_pct"], r["ood_rej_pct"]), textcoords="offset points", xytext=(5, -10), fontsize=8.5)
    ax.plot(cp_msp["id_fr_pct"], cp_msp["ood_rej_pct"], "d--", color="#0284C7", lw=1.6, ms=6, label="CP-Net same-backbone MSP (0.7953)")
    ax.plot(cp_en["id_fr_pct"], cp_en["ood_rej_pct"], "v--", color="#6D28D9", lw=1.6, ms=6, label="CP-Net same-backbone Energy (0.7746)")
    ax.scatter([lac["id_fr_pct"]], [lac["ood_rej_pct"]], s=85, marker="s", color="#EA580C", zorder=5, label="DAPNet-34 LAC (a=0.05, thr=0.9617)")
    ax.scatter([5.04], [69.00], s=85, marker="^", color="#B91C1C", zorder=5, label="DAPNet-34 MSP (5.04% FR)")
    ax.scatter([5.12], [36.88], s=85, marker="P", color="#7C2D12", zorder=5, label="DAPNet-34 Energy (5.12% FR)")

    ax.set_xlabel("In-distribution false rejection (%)")
    ax.set_ylabel("Unseen C35-C38 rejection (%)")
    ax.set_title("Open-set rejection: same-backbone CP-Net vs. DAPNet-34")
    ax.set_xlim(-0.4, 11.8)
    ax.set_ylim(-2, 98)
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig7_ood_34class.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig8_error_taxonomy():
    df = pd.read_csv(os.path.join(AUDIT_DIR, "error_taxonomy_audit.csv"))
    r = df[df["tag"] == "tau=1.0"].iloc[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.2), dpi=300)
    cats = ["Omission\n(under-pred.)", "Cross-defect\nsubstitution", "Hallucination\n(over-pred.)"]
    vals = [int(r["omissions"]), int(r["substitutions"]), int(r["hallucinations"])]
    tot = int(r["total_errors"])
    cols = ["#1E3A8A", "#D97706", "#B91C1C"]
    y = np.arange(3)
    ax1.barh(y, vals, color=cols, height=0.55)
    for yi, v in zip(y, vals):
        ax1.text(v + 1.0, yi, f"{v} ({v/tot*100:.1f}%)", va="center", fontsize=9.5, fontweight="bold")
    ax1.set_yticks(y); ax1.set_yticklabels(cats)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 72)
    ax1.set_xlabel(f"Wafers (of {tot} argmax errors)")
    ax1.set_title("(a) Error type (0.788M D4, tau=1.0)")
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    prims = ["Loc", "Scratch", "Edge-Loc"]
    pvals = [int(r["omit_Loc"]), int(r["omit_Scratch"]), int(r["omit_Edge_Loc"])]
    om_tot = int(r["omissions"])
    y2 = np.arange(3)
    ax2.barh(y2, pvals, color=["#1E40AF", "#0F766E", "#4338CA"], height=0.55)
    for yi, v in zip(y2, pvals):
        ax2.text(v + 0.5, yi, f"{v} ({v/om_tot*100:.1f}%)", va="center", fontsize=9.5, fontweight="bold")
    ax2.set_yticks(y2); ax2.set_yticklabels(prims)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 34)
    ax2.set_xlabel(f"Wafers (of {om_tot} omissions)")
    ax2.set_title("(b) Omitted secondary primitive")
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig8_error_taxonomy.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig9_wm811k_real_shift():
    wm = pd.read_csv(os.path.join(AUDIT_DIR, "wm811k_real_lot_shift_audit.csv"))
    aci = pd.read_csv(os.path.join(AUDIT_DIR, "aci_recalibration_baseline.csv"))

    methods = ["Static_Split", "Periodic_Recal_k250", "Rolling_Recal_k1", "Online_ACI"]
    mlbls = ["Static\nSplit", "Periodic\n(k=250)", "Rolling\n(k=1)", "Online\nACI"]
    x = np.arange(len(methods))
    w = 0.19

    # Panel (a): Stream A (WithinTest_Burst) Overall vs Min 500-Wafer Sliding Coverage
    wm_a = wm[(wm["stream"] == "Stream_A_WithinTest_Burst") & (wm["eval_type"] == "5seed_mean")]
    def _vals(df, col, filt_col, filt_val):
        sub = df[df[filt_col] == filt_val].set_index("method")
        return [float(sub.loc[m, col]) for m in methods]

    zs_ov = _vals(wm_a, "overall_cov_pct", "classifier", "ZeroShot_C0_C8")
    zs_m5 = _vals(wm_a, "min_500w_cov_pct", "classifier", "ZeroShot_C0_C8")
    lp_ov = _vals(wm_a, "overall_cov_pct", "classifier", "LinearProbe_WM811K")
    lp_m5 = _vals(wm_a, "min_500w_cov_pct", "classifier", "LinearProbe_WM811K")

    # Panel (b): Synthetic Drift Onset-500 vs P3 Recovery (5-seed mean)
    aci_m = aci[aci["eval_type"] == "5seed_mean"]
    p_on = _vals(aci_m, "phase2_onset500_cov_pct", "scenario", "primary")
    p_rc = _vals(aci_m, "phase3_cov_pct", "scenario", "primary")
    m_on = _vals(aci_m, "phase2_onset500_cov_pct", "scenario", "maintenance")
    m_rc = _vals(aci_m, "phase3_cov_pct", "scenario", "maintenance")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.25), dpi=300)

    # Panel (a) bars
    b1 = ax1.bar(x - 1.5 * w, zs_ov, w, color="#93C5FD", edgecolor="#1E3A8A", lw=0.6, label="ZeroShot Overall")
    b2 = ax1.bar(x - 0.5 * w, zs_m5, w, color="#1D4ED8", edgecolor="#0F172A", lw=0.6, label="ZeroShot Min-500W")
    b3 = ax1.bar(x + 0.5 * w, lp_ov, w, color="#86EFAC", edgecolor="#14532D", lw=0.6, label="LinearProbe Overall")
    b4 = ax1.bar(x + 1.5 * w, lp_m5, w, color="#15803D", edgecolor="#0F172A", lw=0.6, label="LinearProbe Min-500W")
    ax1.axhline(90.0, color="#0F172A", ls="--", lw=1.2, label="Target 90%")

    for b in list(b2) + list(b4):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h - 1.2, f"{h:.1f}", ha="center", va="top",
                 fontsize=7.4, fontweight="bold", color="white", rotation=90)
    for b in list(b1) + list(b3):
        h = b.get_height()
        if h < 88.5:
            ax1.text(b.get_x() + b.get_width() / 2, h - 1.2, f"{h:.1f}", ha="center", va="top",
                     fontsize=7.2, fontweight="bold", color="#0F172A", rotation=90)
        else:
            ax1.text(b.get_x() + b.get_width() / 2, max(h + 1.0, 91.0), f"{h:.1f}", ha="center", va="bottom",
                     fontsize=7.2, fontweight="bold", color="#1E293B", rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(mlbls, fontsize=9.0)
    ax1.set_ylim(30, 119)
    ax1.set_yticks([30, 45, 60, 75, 90, 100])
    ax1.set_ylabel("Empirical coverage (%)", fontsize=10.5)
    ax1.set_title("(a) Real WM-811K Stream A (1,067 lots)", fontsize=10.5)
    ax1.tick_params(axis="y", labelsize=9.5)
    ax1.grid(axis="y", ls=":", alpha=0.45)
    ax1.legend(fontsize=7.1, loc="upper center", ncol=3, frameon=True, framealpha=0.95,
               columnspacing=0.9, handlelength=1.4, handletextpad=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b) bars
    c1 = ax2.bar(x - 1.5 * w, p_on, w, color="#EA580C", edgecolor="#0F172A", lw=0.6, label="Main Onset-500")
    c2 = ax2.bar(x - 0.5 * w, p_rc, w, color="#FED7AA", edgecolor="#9A3412", lw=0.6, label="Main P3 Recov.")
    c3 = ax2.bar(x + 0.5 * w, m_on, w, color="#991B1B", edgecolor="#0F172A", lw=0.6, label="Maint. Onset-500")
    c4 = ax2.bar(x + 1.5 * w, m_rc, w, color="#FECACA", edgecolor="#7F1D1D", lw=0.6, label="Maint. P3 Recov.")
    ax2.axhline(90.0, color="#0F172A", ls="--", lw=1.2, label="Target 90%")

    for b in list(c1) + list(c3):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h - 0.5, f"{h:.1f}", ha="center", va="top",
                 fontsize=7.4, fontweight="bold", color="white", rotation=90)
    for b in list(c2) + list(c4):
        h = b.get_height()
        y_txt = max(h + 0.35, 90.45) if h >= 89.2 else h + 0.35
        ax2.text(b.get_x() + b.get_width() / 2, y_txt, f"{h:.1f}", ha="center", va="bottom",
                 fontsize=7.2, fontweight="bold", color="#1E293B", rotation=90)

    ax2.set_xticks(x)
    ax2.set_xticklabels(mlbls, fontsize=9.0)
    ax2.set_ylim(70, 102.5)
    ax2.set_yticks([70, 75, 80, 85, 90, 95])
    ax2.set_ylabel("Empirical coverage (%)", fontsize=10.5)
    ax2.set_title("(b) Synthetic Drift: Onset vs. Recovery", fontsize=10.5)
    ax2.tick_params(axis="y", labelsize=9.5)
    ax2.grid(axis="y", ls=":", alpha=0.45)
    ax2.legend(fontsize=7.1, loc="upper center", ncol=3, frameon=True, framealpha=0.95,
               columnspacing=0.9, handlelength=1.4, handletextpad=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(FIG_DIR, "fig9_wm811k_real_shift.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1_scratch_dilution()
    fig2_polar_unroll()
    fig3_architecture()
    fig4_d4_and_cost()
    fig5_raps_variants()
    fig6_aci_drift()
    fig7_ood_34class()
    fig8_error_taxonomy()
    fig9_wm811k_real_shift()
    print("All 9 audited figures written to", FIG_DIR)
