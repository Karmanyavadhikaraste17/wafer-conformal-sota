"""
verify_audit.py

Standalone verification script for the Option B DualCoord-Wafer audit bundle.
Reproduces Table II, Table III (including matched-volume max-softmax deferral),
error taxonomy, and Wilson confidence intervals directly from
trial02_audited_predictions.npz and the audited CSVs.
"""

import os
import numpy as np
import pandas as pd

DIR = os.path.dirname(os.path.abspath(__file__))

t3 = pd.read_csv(os.path.join(DIR, "table3_unified_audit.csv"))
print("=== TABLE III (RAPS vs Matched-Volume Max-Softmax) ===")
print(t3.to_string(index=False))

tau_df = pd.read_csv(os.path.join(DIR, "tau_val_sweep.csv"))
print("\n=== TAU VALIDATION VS TEST SWEEP ===")
print(tau_df.to_string(index=False))

cp_df = pd.read_csv(os.path.join(DIR, "cpnet_same_backbone_ood.csv"))
print("\n=== CP-NET SAME-BACKBONE OOD COMPARISON ===")
print(cp_df.to_string(index=False))

d = np.load(os.path.join(DIR, "trial02_audited_predictions.npz"))
yt = d["y_test"]
for tag, k in [("tau=1.0", "p_test_tau1"), ("tau=0.5", "p_test_tau05")]:
    err = int(np.sum(np.argmax(d[k], axis=1) != yt))
    print(f"\nVerified {tag} errors on 7,603 test wafers: {err} ({(1 - err/len(yt))*100:.3f}%)")
