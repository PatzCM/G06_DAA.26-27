"""
kaggle_tabpfn/tabpfn_kaggle.py — Run on a Kaggle GPU notebook (or any CUDA machine).

Cumulative-link ordinal TabPFN: 15 binary TabPFN classifiers for P(y > t), t = 0..14,
P(y = k) = P(y > k-1) - P(y > k)   (same decomposition as models/ordinal_model.py).

Outputs (download them from the notebook's Output tab into kaggle_tabpfn/outputs/):
    oof_tabpfn.npy   (10962 x 16)  out-of-fold class probabilities
    test_tabpfn.npy  (3655 x 16)   test probabilities from the full-data fit
Progress is checkpointed per fold, so a restarted session resumes where it stopped.
"""
import glob
import os
import time
import numpy as np
import torch

# TabPFN weights need a one-time license acceptance (https://ux.priorlabs.ai -> License tab).
# Headless environments authenticate with TABPFN_TOKEN; on Kaggle store it as a Secret.
os.environ.setdefault("TABPFN_NO_BROWSER", "1")
if "TABPFN_TOKEN" not in os.environ:
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ["TABPFN_TOKEN"] = UserSecretsClient().get_secret("TABPFN_TOKEN")
    except Exception as e:  # not on Kaggle, or secret not attached
        print("warning: TABPFN_TOKEN not set:", e)
from tabpfn import TabPFNClassifier  # noqa: E402

BUNDLE = glob.glob("/kaggle/input/**/tabpfn_bundle.npz", recursive=True) or ["tabpfn_bundle.npz"]
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
K = 16
N_ESTIMATORS = int(os.environ.get("TABPFN_N_ESTIMATORS", "4"))   # lower to 2 if too slow
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("bundle:", BUNDLE[0], "| device:", DEVICE, "| n_estimators:", N_ESTIMATORS)
D = np.load(BUNDLE[0])
y = D["y"].astype(int)


def ordinal_proba(Xtr, ytr, Xpred_list):
    G = [np.zeros((len(Xp), K - 1)) for Xp in Xpred_list]
    for t in range(K - 1):
        clf = TabPFNClassifier(device=DEVICE, n_estimators=N_ESTIMATORS, random_state=2026,
                               ignore_pretraining_limits=True)
        clf.fit(Xtr, (ytr > t).astype(int))
        for g, Xp in zip(G, Xpred_list):
            g[:, t] = clf.predict_proba(Xp)[:, 1]
    out = []
    for g in G:
        g = np.minimum.accumulate(g, axis=1)
        P = np.clip(np.hstack([np.ones((len(g), 1)), g]) - np.hstack([g, np.zeros((len(g), 1))]), 1e-6, None)
        out.append(P / P.sum(1, keepdims=True))
    return out


oof = np.zeros((len(y), K))
for k in range(5):
    ck = f"{OUT}/oof_fold{k}.npy"
    va = D[f"va_idx_{k}"]
    if os.path.exists(ck):
        oof[va] = np.load(ck)
        print(f"fold {k}: resumed from checkpoint")
        continue
    t0 = time.time()
    (P,) = ordinal_proba(D[f"Xtr_{k}"], y[D[f"tr_idx_{k}"]], [D[f"Xva_{k}"]])
    np.save(ck, P)
    oof[va] = P
    acc = (P.argmax(1) == y[va]).mean()
    print(f"fold {k}: {time.time() - t0:.0f}s  accuracy {acc:.3f}", flush=True)
np.save(f"{OUT}/oof_tabpfn.npy", oof)

if not os.path.exists(f"{OUT}/test_tabpfn.npy"):
    t0 = time.time()
    (P_te,) = ordinal_proba(D["Xall"], y, [D["Xte"]])
    np.save(f"{OUT}/test_tabpfn.npy", P_te)
    print(f"test: {time.time() - t0:.0f}s")

try:
    from sklearn.metrics import f1_score
    print("TabPFN OOF Macro F1 (argmax):", round(f1_score(y, oof.argmax(1), average="macro"), 4))
except ImportError:
    pass
print("done -> download oof_tabpfn.npy and test_tabpfn.npy from", OUT)
