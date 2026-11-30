"""
kaggle_tabpfn/export_bundle.py — Build leak-free fold matrices locally and pack them for Kaggle.

Run from the project root:   python -m kaggle_tabpfn.export_bundle
Output: kaggle_tabpfn/upload/tabpfn_bundle.npz   (upload this file as a Kaggle Dataset)

The folds are the exact same StratifiedKFold(5, seed=2026) splits used by main.py, so the
TabPFN OOF predictions can be blended with the cached artifacts/ predictions.
Feature selection (top-N by LightGBM gain) is fitted on each fold's *training rows only*.
"""
import sys
from pathlib import Path
import numpy as np
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import cfg                                   # noqa: E402
from data.loader import load_train_data, load_test_data  # noqa: E402
from ensemble.cv import FoldCache                        # noqa: E402

N_FEATURES = 300


def top_features(X, y, n=N_FEATURES):
    params = dict(objective="regression", learning_rate=0.05, num_leaves=15, feature_fraction=0.5,
                  min_data_in_leaf=25, verbose=-1, seed=cfg.RANDOM_SEED, num_threads=cfg.N_JOBS)
    b = lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=300)
    gain = b.feature_importance("gain")
    return np.sort(np.argsort(-gain)[:n])


def main():
    X, y, _ = load_train_data()
    X_test, _ = load_test_data()
    cache = FoldCache(X, y, X_test)
    yv = y.values
    out = {"y": yv.astype(np.int8)}
    for k, f in enumerate(cache.folds):
        cols = top_features(f.X_tr, yv[f.tr_idx])
        out[f"tr_idx_{k}"], out[f"va_idx_{k}"] = f.tr_idx, f.va_idx
        out[f"Xtr_{k}"] = f.X_tr.iloc[:, cols].to_numpy(np.float32)
        out[f"Xva_{k}"] = f.X_va.iloc[:, cols].to_numpy(np.float32)
        print(f"fold {k}: train {out[f'Xtr_{k}'].shape}  val {out[f'Xva_{k}'].shape}")
    full = cache.full
    cols = top_features(full.X_tr, yv)
    out["Xall"] = full.X_tr.iloc[:, cols].to_numpy(np.float32)
    out["Xte"] = full.X_te.iloc[:, cols].to_numpy(np.float32)
    print(f"full: train {out['Xall'].shape}  test {out['Xte'].shape}")
    dest = Path(__file__).resolve().parent / "upload"
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest / "tabpfn_bundle.npz", **out)
    print("wrote", dest / "tabpfn_bundle.npz")


if __name__ == "__main__":
    main()
