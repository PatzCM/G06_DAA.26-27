"""
ensemble/cv.py — Leakage-safe cross-validation harness.

For every fold the FeaturePipeline and categorical encoders are *fitted on the training part
only* and then applied to the validation part and to the test set.  Fold matrices are cached
so that all base models share the exact same (leak-free) inputs.
"""
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from config import cfg
from features.pipeline import FeaturePipeline
from encoders.ordinal import TargetOrderedEncoder


@dataclass
class FoldData:
    tr_idx: np.ndarray
    va_idx: np.ndarray
    X_tr: pd.DataFrame
    X_va: pd.DataFrame
    X_te: Optional[pd.DataFrame]


def build_fold_matrices(fp: FeaturePipeline, enc, X_tr, y_tr, X_others: List[pd.DataFrame]):
    Z_tr = fp.fit_transform(X_tr, y_tr)
    Z_tr = enc.fit(Z_tr, y_tr).transform(Z_tr)
    cat_cols = list(getattr(enc, "categorical_cols", []))
    Z_tr.attrs["cat_cols"] = cat_cols
    outs = []
    for Xo in X_others:
        if Xo is None:
            outs.append(None)
            continue
        Zo = enc.transform(fp.transform(Xo))[Z_tr.columns]
        Zo.attrs["cat_cols"] = cat_cols
        outs.append(Zo)
    return Z_tr, outs


class FoldCache:
    """Pre-computes leak-free fold matrices once and serves them to every base model."""

    def __init__(self, X: pd.DataFrame, y: pd.Series, X_test: Optional[pd.DataFrame] = None,
                 n_splits: int = cfg.N_SPLITS, seed: int = cfg.RANDOM_SEED,
                 encoder_factory: Callable = TargetOrderedEncoder, verbose: bool = True):
        self.X, self.y, self.X_test = X.reset_index(drop=True), y.reset_index(drop=True), X_test
        self.n_splits, self.seed = n_splits, seed
        self.folds: List[FoldData] = []
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        t = time.time()
        for k, (tr, va) in enumerate(skf.split(self.X, self.y)):
            Z_tr, (Z_va, Z_te) = build_fold_matrices(
                FeaturePipeline(), encoder_factory(), self.X.iloc[tr], self.y.iloc[tr],
                [self.X.iloc[va], X_test])
            self.folds.append(FoldData(tr, va, Z_tr, Z_va, Z_te))
            if verbose:
                print(f"[FoldCache] fold {k+1}/{n_splits} features={Z_tr.shape[1]} ({time.time()-t:.0f}s)")
        # Full-data matrices: test predictions come from models refitted on all training rows
        # (learning curve: 80% -> 100% of the data is worth ~+0.005 Macro F1).  OOF scores are
        # unaffected — validation rows are still only ever predicted by fold models.
        self.full: Optional[FoldData] = None
        if X_test is not None and cfg.REFIT_FULL:
            Z_all, (Z_te,) = build_fold_matrices(FeaturePipeline(), encoder_factory(), self.X, self.y, [X_test])
            self.full = FoldData(np.arange(len(self.y)), np.array([], int), Z_all, None, Z_te)
            if verbose:
                print(f"[FoldCache] full-data matrices features={Z_all.shape[1]} ({time.time()-t:.0f}s)")


def run_oof(cache: FoldCache, model_factory: Callable, name: str = "model",
            n_outputs: int = cfg.N_CLASSES, verbose: bool = True) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Fit a fresh model per fold; return OOF predictions and fold-averaged test predictions."""
    n = len(cache.y)
    oof = np.zeros((n, n_outputs))
    test = None if cache.X_test is None else np.zeros((len(cache.X_test), n_outputs))
    t = time.time()
    for fold in cache.folds:
        model = model_factory()
        model.fit(fold.X_tr, cache.y.iloc[fold.tr_idx])
        oof[fold.va_idx] = _as_2d(model.predict_proba(fold.X_va))
        if test is not None and cache.full is None:
            test += _as_2d(model.predict_proba(fold.X_te)) / len(cache.folds)
    if test is not None and cache.full is not None:
        model = model_factory()
        model.fit(cache.full.X_tr, cache.y)
        test = _as_2d(model.predict_proba(cache.full.X_te))
    if verbose:
        print(f"[OOF] {name}: done in {time.time()-t:.0f}s")
    return oof, test


def _as_2d(a):
    a = np.asarray(a)
    return a.reshape(-1, 1) if a.ndim == 1 else a
