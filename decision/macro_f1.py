"""
decision/macro_f1.py — Turns calibrated class probabilities into labels that maximise Macro F1.

argmax(p) maximises expected *accuracy*.  Macro F1 instead weights each bracket equally, so
it pays to predict a minority / hard bracket more often than its posterior alone suggests
(recall on small classes is worth as much as on big ones).  We learn one additive bias b_k
per class on the log-probabilities, label = argmax_k(log p_k + b_k), by regularised
coordinate ascent on out-of-fold predictions.

To avoid overfitting (16 free parameters on ~11k rows), the search:
  * uses a coarse grid and few passes,
  * optimises the *average* Macro F1 over bootstrap resamples (smoother objective),
  * shrinks the final biases toward 0.
"""
from typing import Optional
import numpy as np
from config import cfg


def fast_macro_f1(y: np.ndarray, p: np.ndarray, K: int = cfg.N_CLASSES) -> float:
    cm = np.bincount(np.asarray(y) * K + np.asarray(p), minlength=K * K).reshape(K, K)
    tp = np.diag(cm)
    return float(np.mean(2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1)))


class MacroF1Decision:
    def __init__(self, grid: Optional[np.ndarray] = None, n_passes: int = 2, n_boot: int = 8,
                 shrink: float = 0.5, seed: int = cfg.RANDOM_SEED):
        self.grid = np.linspace(-0.6, 0.6, 13) if grid is None else grid
        self.n_passes, self.n_boot, self.shrink, self.seed = n_passes, n_boot, shrink, seed
        self.bias_ = np.zeros(cfg.N_CLASSES)

    def _objective(self, L, y, b, boots):
        pred = (L + b).argmax(1)
        return np.mean([fast_macro_f1(y[i], pred[i]) for i in boots])

    def fit(self, P: np.ndarray, y: np.ndarray):
        y = np.asarray(y)
        L = np.log(np.clip(P, 1e-9, 1))
        rng = np.random.default_rng(self.seed)
        boots = [rng.integers(0, len(y), len(y)) for _ in range(self.n_boot)]
        b = np.zeros(P.shape[1])
        best = self._objective(L, y, b, boots)
        for _ in range(self.n_passes):
            improved = False
            for k in range(P.shape[1]):
                for g in self.grid:
                    cand = b.copy(); cand[k] = g
                    s = self._objective(L, y, cand, boots)
                    if s > best + 1e-5:
                        best, b, improved = s, cand, True
            if not improved:
                break
        self.bias_ = b * self.shrink
        return self

    def predict(self, P: np.ndarray) -> np.ndarray:
        return (np.log(np.clip(P, 1e-9, 1)) + self.bias_).argmax(1)

    def cross_fitted_predict(self, P: np.ndarray, y: np.ndarray, n_splits: int = 5) -> np.ndarray:
        """Honest estimate: biases learnt on k-1 folds of OOF probabilities, applied to the rest."""
        from sklearn.model_selection import StratifiedKFold
        out = np.zeros(len(y), dtype=int)
        for tr, va in StratifiedKFold(n_splits, shuffle=True, random_state=self.seed + 7).split(P, y):
            d = MacroF1Decision(self.grid, self.n_passes, self.n_boot, self.shrink, self.seed).fit(P[tr], y[tr])
            out[va] = d.predict(P[va])
        return out
