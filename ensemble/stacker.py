"""
ensemble/stacker.py — Second-level (meta) learner on out-of-fold base-model outputs.

Meta features per row:
  * log-probabilities of every probabilistic base model (16 columns each)
  * ordinal-regression score r and r^2.  With one weight per class, a multinomial logistic
    regression on (r, r^2) produces per-class quadratics a_k + b_k r + c_k r^2, i.e. a
    Gaussian likelihood around the predicted continuous age, which redistributes mass between
    neighbouring brackets — exactly where >80% of the errors are.
  * the bracket expectation E[k] and spread of each classifier (ordinal summary statistics).

Meta OOF predictions are produced with an inner CV over the (already out-of-fold) features, so
the reported score is not optimistic.
"""
from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from config import cfg

EPS = 1e-6


def build_meta_features(prob_outputs: Dict[str, np.ndarray],
                        reg_outputs: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
    k = np.arange(cfg.N_CLASSES)
    blocks: List[np.ndarray] = []
    for name in sorted(prob_outputs):
        P = np.clip(prob_outputs[name], EPS, 1.0)
        P = P / P.sum(axis=1, keepdims=True)
        mu = P @ k
        sd = np.sqrt(np.maximum(P @ (k ** 2) - mu ** 2, 0))
        blocks += [np.log(P), mu[:, None], sd[:, None]]
    for name in sorted(reg_outputs or {}):
        r = np.asarray(reg_outputs[name]).reshape(-1)
        blocks += [r[:, None], (r ** 2)[:, None] / cfg.N_CLASSES]
    return np.hstack(blocks)


class LogisticStacker:
    def __init__(self, C: float = 0.05, n_splits: int = cfg.N_SPLITS, seed: int = cfg.RANDOM_SEED):
        self.C, self.n_splits, self.seed = C, n_splits, seed
        self.model = None

    def _new(self):
        return make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=2000))

    def oof_predict_proba(self, M: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Inner-CV meta predictions for the training rows (honest evaluation)."""
        out = np.zeros((len(y), cfg.N_CLASSES))
        skf = StratifiedKFold(self.n_splits, shuffle=True, random_state=self.seed + 1)
        for tr, va in skf.split(M, y):
            out[va] = self._new().fit(M[tr], y[tr]).predict_proba(M[va])
        return out

    def fit(self, M: np.ndarray, y: np.ndarray):
        self.model = self._new().fit(M, y)
        return self

    def predict_proba(self, M: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(M)
