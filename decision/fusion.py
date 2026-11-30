"""
decision/fusion.py — Ordinal-aware fusion of base-model outputs + Macro-F1 decision rule.

score_k(x) = sum_m w_m * log P_m(k|x)                (log-linear pool of classifiers)
           - beta * (k - r(x))^2                      (Gaussian prior around the ordinal
                                                       regression estimate r(x))
           + b_k                                      (Macro-F1 class biases)
label(x)   = argmax_k score_k(x)

Why: >80% of errors are +-1 bracket.  The regression term concentrates the decision around
the continuous age estimate (sharpening between neighbours), the pooled classifier supplies
the bracket-specific evidence, and b_k trades precision/recall per class for Macro F1.

All parameters are low-dimensional (M weights, 1 beta, 16 biases) and are tuned on OOF
predictions only.  `cross_fitted_predict` gives an honest (nested) estimate.
"""
import itertools
from typing import Dict, List, Optional
import numpy as np
from sklearn.model_selection import StratifiedKFold
from config import cfg
from .macro_f1 import MacroF1Decision, fast_macro_f1

K = cfg.N_CLASSES


def _log(P):
    return np.log(np.clip(P, 1e-9, 1.0))


class FusionDecision:
    def __init__(self, weight_grid=(0.0, 0.5, 1.0), beta_grid=(0.0, 0.1, 0.2, 0.3, 0.5, 0.7),
                 use_bias: bool = True, seed: int = cfg.RANDOM_SEED):
        self.weight_grid, self.beta_grid = weight_grid, beta_grid
        self.use_bias, self.seed = use_bias, seed
        self.weights_: Optional[np.ndarray] = None
        self.beta_: float = 0.0
        self.bias_: np.ndarray = np.zeros(K)
        self.names_: List[str] = []

    def _scores(self, probs: List[np.ndarray], r: Optional[np.ndarray], w, beta):
        S = sum(wi * _log(P) for wi, P in zip(w, probs)) / max(sum(w), 1e-9)
        if r is not None and beta > 0:
            S = S - beta * (np.arange(K)[None, :] - r[:, None]) ** 2
        return S

    def fit(self, prob_outputs: Dict[str, np.ndarray], y: np.ndarray, r: Optional[np.ndarray] = None):
        y = np.asarray(y)
        self.names_ = sorted(prob_outputs)
        probs = [prob_outputs[n] for n in self.names_]
        best = (-1, None, 0.0)
        combos = [c for c in itertools.product(self.weight_grid, repeat=len(probs)) if max(c) == 1.0]
        for w in combos:
            for beta in (self.beta_grid if r is not None else (0.0,)):
                s = fast_macro_f1(y, self._scores(probs, r, w, beta).argmax(1))
                if s > best[0]:
                    best = (s, np.array(w, float), beta)
        _, self.weights_, self.beta_ = best
        if self.use_bias:
            S = self._scores(probs, r, self.weights_, self.beta_)
            # MacroF1Decision works on probabilities: feed softmax of the fused scores
            Pf = np.exp(S - S.max(1, keepdims=True)); Pf /= Pf.sum(1, keepdims=True)
            self.bias_ = MacroF1Decision(seed=self.seed).fit(Pf, y).bias_
        return self

    def decision_scores(self, prob_outputs: Dict[str, np.ndarray], r: Optional[np.ndarray] = None):
        probs = [prob_outputs[n] for n in self.names_]
        S = self._scores(probs, r, self.weights_, self.beta_)
        S = S - S.max(1, keepdims=True)
        S = S - np.log(np.exp(S).sum(1, keepdims=True))     # normalised log-probabilities
        return S + self.bias_

    def predict(self, prob_outputs: Dict[str, np.ndarray], r: Optional[np.ndarray] = None):
        return self.decision_scores(prob_outputs, r).argmax(1)

    def cross_fitted_predict(self, prob_outputs, y, r=None, n_splits: int = 5) -> np.ndarray:
        y = np.asarray(y)
        out = np.zeros(len(y), dtype=int)
        skf = StratifiedKFold(n_splits, shuffle=True, random_state=self.seed + 11)
        for tr, va in skf.split(np.zeros(len(y)), y):
            sub = FusionDecision(self.weight_grid, self.beta_grid, self.use_bias, self.seed)
            sub.fit({k: v[tr] for k, v in prob_outputs.items()}, y[tr], None if r is None else r[tr])
            out[va] = sub.predict({k: v[va] for k, v in prob_outputs.items()}, None if r is None else r[va])
        return out
