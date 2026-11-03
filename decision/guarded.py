"""
decision/guarded.py — Final decision layer with *validated* post-processing.

Candidate rules (applied to the ensemble probabilities P and the ordinal regression score r):
  argmax            : plain Bayes-accuracy rule (reference)
  expF1             : label-free plug-in maximisation of expected Macro F1 (no parameters)
  reg               : Gaussian ordinal prior  log P_k - beta (k - r)^2   (beta cross-fitted)
  reg+expF1         : prior first, then expected-F1 assignment
  bias              : per-class Macro-F1 biases (16 params, cross-fitted)

Each rule's score is an *honest* OOF Macro F1: parameter-free rules are evaluated directly on
OOF predictions; rules with parameters are evaluated by cross-fitting (parameters learnt on 4/5
of the OOF rows, applied to the remaining 1/5).  The best rule is selected only if it beats
plain argmax by `min_gain`, then refitted on all OOF rows and applied to the test set.
"""
from typing import Callable, Dict, Optional, Tuple
import numpy as np
from sklearn.model_selection import StratifiedKFold
from config import cfg
from .fusion import FusionDecision
from .macro_f1 import fast_macro_f1
from .expected_f1 import ExpectedF1Decision

K = cfg.N_CLASSES


def _softmax(S):
    S = S - S.max(1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(1, keepdims=True)


def _apply_prior(P, r, beta):
    if r is None or beta == 0:
        return P
    return _softmax(np.log(np.clip(P, 1e-9, 1)) - beta * (np.arange(K)[None, :] - r[:, None]) ** 2)


class GuardedDecision:
    def __init__(self, beta_grid=(0.0, 0.05, 0.1, 0.2, 0.3), min_gain: float = 0.0005,
                 seed: int = cfg.RANDOM_SEED, verbose: bool = True):
        self.beta_grid, self.min_gain, self.seed, self.verbose = beta_grid, min_gain, seed, verbose
        self.rule_: str = "argmax"
        self.beta_: float = 0.0
        self.bias_model_: Optional[FusionDecision] = None
        self.report: Dict[str, float] = {}

    # ---- parameter fitting helpers -------------------------------------------------------
    def _fit_beta(self, P, y, r, then_expf1: bool, mask: Optional[np.ndarray] = None) -> float:
        best, best_b = -1.0, 0.0
        for b in self.beta_grid:
            Q = _apply_prior(P, r, b)
            if mask is not None:
                Q = np.where(mask, Q, 0.0)
                Q /= np.clip(Q.sum(axis=1, keepdims=True), 1e-12, None)
            if then_expf1:
                pred = ExpectedF1Decision().predict(Q, mask=mask)
            else:
                score = np.where(mask, Q, -1e9) if mask is not None else Q
                pred = score.argmax(1)
            s = fast_macro_f1(y, pred)
            if s > best + 1e-9:
                best, best_b = s, b
        return best_b

    def _cross_fit(self, fit_predict: Callable, P, y, r, mask: Optional[np.ndarray] = None) -> np.ndarray:
        out = np.zeros(len(y), dtype=int)
        skf = StratifiedKFold(5, shuffle=True, random_state=self.seed + 11)
        for tr, va in skf.split(P, y):
            mtr = None if mask is None else mask[tr]
            mva = None if mask is None else mask[va]
            out[va] = fit_predict(P[tr], y[tr], None if r is None else r[tr],
                                  P[va], None if r is None else r[va], mtr, mva)
        return out

    # ---- public API ------------------------------------------------------------------------
    def fit(self, P: np.ndarray, y: np.ndarray, r: Optional[np.ndarray] = None,
            mask: Optional[np.ndarray] = None):
        y = np.asarray(y)
        if mask is not None:
            mask = np.asarray(mask, bool)
            P = np.where(mask, P, 0.0)
            P /= np.clip(P.sum(axis=1, keepdims=True), 1e-12, None)

        scores: Dict[str, Tuple[float, np.ndarray]] = {}
        scores["argmax"] = fast_macro_f1(y, (np.where(mask, P, -1e9) if mask is not None else P).argmax(1))
        scores["expF1"] = fast_macro_f1(y, ExpectedF1Decision().predict(P, mask=mask))
        if r is not None:
            for name, then in (("reg", False), ("reg+expF1", True)):
                def fp(Ptr, ytr, rtr, Pva, rva, mtr=None, mva=None, then=then):
                    b = self._fit_beta(Ptr, ytr, rtr, then, mask=mtr)
                    Q = _apply_prior(Pva, rva, b)
                    if mva is not None:
                        Q = np.where(mva, Q, 0.0)
                        Q /= np.clip(Q.sum(axis=1, keepdims=True), 1e-12, None)
                    if then:
                        return ExpectedF1Decision().predict(Q, mask=mva)
                    else:
                        score = np.where(mva, Q, -1e9) if mva is not None else Q
                        return score.argmax(1)
                scores[name] = fast_macro_f1(y, self._cross_fit(fp, P, y, r, mask=mask))
        scores["bias"] = fast_macro_f1(y, FusionDecision(weight_grid=(1.0,), beta_grid=(0.0,), use_bias=True,
                                                         seed=self.seed).cross_fitted_predict({"e": P}, y))
        self.report = {f"oof_{k}": v for k, v in scores.items()}
        base = scores["argmax"]
        best = max(scores, key=scores.get)
        self.rule_ = best if scores[best] > base + self.min_gain else "argmax"
        if self.verbose:
            for k, v in scores.items():
                print(f"[Decision] {k:10s} honest OOF Macro F1 = {v:.4f}")
        # refit selected rule on all OOF rows
        if self.rule_ in ("reg", "reg+expF1"):
            self.beta_ = self._fit_beta(P, y, r, self.rule_ == "reg+expF1", mask=mask)
        if self.rule_ == "bias":
            self.bias_model_ = FusionDecision(weight_grid=(1.0,), beta_grid=(0.0,), use_bias=True,
                                              seed=self.seed).fit({"e": P}, y)
        self.report["selected_rule"] = self.rule_
        self.report["selected_oof_macro_f1"] = scores[self.rule_]
        if self.verbose:
            print(f"[Decision] selected rule: {self.rule_} (beta={self.beta_}) "
                  f"-> honest OOF Macro F1 {scores[self.rule_]:.4f}")
        return self

    def predict(self, P: np.ndarray, r: Optional[np.ndarray] = None,
                mask: Optional[np.ndarray] = None) -> np.ndarray:
        if mask is not None:
            mask = np.asarray(mask, bool)
            P = np.where(mask, P, 0.0)
            P /= np.clip(P.sum(axis=1, keepdims=True), 1e-12, None)
        if self.rule_ == "argmax":
            score = np.where(mask, P, -1e9) if mask is not None else P
            return score.argmax(1)
        if self.rule_ == "expF1":
            return ExpectedF1Decision().predict(P, mask=mask)
        if self.rule_ in ("reg", "reg+expF1"):
            Q = _apply_prior(P, r, self.beta_)
            if mask is not None:
                Q = np.where(mask, Q, 0.0)
                Q /= np.clip(Q.sum(axis=1, keepdims=True), 1e-12, None)
            if self.rule_ == "reg+expF1":
                return ExpectedF1Decision().predict(Q, mask=mask)
            else:
                score = np.where(mask, Q, -1e9) if mask is not None else Q
                return score.argmax(1)
        if self.rule_ == "bias":
            pred = self.bias_model_.predict({"e": P})
            if mask is not None:
                infeasible = ~mask[np.arange(len(pred)), pred]
                if np.any(infeasible):
                    P_masked = np.where(mask, P, -1e9)
                    pred[infeasible] = P_masked.argmax(1)[infeasible]
            return pred
        raise ValueError(self.rule_)

    def honest_oof_predict(self, P: np.ndarray, y: np.ndarray, r: Optional[np.ndarray] = None,
                           mask: Optional[np.ndarray] = None):
        """OOF labels of the selected rule, produced without using the row's own label."""
        y = np.asarray(y)
        if self.rule_ in ("argmax", "expF1"):
            return self.predict(P, r, mask=mask)
        if self.rule_ in ("reg", "reg+expF1"):
            then = self.rule_ == "reg+expF1"
            def fp(Ptr, ytr, rtr, Pva, rva, mtr=None, mva=None):
                b = self._fit_beta(Ptr, ytr, rtr, then, mask=mtr)
                Q = _apply_prior(Pva, rva, b)
                if mva is not None:
                    Q = np.where(mva, Q, 0.0)
                    Q /= np.clip(Q.sum(axis=1, keepdims=True), 1e-12, None)
                if then:
                    return ExpectedF1Decision().predict(Q, mask=mva)
                else:
                    score = np.where(mva, Q, -1e9) if mva is not None else Q
                    return score.argmax(1)
            return self._cross_fit(fp, P, y, r, mask=mask)
        pred = FusionDecision(weight_grid=(1.0,), beta_grid=(0.0,), use_bias=True,
                              seed=self.seed).cross_fitted_predict({"e": P}, y)
        if mask is not None:
            infeasible = ~mask[np.arange(len(pred)), pred]
            if np.any(infeasible):
                P_masked = np.where(mask, P, -1e9)
                pred[infeasible] = P_masked.argmax(1)[infeasible]
        return pred
