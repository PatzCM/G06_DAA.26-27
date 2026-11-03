"""
decision/expected_f1.py — Label-free plug-in maximisation of *expected* Macro F1.

Given calibrated probabilities P (n x K) for a batch of rows, the expected per-class counts are
    N_k  = sum_i P_ik                         (expected true members of class k)
    TP_k = sum_{i: pred_i = k} P_ik           (expected true positives)
    M_k  = #{i: pred_i = k}                   (predicted members)
    F_k  ~= 2 TP_k / (N_k + M_k)
Moving row i into class k changes F_k by approximately 2 (P_ik - F_k / 2) / (N_k + M_k), the
multiclass generalisation of the classic "optimal F1 threshold = F*/2" result.  We iterate this
assignment to a fixed point (coordinate ascent on the plug-in objective).

The rule has *no tuned parameters* and uses *no labels*: it is applied directly to the batch to
be predicted (OOF rows for validation, test rows for the submission) so it cannot overfit.
"""
from typing import Optional
import numpy as np
from config import cfg


def expected_macro_f1(P: np.ndarray, pred: np.ndarray) -> float:
    K = P.shape[1]
    N = P.sum(0)
    M = np.bincount(pred, minlength=K)
    TP = np.bincount(pred, weights=P[np.arange(len(pred)), pred], minlength=K)
    return float(np.mean(2 * TP / np.maximum(N + M, 1e-9)))


class ExpectedF1Decision:
    def __init__(self, max_iter: int = 50, damping: float = 1.0):
        self.max_iter, self.damping = max_iter, damping

    def predict(self, P: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        P = np.asarray(P, float)
        n, K = P.shape
        if mask is not None:
            mask = np.asarray(mask, bool)
            P = np.where(mask, P, 0.0)
            P /= np.clip(P.sum(axis=1, keepdims=True), 1e-12, None)
            pred = np.where(mask, P, -1e9).argmax(1)
        else:
            pred = P.argmax(1)

        N = P.sum(0)
        for _ in range(self.max_iter):
            M = np.bincount(pred, minlength=K).astype(float)
            TP = np.bincount(pred, weights=P[np.arange(n), pred], minlength=K)
            F = 2 * TP / np.maximum(N + M, 1e-9)
            gain = (P - self.damping * F[None, :] / 2) / np.maximum(N + M, 1e-9)[None, :]
            if mask is not None:
                gain = np.where(mask, gain, -1e9)
            new = gain.argmax(1)
            if np.array_equal(new, pred):
                break
            pred = new
        # safety: the update is an approximation; never return something worse than argmax
        # under the plug-in objective (guards against degenerate fixed points)
        base_pred = (np.where(mask, P, -1e9) if mask is not None else P).argmax(1)
        if expected_macro_f1(P, pred) < expected_macro_f1(P, base_pred):
            return base_pred
        return pred
