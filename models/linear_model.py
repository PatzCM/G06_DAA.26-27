"""
models/linear_model.py — Regularised multinomial logistic regression on the (target-ordered,
already numeric) feature matrix.  Adds a smooth, low-variance view for ensemble diversity.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from .base import BaseModelWrapper


class LogisticModel(BaseModelWrapper):
    def __init__(self, C: float = 0.05, max_iter: int = 400):
        self.C, self.max_iter = C, max_iter
        self.scaler = StandardScaler()
        self.medians = None
        self.cols = None
        self.model = None

    def _prep(self, X: pd.DataFrame, fit: bool = False) -> np.ndarray:
        X = X.astype(float)
        if fit:
            self.cols = list(X.columns)
            self.medians = X.median()
        X = X[self.cols]
        miss = X.isna().astype(float).values[:, self._miss_cols] if not fit else None
        if fit:
            self._miss_cols = np.where(X.isna().mean().values > 0.01)[0]
            miss = X.isna().astype(float).values[:, self._miss_cols]
        Z = np.hstack([X.fillna(self.medians).values, miss])
        Z = self.scaler.fit_transform(Z) if fit else self.scaler.transform(Z)
        return np.clip(Z, -6, 6)

    def fit(self, X_train, y_train, eval_set=None):
        Z = self._prep(X_train, fit=True)
        self.model = LogisticRegression(C=self.C, max_iter=self.max_iter)
        self.model.fit(Z, np.asarray(y_train))
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self._prep(X))

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)
