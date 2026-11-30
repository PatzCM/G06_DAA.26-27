"""
encoders/ordinal.py — Categorical encoders (fit on the training fold only).
"""
from typing import Dict, List
import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
from features.base import BaseTransformer


class CategoricalOrdinalEncoder(BaseTransformer):
    """Arbitrary (lexicographic) integer codes; unknown categories -> -1."""

    def __init__(self, fill_na_value: float = -1.0):
        self.fill_na_value = fill_na_value
        self.encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        self.categorical_cols: List[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series = None):
        self.categorical_cols = list(X.select_dtypes(include=["object", "string", "category"]).columns)
        if self.categorical_cols:
            self.encoder.fit(X[self.categorical_cols].astype(str))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        if self.categorical_cols:
            X[self.categorical_cols] = self.encoder.transform(X[self.categorical_cols].astype(str))
        return X.fillna(self.fill_na_value)


class TargetOrderedEncoder(BaseTransformer):
    """
    Encodes each category by its *rank* of smoothed mean target (mean age bracket) computed on
    the training fold.  For an ordinal target this makes every categorical column monotone with
    age, so a single tree split separates "younger" from "older" answers.  Using the rank (not
    the mean itself) limits target leakage into the training rows.

    Missing values stay NaN (handled natively by GBDTs); unseen/rare categories -> NaN.
    """

    def __init__(self, smoothing: float = 20.0, min_count: int = 5):
        self.smoothing = smoothing
        self.min_count = min_count
        self.maps: Dict[str, Dict[str, float]] = {}
        self.categorical_cols: List[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series):
        y = pd.Series(np.asarray(y, dtype=float), index=X.index)
        prior = y.mean()
        self.categorical_cols = list(X.select_dtypes(include=["object", "string", "category"]).columns)
        self.maps = {}
        for col in self.categorical_cols:
            s = X[col].astype(object)
            stats = y.groupby(s).agg(["sum", "count"])
            stats = stats[stats["count"] >= self.min_count]
            smooth = (stats["sum"] + prior * self.smoothing) / (stats["count"] + self.smoothing)
            ranks = smooth.rank(method="dense")
            self.maps[col] = ranks.to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col in self.categorical_cols:
            if col in X.columns:
                X[col] = X[col].astype(object).map(self.maps[col]).astype(float)
        return X


class FrequencyEncoder(BaseTransformer):
    """Adds `<col>_FREQ` = relative frequency of the category in the training fold."""

    def __init__(self):
        self.maps: Dict[str, Dict[str, float]] = {}

    def fit(self, X: pd.DataFrame, y=None):
        cols = X.select_dtypes(include=["object", "string", "category"]).columns
        self.maps = {c: X[c].astype(object).value_counts(normalize=True).to_dict() for c in cols}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        new = {f"{c}_FREQ": X[c].astype(object).map(m).astype(float) for c, m in self.maps.items() if c in X}
        return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)
