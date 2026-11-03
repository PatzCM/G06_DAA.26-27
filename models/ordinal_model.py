"""
models/ordinal_model.py — Frank & Hall cumulative-link decomposition with LightGBM.

AGE_RANGE is ordinal, so instead of 16 unrelated softmax outputs we fit K-1 binary models
estimating P(y > t) for t = 0..K-2.  Class probabilities are recovered by differencing:
    P(y = k) = P(y > k-1) - P(y > k)
Each binary task pools all brackets on either side of a threshold, so minority brackets borrow
strength from their neighbours, which particularly helps the small brackets (e.g. 1, 15).
The expected bracket sum_t P(y > t) is also a very good continuous age estimate.
"""
from typing import Optional
import numpy as np
import lightgbm as lgb
from .base import BaseModelWrapper
from config import cfg


class CumulativeOrdinalLGB(BaseModelWrapper):
    def __init__(self, num_boost_round: int = 250, seed: int = cfg.RANDOM_SEED,
                 n_classes: int = cfg.N_CLASSES, **kwargs):
        self.params = {
            "objective": "binary", "learning_rate": 0.05, "num_leaves": 15,
            "min_data_in_leaf": 25, "feature_fraction": 0.3, "bagging_fraction": 0.8,
            "bagging_freq": 1, "lambda_l2": 5.0, "max_bin": 127, "verbose": -1,
            "seed": seed, "num_threads": cfg.N_JOBS,
        }
        self.params.update(kwargs)
        self.num_boost_round = num_boost_round
        self.K = n_classes
        self.boosters = []

    def fit(self, X_train, y_train, eval_set=None):
        y = np.asarray(y_train)
        self.boosters = []
        ds = lgb.Dataset(X_train, label=(y > 0).astype(float), free_raw_data=False,
                         params=dict(self.params))
        ds.construct()  # bin once, reuse for every threshold
        for t in range(self.K - 1):
            ds.set_label((y > t).astype(float))
            self.boosters.append(lgb.train(self.params, ds, num_boost_round=self.num_boost_round))
        return self

    def cumulative(self, X) -> np.ndarray:
        G = np.column_stack([b.predict(X) for b in self.boosters])       # P(y > t)
        G = np.minimum.accumulate(G, axis=1)                              # enforce monotonicity
        return G

    def predict_proba(self, X) -> np.ndarray:
        G = self.cumulative(X)
        upper = np.hstack([np.ones((len(G), 1)), G])
        lower = np.hstack([G, np.zeros((len(G), 1))])
        P = np.clip(upper - lower, 1e-6, None)
        return P / P.sum(axis=1, keepdims=True)

    def expected_bracket(self, X) -> np.ndarray:
        return self.cumulative(X).sum(axis=1)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)


class CumulativeOrdinalXGB(CumulativeOrdinalLGB):
    """Same Frank & Hall decomposition with XGBoost (depth-wise trees) for ensemble diversity."""

    def __init__(self, num_boost_round: int = 250, seed: int = cfg.RANDOM_SEED,
                 n_classes: int = cfg.N_CLASSES, **kwargs):
        self.params = {
            "objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist",
            "eta": 0.05, "max_depth": 4, "min_child_weight": 3, "subsample": 0.8,
            "colsample_bytree": 0.5, "colsample_bynode": 0.6, "lambda": 5.0, "max_bin": 128,
            "seed": seed, "nthread": cfg.N_JOBS, "verbosity": 0,
        }
        self.params.update(kwargs)
        self.num_boost_round = num_boost_round
        self.K = n_classes
        self.boosters = []

    def fit(self, X_train, y_train, eval_set=None):
        import xgboost as xgb
        y = np.asarray(y_train)
        d = xgb.QuantileDMatrix(X_train, label=(y > 0).astype(float), max_bin=self.params["max_bin"])
        self.boosters = []
        for t in range(self.K - 1):
            d.set_label((y > t).astype(float))
            self.boosters.append(xgb.train(self.params, d, num_boost_round=self.num_boost_round))
        return self

    def cumulative(self, X) -> np.ndarray:
        import xgboost as xgb
        d = xgb.DMatrix(X)
        G = np.column_stack([b.predict(d) for b in self.boosters])
        return np.minimum.accumulate(G, axis=1)
