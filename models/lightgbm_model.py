"""
models/lightgbm_model.py — LightGBM multiclass classifier and ordinal (regression) model.
"""
from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd
import lightgbm as lgb
from .base import BaseModelWrapper
from config import cfg

LGB_CLF_DEFAULTS: Dict[str, Any] = {
    "objective": "multiclass",
    "num_class": cfg.N_CLASSES,
    "metric": "multi_logloss",
    "learning_rate": 0.04,
    "num_leaves": 15,
    "max_depth": -1,
    "min_data_in_leaf": 25,
    "feature_fraction": 0.25,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 5.0,
    "min_gain_to_split": 0.0,
    "max_bin": 127,
    "verbose": -1,
}


class LightGBMModel(BaseModelWrapper):
    """Multiclass softmax GBDT (native API)."""

    def __init__(self, custom_params: Optional[Dict[str, Any]] = None, num_boost_round: int = 350,
                 seed: int = cfg.RANDOM_SEED, class_weight: Optional[str] = None,
                 n_classes: int = cfg.N_CLASSES, **kwargs):
        self.params = dict(LGB_CLF_DEFAULTS)
        self.params.update({"seed": seed, "num_threads": cfg.N_JOBS, "num_class": n_classes})
        self.n_classes = n_classes
        if custom_params:
            self.params.update(custom_params)
        self.params.update(kwargs)
        self.num_boost_round = num_boost_round
        self.class_weight = class_weight
        self.booster: Optional[lgb.Booster] = None
        self.best_iteration_: Optional[int] = None

    def _weights(self, y):
        if self.class_weight != "balanced":
            return None
        y = np.asarray(y)
        cnt = np.bincount(y, minlength=self.n_classes).astype(float)
        w = (len(y) / (self.n_classes * np.maximum(cnt, 1))) ** 0.5   # tempered balancing
        return w[y]

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series,
            eval_set: Optional[Tuple[pd.DataFrame, pd.Series]] = None):
        ds = lgb.Dataset(X_train, label=np.asarray(y_train), weight=self._weights(y_train),
                         free_raw_data=False)
        callbacks, valid = [lgb.log_evaluation(0)], []
        if eval_set is not None:
            valid = [lgb.Dataset(eval_set[0], label=np.asarray(eval_set[1]), reference=ds)]
            callbacks.append(lgb.early_stopping(50, verbose=False))
        self.booster = lgb.train(self.params, ds, num_boost_round=self.num_boost_round,
                                 valid_sets=valid or None, callbacks=callbacks)
        self.best_iteration_ = self.booster.best_iteration or self.num_boost_round
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.booster is None:
            raise RuntimeError("Model is not fitted yet.")
        return self.booster.predict(X, num_iteration=self.best_iteration_)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


class LightGBMOrdinalRegressor(BaseModelWrapper):
    """
    Treats AGE_RANGE as an ordinal/continuous quantity (L2 regression).  Its output is a
    complementary signal to the softmax model: it knows that bracket 7 is between 6 and 8.
    predict_proba returns the continuous score (n, 1) — consumed by the stacker.
    """

    def __init__(self, num_boost_round: int = 700, seed: int = cfg.RANDOM_SEED, **kwargs):
        self.params = {
            "objective": "regression", "learning_rate": 0.03, "num_leaves": 31,
            "min_data_in_leaf": 20, "feature_fraction": 0.3, "bagging_fraction": 0.8,
            "bagging_freq": 1, "lambda_l2": 5.0, "max_bin": 127, "verbose": -1,
            "seed": seed, "num_threads": cfg.N_JOBS,
        }
        self.params.update(kwargs)
        self.num_boost_round = num_boost_round
        self.booster = None

    def fit(self, X_train, y_train, eval_set=None):
        ds = lgb.Dataset(X_train, label=np.asarray(y_train, dtype=float))
        self.booster = lgb.train(self.params, ds, num_boost_round=self.num_boost_round)
        return self

    def predict_proba(self, X):
        return self.booster.predict(X).reshape(-1, 1)

    def predict(self, X):
        return np.clip(np.rint(self.booster.predict(X)), 0, cfg.N_CLASSES - 1).astype(int)
