"""
models/xgboost_model.py — XGBoost multiclass (hist) classifier.
"""
from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd
import xgboost as xgb
from .base import BaseModelWrapper
from config import cfg


class XGBoostModel(BaseModelWrapper):
    def __init__(self, custom_params: Optional[Dict[str, Any]] = None, num_boost_round: int = 400,
                 seed: int = cfg.RANDOM_SEED, n_classes: int = cfg.N_CLASSES, **kwargs):
        self.params = {
            "objective": "multi:softprob", "num_class": n_classes, "eval_metric": "mlogloss",
            "tree_method": "hist", "eta": 0.05, "max_depth": 4, "min_child_weight": 3,
            "subsample": 0.8, "colsample_bytree": 0.5, "colsample_bynode": 0.6,
            "lambda": 5.0, "max_bin": 128, "seed": seed, "nthread": cfg.N_JOBS, "verbosity": 0,
        }
        if custom_params:
            self.params.update(custom_params)
        self.params.update(kwargs)
        self.num_boost_round = num_boost_round
        self.booster = None
        self.best_iteration_: Optional[int] = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series,
            eval_set: Optional[Tuple[pd.DataFrame, pd.Series]] = None):
        dtr = xgb.DMatrix(X_train, label=np.asarray(y_train))
        evals, kw = [], {}
        if eval_set is not None:
            evals = [(xgb.DMatrix(eval_set[0], label=np.asarray(eval_set[1])), "val")]
            kw = {"early_stopping_rounds": 50}
        self.booster = xgb.train(self.params, dtr, num_boost_round=self.num_boost_round,
                                 evals=evals, verbose_eval=False, **kw)
        self.best_iteration_ = getattr(self.booster, "best_iteration", None)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        d = xgb.DMatrix(X)
        if self.best_iteration_ is not None:
            return self.booster.predict(d, iteration_range=(0, self.best_iteration_ + 1))
        return self.booster.predict(d)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)
